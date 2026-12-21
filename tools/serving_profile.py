"""Single-GPU Qwen1.5 eager SDPA latency tables (Transformers 4.57.6).

    python -B tools/serving_profile.py --models models/Qwen --out lut.json

Each sample is one batched forward, not a per-token or per-request cost. Input
preparation and any prefix prefill are outside the timer. The model constructs
its causal mask, updates KV in place and runs the language head inside the timer.
"""

import argparse
import gc
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch
import transformers
from transformers import Qwen2ForCausalLM, StaticCache


class Point(NamedTuple):
    batch: int
    kv: int
    q: int
    logits_to_keep: int


MODELS = {"edge": "Qwen1.5-1.8B-Chat", "cloud": "Qwen1.5-7B-Chat"}
WARMUP = 2
REPEATS = 7
SEED = 17
PREFILL_LENGTHS = (256, 320, 384, 448, 576)
GRIDS = {
    # Start with larger cache tensors so later points can reuse allocator blocks.
    "rows": [
        Point(b, kv, q, q)
        for b in (16, 8, 4, 2, 1)
        for kv in (576, 384, 256, 128)
        for q in (16, 12, 8, 4, 2, 1)
    ]
    + [Point(1, 0, q, 1) for q in PREFILL_LENGTHS],
    "prefill_verify": [Point(1, 0, q, 16) for q in PREFILL_LENGTHS],
    "holdout": [Point(b, 320, q, q) for b in (3, 6, 12) for q in (1, 6, 10)],
}


def prepare_forward(model, ids, kv, logits_to_keep):
    """Build reusable model inputs under inference_mode; ids includes the prefix."""
    length = ids.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=length)
    positions = torch.arange(length, device=ids.device)
    if kv:
        model(
            input_ids=ids[:, :kv].contiguous(),
            past_key_values=cache,
            use_cache=True,
            cache_position=positions[:kv],
            logits_to_keep=1,
        )
    # StaticCache returns the full backing tensors. Fixed absolute positions drive
    # both RoPE and Qwen2's SDPA mask: query i sees keys 0..kv+i, never a stale
    # future slot. Each repetition replaces exactly [kv, kv+q), even for kv=0.
    return dict(
        input_ids=ids[:, kv:].contiguous(),
        past_key_values=cache,
        use_cache=True,
        cache_position=positions[kv:],
        logits_to_keep=logits_to_keep,
    )


@torch.inference_mode()
def measure_point(model, role, point):
    """Return synchronized wall-clock times for the entire batch, in ms."""
    device = model.device
    length = point.kv + point.q
    # Reuse the same synthetic inputs for identical shapes across both models
    # and prefill heads. Stay clear of reserved/padded vocabulary entries.
    ids = torch.randint(
        1,
        min(32000, model.config.vocab_size),
        (point.batch, length),
        generator=torch.Generator().manual_seed(SEED),
    ).to(device)
    inputs = prepare_forward(model, ids, point.kv, point.logits_to_keep)
    cache = inputs["past_key_values"]
    if int(cache.get_seq_length()) != point.kv:
        raise RuntimeError(f"{role} {point}: incomplete prefix")
    for _ in range(WARMUP):
        model(**inputs)

    samples = []
    for _ in range(REPEATS):
        output = None  # Release previous logits before starting the timer.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        output = model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - start) / 1e6)

    if output.past_key_values is not cache or int(cache.get_seq_length()) != length:
        raise RuntimeError(f"{role} {point}: unexpected KV cache or length")
    expected = (point.batch, point.logits_to_keep, model.config.vocab_size)
    if output.logits.shape != expected or not output.logits.isfinite().all():
        raise RuntimeError(f"{role} {point}: invalid logits, expected {expected}")
    return dict(device=role, **point._asdict(), ms=median(samples), samples_ms=samples)


def profile_model(model, role, tables, passes=1):
    """For repeated measurements, interleave shapes to reduce time-order bias."""
    start = time.perf_counter()
    schedule = [(key, p) for key, points in GRIDS.items() for p in points]
    if passes > 1:
        # Additional check at a different KV length, never used for fitting.
        schedule.extend(
            ("holdout", Point(b, 416, q, q))
            for b in (5, 10, 15) for q in (1, 7, 11)
        )
    samples = {point: [] for _, point in schedule}
    rng = random.Random(SEED)
    for rep in range(passes):
        if passes > 1:
            rng.shuffle(schedule)
        for i, (_, point) in enumerate(schedule, start=1):
            row = measure_point(model, role, point)
            samples[point].extend(row["samples_ms"])
            if i % 24 == 0 or i == len(schedule):
                print(
                    f"{role} pass {rep+1}/{passes} {i}/{len(schedule)}: "
                    f"{point} {row['ms']:.3f} ms; "
                    f"elapsed {time.perf_counter() - start:.1f}s",
                    flush=True,
                )
    for key, point in schedule:
        times = samples[point]
        tables[key].append(dict(device=role, **point._asdict(),
                                ms=median(times), samples_ms=times))


def run(models, passes=1):
    start = time.perf_counter()
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": gpu.name,
        "gpu_bytes": gpu.total_memory,
        "compute_capability": [gpu.major, gpu.minor],
        "dtype": "bfloat16",
        "attention": "sdpa",
        "execution": "eager, inference_mode, eval",
        "cache": "StaticCache(kv+q), real prefix, overwrite [kv, kv+q)",
        "timer": "perf_counter_ns, CUDA sync before/after whole batch forward",
        "inputs": "synthetic unpadded IDs in [1,32000), CPU RNG reseeded per point",
        "seed": SEED,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "passes": passes,
        "order": "shuffled per pass" if passes > 1 else "grid",
        "models": {},
    }
    tables = {key: [] for key in GRIDS}
    for role, name in MODELS.items():
        print(f"{gpu.name}: loading {role} {name}", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        before = time.perf_counter()
        model = Qwen2ForCausalLM.from_pretrained(
            models / name,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.to(device).eval()
        if model.dtype != torch.bfloat16 or model.config._attn_implementation != "sdpa":
            raise RuntimeError(f"{name}: expected BF16 SDPA")
        torch.cuda.synchronize(device)
        loaded = time.perf_counter()
        profile_model(model, role, tables, passes)
        metadata["models"][role] = {
            "name": name,
            "vocab_size": model.config.vocab_size,
            "load_s": loaded - before,
            "profile_s": time.perf_counter() - loaded,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()
    metadata["elapsed_s"] = time.perf_counter() - start
    return {"metadata": metadata, **tables}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", required=True, type=Path, help="Local Qwen root")
    parser.add_argument("--out", required=True, type=Path, help="Output LUT JSON")
    parser.add_argument("--passes", type=int, choices=(1, 3, 5), default=1)
    args = parser.parse_args()
    for name in MODELS.values():
        if not (args.models / name / "config.json").is_file():
            parser.error(f"missing local model configuration: {args.models / name}")
    if not args.out.parent.is_dir() or args.out.is_dir():
        parser.error(f"invalid output path: {args.out}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        parser.error("a CUDA GPU with native BF16 support is required")
    report = run(args.models, args.passes)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.out} in {report['metadata']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
