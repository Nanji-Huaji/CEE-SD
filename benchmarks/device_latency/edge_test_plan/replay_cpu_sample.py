"""Replay archived Qwen3-1.7B CEE operands on the local CPU, not the CUDA graph path.

Requires the project's torch/transformers environment and local weights; no download.
Usage: python replay_cpu_sample.py NEW_OUTPUT_DIR [--threads 4] [--repeats 3]
"""

import argparse
import hashlib
import json
import os
import platform
import socket
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIX = (
    ROOT
    / "experiments/edge_device_model/a800_qwen/release/fixtures/edge-qwen3-1.7b.jsonl"
)
MODEL = ROOT / "models/Qwen/Qwen3-1.7B"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if min(args.threads, args.repeats) < 1:
        p.error("threads and repeats must be positive")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES=""
    )
    import torch
    import transformers as hf

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)

    def utc():
        return datetime.now(timezone.utc).isoformat()

    fixtures = [
        r
        for r in map(json.loads, FIX.read_text().splitlines())
        if r["method"] == "cee" and r["split"] == "global-N80-calibration"
    ]
    hold = json.loads((FIX.parent / "manifest.json").read_text())[
        "global_holdout_request_ids"
    ]
    assert fixtures and all(
        r["request_id"] not in hold and r["model_alias"] == "Qwen/Qwen3-1.7B"
        for r in fixtures
    )
    meta = dict(
        host=socket.gethostname(),
        platform=platform.platform(),
        cpu=next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        ),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        torch=torch.__version__,
        transformers=hf.__version__,
        device="cpu",
        dtype="float32",
        backend="sdpa",
        cache="HF StaticCache",
        hidden_states=True,
        batch=1,
        fixture=str(FIX.relative_to(ROOT)),
        fixture_sha256=sha(FIX.read_bytes()),
        model=str(MODEL.relative_to(ROOT)),
        config_file_sha256=sha((MODEL / "config.json").read_bytes()),
        script_sha256=sha(Path(__file__).read_bytes()),
        started_utc=utc(),
        repeats=args.repeats,
        warmup_per_operand=1,
        scope=(
            "isolated real operand replay; no CUDA graph, acceptance, rollback, "
            "WAN or whole-request trace"
        ),
    )
    model = hf.AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    meta["parameters"] = sum(p.numel() for p in model.parameters())
    assert all(
        p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()
    )
    n = 0
    out = args.out / "forward.jsonl"
    with torch.inference_mode(), out.open("x") as f:
        for r in fixtures:
            L, q, K, cap = (
                r[k]
                for k in (
                    "kv_before",
                    "input_width",
                    "physical_width",
                    "cache_capacity",
                )
            )
            prefix, logical, physical = (
                r[k]
                for k in ("kv_prefix_ids", "logical_input_ids", "physical_input_ids")
            )
            for key in ("kv_prefix_ids", "logical_input_ids", "physical_input_ids"):
                ids = r[key]
                assert sha(struct.pack(f"<{len(ids)}q", *ids)) == r[key + "_sha256"]
            assert (
                (len(prefix), len(logical), len(physical)) == (L, q, K)
                and physical[:q] == logical
                and L + K <= cap
            )
            inp = torch.tensor([physical])
            pre = torch.tensor([prefix], dtype=torch.long)
            pos = torch.arange(L, L + K)
            expected = None
            for trial in range(args.repeats + 1):
                cache = hf.StaticCache(config=model.config, max_cache_len=cap)
                if L:
                    model(
                        input_ids=pre,
                        past_key_values=cache,
                        cache_position=torch.arange(L),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                assert int(cache.get_seq_length()) == L
                t = time.perf_counter_ns()
                result = model(
                    input_ids=inp,
                    past_key_values=cache,
                    cache_position=pos,
                    use_cache=True,
                    output_hidden_states=True,
                    logits_to_keep=0,
                )
                elapsed = time.perf_counter_ns() - t
                logits = result.logits[0, q - 1]
                assert (
                    torch.isfinite(logits).all()
                    and elapsed > 0
                    and result.hidden_states is not None
                )
                pred = int(logits.argmax())
                assert expected is None or expected == pred
                expected = pred
                del logits, result, cache
                row = dict(
                    event="forward",
                    started_source_run=r["run_id"],
                    request_id=r["request_id"],
                    op_id=r["op_id"],
                    op=r["op"],
                    source_mode=r["mode"],
                    measured_mode="cpu_eager_static_sdpa",
                    device="cpu",
                    kv_before=L,
                    input_width=q,
                    physical_width=K,
                    cache_capacity=cap,
                    logical_input_ids_sha256=r["logical_input_ids_sha256"],
                    physical_input_ids_sha256=r["physical_input_ids_sha256"],
                    kv_prefix_ids_sha256=r["kv_prefix_ids_sha256"],
                    logical_last_argmax=pred,
                    trial=trial,
                    warmup=trial == 0,
                    wall_ms=elapsed / 1e6,
                )
                f.write(json.dumps(row) + "\n")
                f.flush()
                n += 1
    meta.update(
        completed_utc=utc(),
        rows=n,
        measured_rows=len(fixtures) * args.repeats,
        operands=len(fixtures),
        trace_sha256=sha(out.read_bytes()),
    )
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        n, "forward events;", meta["measured_rows"], "measured;", meta["trace_sha256"]
    )


if __name__ == "__main__":
    main()
