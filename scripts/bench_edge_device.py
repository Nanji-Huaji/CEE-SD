#!/usr/bin/env python3
"""Time batch-1 edge forwards through the working tree's KVCacheModel (one GPU).

  python scripts/bench_edge_device.py --model /local/lm --output smoke.jsonl --smoke
  python scripts/bench_edge_device.py --model /local/lm --output run.jsonl \
      --mode both --contexts 64,128,256 --lengths 1,2,4,8,16 --graph-sizes 4,8,16

Select the GPU with CUDA_VISIBLE_DEVICES. Stage scripts/bench_edge_device.py and
src/ from the SAME working tree, CUDA torch, Transformers 4.57.x, NumPy, and
local model config + all weight shards. No tokenizer, downloads or offloading.
Use one small model per invocation on 8 GiB. --graph-sizes none captures only
single-step decode; longer blocks then measure real eager-on-static fallback.

Each complete JSONL line is independently readable. Keep completed records if
interrupted; use a NEW output path to retry. A run_end record means the grid was
processed, not that all cells succeeded (check status). Times are milliseconds
per *call*, not per token. Neither clock measures energy or a full pipeline.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
import uuid
from functools import partial
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CLOCKS = ("cuda_event_ms", "sync_wall_ms")
SCHEMA = "duodecoding.edge_device.v1"


class Unsupported(RuntimeError):
    pass


def positive_csv(value):
    try:
        values = [int(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if min(values) < 1:
        raise argparse.ArgumentTypeError("token counts must be positive")
    return values


def graph_ladder(value):
    if value.lower() == "none":
        return []
    sizes = positive_csv(value)
    if min(sizes) < 2:
        raise argparse.ArgumentTypeError(
            "single-step graph is implicit; use K >= 2 or none"
        )
    return sorted(set(sizes))


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model", required=True, help="existing local HF causal LM directory"
    )
    p.add_argument(
        "--output",
        required=True,
        help="new JSONL path; never truncates existing results",
    )
    p.add_argument("--mode", choices=("both", "eager", "graph"), default="both")
    p.add_argument(
        "--contexts", type=positive_csv, help="prefix lengths, CSV (default: 64,128)"
    )
    p.add_argument(
        "--lengths",
        type=positive_csv,
        help="cached suffix lengths, CSV (default: 1,2,4,8; 1 always included)",
    )
    p.add_argument(
        "--graph-sizes",
        type=graph_ladder,
        help="captured K ladder, CSV or none (default: requested lengths > 1)",
    )
    p.add_argument(
        "--max-length",
        type=int,
        help="common cache capacity (default: 256-rounded production bucket, min 512)",
    )
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument(
        "--hidden-states",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="request model hidden states as in adaptive three-layer decoding",
    )
    p.add_argument(
        "--warmup",
        type=int,
        help="untimed calls per cell (default 3, plus an untimed dispatch probe)",
    )
    p.add_argument("--reps", type=int, help="samples per clock per cell (default 10)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--validation-lengths",
        type=positive_csv,
        help="held-out call lengths, in order (default: 1,1,max(lengths),1)",
    )
    p.add_argument("--skip-validation", action="store_true")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="short defaults: context 16, lengths 1,4, warmup 1, reps 2",
    )
    a = p.parse_args(argv)
    a.contexts = sorted(set(a.contexts or ([16] if a.smoke else [64, 128])))
    a.lengths = sorted({1, *(a.lengths or ([1, 4] if a.smoke else [1, 2, 4, 8]))})
    if a.graph_sizes is None:
        a.graph_sizes = a.lengths[1:]
    a.validation_lengths = (
        [] if a.skip_validation else (a.validation_lengths or [1, 1, max(a.lengths), 1])
    )
    a.warmup = a.warmup if a.warmup is not None else (1 if a.smoke else 3)
    a.reps = a.reps if a.reps is not None else (2 if a.smoke else 10)
    if a.warmup < 0 or a.reps < 1 or (a.max_length is not None and a.max_length < 1):
        p.error("require warmup >= 0, reps >= 1 and positive max-length")
    return a


def summarize(raw):
    return {
        "raw": list(raw),
        "mean": statistics.fmean(raw) if raw else None,
        "median": statistics.median(raw) if raw else None,
    }


def failure(exc):
    msg = str(exc)
    low = msg.lower()
    if (
        isinstance(exc, MemoryError)
        or type(exc).__name__ == "OutOfMemoryError"
        or "out of memory" in low
    ):
        status = "oom"
    elif isinstance(exc, (Unsupported, ImportError, NotImplementedError)) or any(
        s in low
        for s in ("not supported", "not implemented", "does not support", "unsupported")
    ):
        status = "unsupported"
    else:
        status = "error"
    return {"status": status, "error": f"{type(exc).__name__}: {msg}"}


def check_length(cache, n):
    if cache.current_length != n or cache._current_seq_len != n:
        raise RuntimeError(
            f"KV/history end: {cache.current_length}/{cache._current_seq_len} != {n}"
        )


def probe_step(cache, suffix):
    """Observe the actual CUDAGraph.replay handle in an UNTIMED identical call.

    Do not infer replay from use_cuda_graph or configured K: capture or padded
    replay can be impossible at the end of the static bucket. No hooks remain
    in the samples. Inputs, logical position and captured addresses are fixed.
    """
    runner = cache._graph_runner
    if runner is None:
        cache._decode_step(suffix)
        return "eager_dynamic", None
    handles = {id(v): k for k, v in runner.verify_graphs.items()}
    handles[id(runner.graph)] = 1
    cls = type(runner.graph)
    replay = cls.replay
    seen = []

    def observe(graph, *args, **kwargs):
        result = replay(graph, *args, **kwargs)
        seen.append(handles[id(graph)])
        return result

    with patch.object(cls, "replay", observe):
        cache._decode_step(suffix)
    if not seen:
        return "eager_static_fallback", None
    if len(seen) != 1:
        raise RuntimeError(f"expected one graph replay, saw {seen}")
    return "graph_replay", seen[0]


def sample(torch, a, raw, prepare, call, check):
    """Separate identical executions for the clocks; wall contains no event ops."""
    cuda = torch.cuda
    start, end = (cuda.Event(enable_timing=True) for _ in range(2))
    start.record()  # events are lazily created; keep initialization out of samples
    end.record()
    cuda.synchronize()
    for i in range(a.warmup + a.reps):
        if i < a.warmup:
            prepare()
            call()
            cuda.synchronize()
            check()
            continue
        for clock in CLOCKS if (i - a.warmup) % 2 == 0 else CLOCKS[::-1]:
            prepare()
            cuda.synchronize()
            if clock == "cuda_event_ms":
                start.record()
                call()
                end.record()
                end.synchronize()
                ms = start.elapsed_time(end)
            else:
                t0 = time.perf_counter_ns()
                call()
                cuda.synchronize()
                ms = (time.perf_counter_ns() - t0) / 1e6
            check()
            raw[clock].append(ms)


def make_tokens(torch, vocab, n, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(vocab, (1, n), generator=generator, device="cpu").to(device)


def cases(a, ctx):
    yield "calibration", "prefill", ctx
    for k in a.lengths:
        yield "calibration", "decode" if k == 1 else "verify", k
    if a.validation_lengths:
        yield "validation", "cached_sequence", sum(a.validation_lengths)


def capacity(a, ctx):
    if a.max_length is not None:
        return a.max_length
    # Same bucket as KVCacheModel._graph_bucket_len with 128+256 generation
    # budget; give long custom grids enough room. Eager gets the SAME history cap.
    budget = max(
        384, max(a.lengths), sum(a.validation_lengths) + max([1, *a.graph_sizes])
    )
    return max(512, ((ctx + budget + 255) // 256) * 256)


def base_row(ctx, mode, cap, case):
    kind, op, k = case
    row = dict(
        record_type=kind,
        operation=op,
        requested_mode=mode,
        effective_mode=None,
        graph_bucket_k=None,
        context_tokens=ctx,
        cached_tokens_before=0 if op == "prefill" else ctx,
        input_tokens=k,
        capacity_tokens=cap,
        status="ok",
        error=None,
        timings={clock: summarize([]) for clock in CLOCKS},
        cache_class=None,
        captured_sizes=None,
        seed=None,
        input_ids_sha256=None,
        last_argmax_id=None,
    )
    if kind == "validation":
        row.update(
            steps=[],
            predicted_ms=None,
            observed_ms=dict.fromkeys(CLOCKS),
            prediction_unavailable_reason="sequence not measured",
        )
    return row


def decode_sequence(cache, suffixes):
    for suffix in suffixes:
        cache._decode_step(suffix)


def split_suffix(tokens, ctx, lengths):
    suffixes = []
    for k in lengths:
        suffixes.append(tokens[:, ctx : ctx + k])
        ctx += k
    return suffixes


def prediction(table, steps):
    # Use ONLY independent calibration samples. Growing KV positions use the
    # initial-context bin, an approximation, not an interpolation or ground truth.
    for step in steps:
        row = table.get(step["length"])
        if not row or row["status"] != "ok":
            return None, "missing successful calibration for a held-out length"
        if (row["effective_mode"], row["graph_bucket_k"]) != (
            step["effective_mode"],
            step["graph_bucket_k"],
        ):
            return (
                None,
                "held-out dispatch differs from calibration at the initial context",
            )
    return {
        clock: sum(table[s["length"]]["timings"][clock]["median"] for s in steps)
        for clock in CLOCKS
    }, None


def run_grid(torch, model, cache_cls, a, ctx, mode, emit):
    cap = capacity(a, ctx)
    grid = list(cases(a, ctx))
    seed = (a.seed + 2 * ctx) % (2**63 - 1)
    table = {}
    try:
        if cap <= ctx:
            raise Unsupported(
                f"capacity {cap} leaves no cached position after prefix {ctx}"
            )
        cache = cache_cls(
            model,
            temperature=0.0,
            max_length=cap,
            use_cuda_graph=(mode == "graph"),
            verify_graph_sizes=a.graph_sizes,
        )
        limit = getattr(model.config, "max_position_embeddings", None)
        if limit is not None and (
            ctx > limit
            or (
                mode == "graph"
                and ctx + max([1, *(s for s in a.graph_sizes if ctx + s <= cap)])
                > limit
            )
        ):
            raise Unsupported(
                f"prompt or graph capture positions exceed model limit {limit}"
            )
        tokens = make_tokens(
            torch, cache.embedding_vocab_size, ctx + max(a.lengths), seed, cache.device
        )
        prefix = tokens[:, :ctx]
        cache._forward_with_kvcache(
            prefix
        )  # allocate history / capture first; never report as steady prefill
        torch.cuda.synchronize()
        check_length(cache, ctx)
        runner = cache._graph_runner
        cache_class = type(cache._past_key_values).__name__
        if mode == "graph" and (runner is None or runner.graph is None):
            raise Unsupported("graph requested but no single-step graph was captured")
    except Exception as exc:
        for case in grid:
            emit(
                {
                    **base_row(ctx, mode, cap, case),
                    **failure(exc),
                    "failure_stage": "cache_setup",
                }
            )
        return

    def restore():
        cache.rollback(ctx)
        check_length(cache, ctx)

    for case in grid:
        kind, op, k = case
        row = base_row(ctx, mode, cap, case)
        row.update(
            seed=seed + (kind == "validation"),
            captured_sizes=([1, *sorted(runner.verify_graphs)] if runner else []),
            cache_class=cache_class,
        )
        raw = {clock: [] for clock in CLOCKS}
        try:
            end_pos = ctx if op == "prefill" else ctx + k
            if end_pos > cap or (limit is not None and end_pos > limit):
                raise Unsupported(
                    f"end {end_pos} exceeds capacity {cap} or model limit {limit}"
                )
            # Every cell starts with a fresh logical sequence. Graph addresses and
            # history persist; the internal reset in graph prefill is timed.
            cache.reset_for_new_sample()
            ids = tokens[:, :end_pos]
            if op == "prefill":
                row["effective_mode"] = (
                    "eager_static_prefill" if runner else "eager_dynamic"
                )
                prepare = cache.reset_for_new_sample
                call = partial(cache._forward_with_kvcache, prefix)
            else:
                lens = a.validation_lengths if kind == "validation" else [k]
                if kind == "validation":
                    ids = make_tokens(
                        torch,
                        cache.embedding_vocab_size,
                        end_pos,
                        seed + 1,
                        cache.device,
                    )
                cache._forward_with_kvcache(ids[:, :ctx])
                check_length(cache, ctx)
                suffixes = split_suffix(ids, ctx, lens)
                steps = []
                pos = ctx
                for length, suffix in zip(lens, suffixes, strict=True):
                    if runner and limit is not None and length > 1:
                        # Even when logical IDs fit, a padded replay must not index
                        # past the model's position range (a device assert is fatal).
                        pad = runner._pick_verify_size(length)
                        if pad in runner.verify_graphs and limit < pos + pad <= cap:
                            raise Unsupported(
                                f"padded end {pos + pad} > model limit {limit}"
                            )
                    route, bucket = probe_step(cache, suffix)
                    steps.append(
                        dict(
                            context_tokens=pos,
                            length=length,
                            effective_mode=route,
                            graph_bucket_k=bucket,
                        )
                    )
                    pos += length
                check_length(cache, end_pos)
                prepare = restore
                if kind == "validation":
                    row["effective_mode"] = (
                        steps[0]["effective_mode"]
                        if len({s["effective_mode"] for s in steps}) == 1
                        else "mixed"
                    )
                    row["steps"] = steps
                    row["predicted_ms"], row["prediction_unavailable_reason"] = (
                        prediction(table, steps)
                    )
                    call = partial(decode_sequence, cache, suffixes)
                else:
                    row["effective_mode"], row["graph_bucket_k"] = route, bucket
                    call = partial(cache._decode_step, suffixes[0])
            # Auditable matched tokens on both paths/devices; never time the D2H copy.
            row["input_ids_sha256"] = hashlib.sha256(
                ids.cpu().numpy().astype("<i8", copy=False).tobytes()
            ).hexdigest()
            sample(torch, a, raw, prepare, call, partial(check_length, cache, end_pos))
            last_logits = cache.logits_history[:, -1, :]
            if not last_logits.isfinite().all().item():
                raise RuntimeError("nonfinite logits in last observed position")
            row["last_argmax_id"] = int(last_logits.argmax().item())
        except Exception as exc:
            row.update(failure(exc), failure_stage="cell")
        row["timings"] = {clock: summarize(raw[clock]) for clock in CLOCKS}
        if kind == "validation":
            row["observed_ms"] = {
                clock: row["timings"][clock]["median"]
                if row["status"] == "ok"
                else None
                for clock in CLOCKS
            }
        elif op != "prefill":
            table[k] = row
        emit(row)


def benchmark(a, emit):
    # Set offline mode before any HF imports. Only load built-in model code.
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    path = Path(a.model).expanduser().resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise Unsupported(f"expected a local model directory with config.json: {path}")
    config_bytes = (path / "config.json").read_bytes()
    if (
        json.loads(config_bytes).get("quantization_config")
        or (path / "adapter_config.json").is_file()
    ):
        raise Unsupported(
            "expected unquantized local full weights; adapters are unsupported"
        )
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(ROOT))
    from src.model_gpu import KVCacheModel

    if not torch.cuda.is_available():
        raise Unsupported("CUDA is required; no CPU timing fallback")
    torch.cuda.set_device(0)
    if a.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise Unsupported("BF16 not supported; no automatic dtype substitution")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        a.dtype
    ]
    prop = torch.cuda.get_device_properties(0)
    emit(
        dict(
            record_type="device",
            device=prop.name,
            total_memory_bytes=prop.total_memory,
            compute_capability=[prop.major, prop.minor],
            cuda_runtime=torch.version.cuda,
            free_memory_before_load_bytes=torch.cuda.mem_get_info(0)[0],
            torch_version=torch.__version__,
            transformers_version=transformers.__version__,
            visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            device_index=0,
        )
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(path),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            output_hidden_states=a.hidden_states,
        )
        .eval()
        .to("cuda:0")
    )
    actual = model.get_input_embeddings().weight
    if (
        actual.dtype != dtype
        or actual.device != torch.device("cuda:0")
        or getattr(model, "is_quantized", False)
    ):
        raise Unsupported(
            "benchmark requires unquantized weights in the requested dtype on one GPU"
        )
    emit(
        dict(
            record_type="model",
            model_path=str(path),
            model_class=type(model).__name__,
            dtype=str(actual.dtype),
            attention=model.config._attn_implementation,
            config_sha256=hashlib.sha256(config_bytes).hexdigest(),
            param_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
            hidden_states=model.config.output_hidden_states,
            batch_size=1,
            temperature=0.0,
        )
    )
    modes = ["eager", "graph"] if a.mode == "both" else [a.mode]
    with torch.inference_mode():
        for i, ctx in enumerate(a.contexts):
            for mode in modes if i % 2 == 0 else modes[::-1]:
                run_grid(torch, model, KVCacheModel, a, ctx, mode, emit)
                gc.collect()  # release one cache/graph pool before building the next
                torch.cuda.empty_cache()


def main(argv=None):
    a = arguments(argv)
    out = Path(a.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = out.open("x", encoding="utf-8")
    except FileExistsError:
        print(f"Refusing to overwrite {out}; use a new --output path.", file=sys.stderr)
        return 2
    run_id = uuid.uuid4().hex
    counts = {}
    with f:

        def emit(row):
            record = {"schema": SCHEMA, "run_id": run_id, **row}
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if row["record_type"] in ("calibration", "validation"):
                status = row["status"]
                counts[status] = counts.get(status, 0) + 1
                print(
                    row["requested_mode"],
                    row["operation"],
                    row["context_tokens"],
                    row["input_tokens"],
                    row["effective_mode"],
                    status,
                    row["error"] or "",
                    flush=True,
                )

        files = [
            Path(__file__),
            ROOT / "src/model_gpu.py",
            ROOT / "src/graph_decode.py",
        ]
        emit(
            dict(
                record_type="run_start",
                args=vars(a),
                unix_time=time.time(),
                source_sha256={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in files
                    if p.is_file()
                },
                clock_scope=(
                    "cuda_event_ms: elapsed on current stream (includes launch gaps); "
                    "sync_wall_ms: host dispatch through device synchronization, "
                    "independent identical calls"
                ),
                calibration_scope=(
                    "steady KVCacheModel forwards including history/postprocessing; "
                    "prefill excludes cold history allocation/graph capture, includes "
                    "dynamic KV creation or internal static reset; cached suffix "
                    "excludes prefill, rollback, RNG and H2D"
                ),
                validation_scope=(
                    "held-out synthetic single-model cached forwards, contiguous "
                    "growing positions, one window; no token selection, policy, "
                    "cloud or network; prediction sums matching initial-context "
                    "calibration medians by clock"
                ),
            )
        )
        try:
            benchmark(a, emit)
        except Exception as exc:
            error = failure(exc)
            emit(dict(record_type="run_end", counts=counts, **error))
            print(error["error"], file=sys.stderr, flush=True)
            return 1
        status = (
            "ok"
            if set(counts) == {"ok"}
            else "partial"
            if counts.get("ok")
            else "failed"
        )
        emit(dict(record_type="run_end", counts=counts, status=status))
        return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
