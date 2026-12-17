#!/usr/bin/env python3
"""Validate measured forward costs on independent batch-one, single-GPU edge stages.

Requires a local model, a pretokenized fixture, and the SAME device/model's
bench_edge_device.py JSONL. No tokenizer, download, CPU timing or cloud model.
See experiments/edge_device_model/holdout/README.md for timing boundaries.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import struct
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import bench_edge_device as bench  # noqa: E402

SCHEMA = "duodecoding.edge_holdout.v1"
INPUT_SCHEMA = "duodecoding.edge_holdout_inputs.v1"
CORE = (
    ROOT / "scripts/bench_edge_device.py",
    ROOT / "src/model_gpu.py",
    ROOT / "src/graph_decode.py",
)
EXTRA = (
    Path(__file__),
    ROOT / "src/verification.py",
    ROOT / "src/probability_laws.py",
    ROOT / "src/sampling.py",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def id_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def load_inputs(path, config_sha, a):
    data = json.loads(path.read_text(encoding="utf-8"))
    require(
        data["schema"] == INPUT_SCHEMA and data["config_sha256"] == config_sha,
        "fixture schema/model config fingerprint mismatch",
    )
    entries = data["samples"]
    require(
        entries and len({s["id"] for s in entries}) == len(entries),
        "missing or duplicate fixture IDs",
    )
    for s in entries:
        for key, count in (
            ("input_ids", "prompt_tokens"),
            ("proposal_ids", "proposal_tokens"),
        ):
            ids = s[key]
            require(
                isinstance(ids, list)
                and len(ids) == s[count]
                and all(type(i) is int and 0 <= i < 2**63 for i in ids)
                and id_hash(ids) == s[key + "_sha256"],
                f"invalid {key} in {s['id']}",
            )
        require(
            0 < s["prompt_tokens"] < 600
            and s["proposal_tokens"] >= 1 + a.rounds * (a.block - 1),
            f"insufficient proposal IDs or invalid prompt length in {s['id']}",
        )
    return data


class Calibration:
    def __init__(self, lines):
        rows = [json.loads(line) for line in lines if line.strip()]
        self.run_id = rows[0]["run_id"] if rows else None
        require(
            self.run_id
            and all(
                r["run_id"] == self.run_id and r["schema"] == bench.SCHEMA for r in rows
            ),
            "expected one bench_edge_device run, not a merged table",
        )

        def one(kind):
            found = [r for r in rows if r["record_type"] == kind]
            require(len(found) == 1, f"expected one {kind} calibration header")
            return found[0]

        self.start, self.device, self.model = map(one, ("run_start", "device", "model"))
        require(
            rows[-1] == one("run_end") and rows[-1]["status"] in ("ok", "partial"),
            "require completed calibration grid with successful cells",
        )
        self.args = SimpleNamespace(**self.start["args"])
        self.cells = {}
        for row in rows:
            if row["record_type"] == "calibration":  # never fit to validation rows
                key = (
                    row["requested_mode"],
                    row["context_tokens"],
                    row["operation"],
                    row["input_tokens"],
                )
                require(key not in self.cells, f"duplicate calibration cell: {key}")
                self.cells[key] = row

    def match(self, step, layout):
        ctx, op = step["context_tokens"], step["operation"]
        grid = self.args.contexts
        near = min(grid, key=lambda c: (abs(c - ctx), c))  # lower wins exact ties
        k = near if op == "prefill" else step["input_tokens"]
        row = self.cells.get((layout["requested_mode"], near, op, k))
        expected = {
            **layout,
            "effective_mode": step["effective_mode"],
            "graph_bucket_k": step["graph_bucket_k"],
            "cached_tokens_before": 0 if op == "prefill" else near,
        }
        reason, costs = None, None
        if not min(grid) <= ctx <= max(grid):
            reason = "outside calibration context range"
        elif row is None or row["status"] != "ok":
            reason = (
                "missing or unsuccessful nearest-context cell at exact suffix length"
            )
        elif any(
            field not in row or row[field] != value for field, value in expected.items()
        ):
            reason = (
                "nearest-context cell has a different capacity/cache/ladder/dispatch"
            )
        else:
            costs = {}
            for clock in bench.CLOCKS:
                timing = row["timings"][clock]
                raw = timing["raw"]
                if not (
                    len(raw) == self.args.reps
                    and raw
                    and all(math.isfinite(v) and v > 0 for v in raw)
                    and timing["median"] == statistics.median(raw)
                ):
                    costs, reason = None, "invalid or incomplete calibration samples"
                    break
                costs[clock] = timing["median"]
        return {
            **step,
            "nearest_context_tokens": near,
            "table_ms": costs,
            "unmatched": reason,
        }


def sum_cells(cells):
    if not cells or any(c["table_ms"] is None for c in cells):
        return None
    return {clock: sum(c["table_ms"][clock] for c in cells) for clock in bench.CLOCKS}


def prepare_blocks(torch, cache, ids, rounds, block):
    # External point masses are inputs to this stage, already resident on device.
    parts = [block] + [block - 1] * (rounds - 1)
    stream = torch.tensor([ids[: sum(parts)]], dtype=torch.long, device=cache.device)
    blocks = []
    for tokens in stream.split(parts, dim=1):
        q = torch.zeros(
            (1, tokens.shape[1], cache.vocab_size),
            device=cache.device,
            dtype=torch.bfloat16,
        )
        blocks.append((tokens, q.scatter_(2, tokens.unsqueeze(2), 1)))
    return blocks


def edge_stage(torch, cache, prefix, blocks, gamma):
    """One edge verifier/proposer; no other model or transport."""
    from src.sampling import sample
    from src.verification import (
        ProposalWindow,
        decide_verification,
        prepare_verification_window,
    )

    rounds = []
    for tokens, q in blocks:
        window = torch.cat((prefix, tokens), dim=1)
        proposal = ProposalWindow(window, q, prefix.shape[1])
        cache.forward_context(
            window
        )  # later rounds also forward the previous unforwarded draw
        prepared = prepare_verification_window(proposal, cache.prob_history)
        decision = decide_verification(
            prepared, torch.rand(tokens.shape, device=tokens.device)
        )
        next_id = sample(decision.continuation_probs)  # bonus or positive-residual law
        keep = decision.retained_context_end
        cache.rollback(keep)
        corrected = torch.cat((window[:, :keep], next_id), dim=1)
        prefix = cache.generate(
            corrected, gamma
        )  # real sampling, not teacher-forced decode
        rounds.append(
            dict(
                proposed=tokens.shape[1],
                accepted=decision.accepted_count,
                rollback_to=keep,
                rollback_tokens=window.shape[1] - keep,
                generated=prefix.shape[1] - corrected.shape[1],
            )
        )
    return prefix, rounds


@contextmanager
def trace_steps(cache, events=None):
    """Probe replay handles untimed, or time forwards in a separate event pass."""
    steps, hits = [], []
    runner, decode = cache._graph_runner, cache._decode_step
    with ExitStack() as hooks:
        if events is None and runner is not None:
            handles = {id(h): k for k, h in runner.verify_graphs.items()}
            handles[id(runner.graph)] = 1
            cls = type(runner.graph)
            replay = cls.replay

            def observed_replay(graph, *args, **kwargs):
                out = replay(graph, *args, **kwargs)
                hits.append(handles[id(graph)])
                return out

            hooks.enter_context(patch.object(cls, "replay", observed_replay))

        def observed_decode(ids):
            ctx, k = cache._current_seq_len, ids.shape[1]
            if events is not None:
                start, end = events[len(steps)]
                start.record()
            out = decode(ids)
            if events is not None:
                end.record()
            row = dict(
                context_tokens=ctx,
                input_tokens=k,
                operation="decode" if k == 1 else "verify",
            )
            if events is None:
                require(
                    len(hits) <= 1, "unexpected multiple graph replays in one forward"
                )
                row["effective_mode"] = (
                    "graph_replay"
                    if hits
                    else "eager_static_fallback"
                    if runner is not None
                    else "eager_dynamic"
                )
                row["graph_bucket_k"] = hits.pop() if hits else None
            bench.check_length(cache, ctx + k)
            steps.append(row)
            return out

        hooks.enter_context(patch.object(cache, "_decode_step", observed_decode))
        yield steps


def measure_sample(torch, cache, s, cal, a, seed):
    cuda = torch.cuda
    n = s["prompt_tokens"]
    require(
        max(s["input_ids"] + s["proposal_ids"])
        < min(cache.embedding_vocab_size, cache.vocab_size),
        "fixture token outside model vocabulary",
    )
    prompt = torch.tensor([s["input_ids"]], dtype=torch.long, device=cache.device)
    blocks = prepare_blocks(torch, cache, s["proposal_ids"], a.rounds, a.block)

    def reset():
        cache.reset_for_new_sample()
        cuda.manual_seed(seed)
        cuda.synchronize()

    def stage():
        return edge_stage(torch, cache, prompt, blocks, a.gamma)

    def result(output):  # D2H only after the measured window
        tokens, rounds = output
        bench.check_length(cache, tokens.shape[1] - 1)
        return tokens[0, n:].tolist(), rounds

    reset()
    cache.forward_context(
        prompt
    )  # history allocation / cold capture outside all measurements
    runner = cache._graph_runner
    require(
        a.mode != "graph" or (runner is not None and runner.graph is not None),
        "requested graph not captured",
    )
    require(
        cache.hidden_states is not None, "requested hidden states were not produced"
    )
    layout = dict(
        requested_mode=a.mode,
        capacity_tokens=cache.max_length,
        cache_class=type(cache._past_key_values).__name__,
        captured_sizes=[1, *sorted(runner.verify_graphs)] if runner else [],
    )
    reset()
    cache.forward_context(prompt)
    with trace_steps(cache) as route:
        reference = result(stage())
    lengths = [(r["context_tokens"], r["input_tokens"]) for r in route]
    require(
        len(route) == (1 + a.gamma) * a.rounds,
        "unexpected number of actual cached forwards",
    )
    cells = [cal.match(row, layout) for row in route]
    pre = cal.match(
        dict(
            context_tokens=n,
            input_tokens=n,
            operation="prefill",
            graph_bucket_k=None,
            effective_mode="eager_static_prefill" if runner else "eager_dynamic",
        ),
        layout,
    )
    cached_prediction = sum_cells(cells)
    # Create all event handles ahead of time. No events or hooks in wall runs.
    pairs = [
        (cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
        for _ in range(len(route) + 2)
    ]
    for pair in pairs:
        for event in pair:
            event.record()
    cuda.synchronize()
    raw = []
    for rep in range(a.reps):
        sample_ms = {}
        for traced in (False, True) if rep % 2 == 0 else (True, False):
            reset()
            if not traced:
                t0 = time.perf_counter_ns()
                cache.forward_context(prompt)
                cuda.synchronize()
                t1 = time.perf_counter_ns()
                out = stage()
                cuda.synchronize()
                t2 = time.perf_counter_ns()
                sample_ms.update(
                    prefill_sync_wall_ms=(t1 - t0) / 1e6,
                    cached_edge_sync_wall_ms=(t2 - t1) / 1e6,
                    total_edge_sync_wall_ms=(t2 - t0) / 1e6,
                )
            else:
                (p0, p1), (s0, s1) = pairs[-2:]
                p0.record()
                cache.forward_context(prompt)
                p1.record()
                p1.synchronize()
                with trace_steps(cache, pairs[:-2]) as actual:
                    s0.record()
                    out = stage()
                    s1.record()
                s1.synchronize()
                require(
                    [(r["context_tokens"], r["input_tokens"]) for r in actual]
                    == lengths,
                    "forward trace changed",
                )
                durations = [x.elapsed_time(y) for x, y in pairs[:-2]]
                for cell, ms in zip(cells, durations, strict=True):
                    cell.setdefault("observed_cuda_event_ms", []).append(ms)
                forward, window = sum(durations), s0.elapsed_time(s1)
                sample_ms.update(
                    prefill_cuda_event_ms=p0.elapsed_time(p1),
                    cached_forward_sum_cuda_event_ms=forward,
                    traced_cached_window_cuda_event_ms=window,
                    nonforward_stream_residual_ms=window - forward,
                )
            require(
                result(out) == reference,
                "output IDs or rollback endpoints changed from route probe",
            )
        # Different executions/clocks: a wall gap, not an additive decomposition.
        sample_ms["cached_wall_minus_forward_event_sum_ms"] = (
            sample_ms["cached_edge_sync_wall_ms"]
            - sample_ms["cached_forward_sum_cuda_event_ms"]
        )
        raw.append(sample_ms)
    observed = {key: statistics.median(r[key] for r in raw) for key in raw[0]}

    def error(cost, clock, obs):
        return None if cost is None else 100 * (cost[clock] / observed[obs] - 1)

    generated_ids, rounds = reference
    total = sum_cells([pre, *cells])
    return dict(
        sample_id=s["id"],
        input_ids_sha256=s["input_ids_sha256"],
        proposal_ids_sha256=s["proposal_ids_sha256"],
        prompt_tokens=n,
        seed=seed,
        **layout,
        status="ok" if total is not None else "unmatched",
        rounds=rounds,
        generated_output_ids=generated_ids,
        new_tokens=len(generated_ids),
        edge_sampled_tokens=sum(r["generated"] + 1 for r in rounds),
        external_accepted_tokens=sum(r["accepted"] for r in rounds),
        prefill_forwards=1,
        cached_forwards=len(cells),
        decode_forwards=sum(k == 1 for _, k in lengths),
        verify_forwards=sum(k > 1 for _, k in lengths),
        cached_forward_input_tokens=sum(k for _, k in lengths),
        prefill=pre,
        cached_trace=cells,
        predicted_cached_forward_ms=cached_prediction,
        predicted_all_forward_ms=total,
        raw_ms=raw,
        median_ms=observed,
        signed_error_pct=dict(
            cached_forward_cuda=error(
                cached_prediction, "cuda_event_ms", "cached_forward_sum_cuda_event_ms"
            ),
            cached_forward_only_vs_cached_edge_wall=error(
                cached_prediction, "sync_wall_ms", "cached_edge_sync_wall_ms"
            ),
            prefill_wall=error(pre["table_ms"], "sync_wall_ms", "prefill_sync_wall_ms"),
            forward_only_vs_total_edge_wall=error(
                total, "sync_wall_ms", "total_edge_sync_wall_ms"
            ),
        ),
    )


def validate(a, emit):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    path = Path(a.model).expanduser().resolve(strict=True)
    config = path / "config.json"
    cfg_sha = sha(config)
    require(
        not json.loads(config.read_bytes()).get("quantization_config")
        and not (path / "adapter_config.json").exists(),
        "require an unquantized full local model",
    )
    with Path(a.calibration).open(encoding="utf-8") as f:
        cal = Calibration(f)
    fixtures = load_inputs(Path(a.inputs), cfg_sha, a)
    require(
        all(cal.start["source_sha256"].get(p.name) == sha(p) for p in CORE),
        "calibration source mismatch",
    )
    expected = dict(
        config_sha256=cfg_sha,
        dtype="torch.bfloat16",
        attention="sdpa",
        hidden_states=True,
        batch_size=1,
        temperature=0.0,
    )
    require(
        all(cal.model.get(k) == v for k, v in expected.items())
        and Path(cal.model["model_path"]).resolve() == path,
        "calibration model path, config, dtype, attention or generation mismatch",
    )
    require(
        cal.args.dtype == "bf16"
        and cal.args.hidden_states
        and cal.args.mode in (a.mode, "both"),
        "calibration args mismatch",
    )
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    from src.model_gpu import KVCacheModel

    require(torch.cuda.is_available(), "CUDA required; no CPU timing fallback")
    torch.cuda.set_device(0)
    require(torch.cuda.is_bf16_supported(), "native BF16 CUDA required")
    props = torch.cuda.get_device_properties(0)
    device = dict(
        device=props.name,
        total_memory_bytes=props.total_memory,
        compute_capability=[props.major, props.minor],
        cuda_runtime=torch.version.cuda,
        torch_version=str(torch.__version__),
        transformers_version=transformers.__version__,
    )
    require(
        all(cal.device.get(k) == v for k, v in device.items()),
        "calibration GPU or software fingerprint mismatch",
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(path),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_hidden_states=True,
        )
        .eval()
        .to("cuda:0")
    )
    require(
        type(model).__name__ == cal.model["model_class"]
        and not getattr(model, "is_quantized", False)
        and model.config.output_hidden_states
        and model.config._attn_implementation == "sdpa"
        and model.get_input_embeddings().weight.dtype == torch.bfloat16
        and all(p.device == torch.device("cuda:0") for p in model.parameters())
        and sorted({str(p.dtype) for p in model.parameters()})
        == cal.model["param_dtypes"],
        "loaded model mismatch",
    )
    emit(
        dict(
            record_type="setup",
            calibration_run_id=cal.run_id,
            calibration_sha256=sha(Path(a.calibration)),
            inputs_sha256=sha(Path(a.inputs)),
            model=fixtures["model"],
            config_sha256=cfg_sha,
            **device,
            graph_sizes=cal.args.graph_sizes,
            calibration_contexts=cal.args.contexts,
            calibration_lengths=cal.args.lengths,
            calibration_reps=cal.args.reps,
            source_sha256={p.name: sha(p) for p in (*CORE, *EXTRA)},
        )
    )
    matched, cache = 0, None
    with torch.inference_mode():
        for i, s in enumerate(fixtures["samples"]):
            cap = bench.capacity(cal.args, s["prompt_tokens"])
            limit = getattr(model.config, "max_position_embeddings", cap)
            require(
                s["prompt_tokens"] + a.rounds * (a.block + a.gamma) + 1
                <= min(cap, limit)
                and (a.mode != "graph" or cap <= limit),
                "schedule exceeds model/cache capacity",
            )
            if cache is None or cache.max_length != cap:
                del cache
                gc.collect()
                torch.cuda.empty_cache()
                cache = KVCacheModel(
                    model,
                    temperature=0.0,
                    max_length=cap,
                    use_cuda_graph=(a.mode == "graph"),
                    verify_graph_sizes=cal.args.graph_sizes,
                )
            row = measure_sample(torch, cache, s, cal, a, a.seed + i)
            emit(dict(record_type="sample", **row))
            matched += row["status"] == "ok"
            print(s["id"], row["status"], row["signed_error_pct"], flush=True)
    return matched, len(fixtures["samples"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "inputs", "calibration", "output"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--mode", choices=("graph", "eager"), default="graph")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument(
        "--gamma", type=int, default=3, help="sampled edge extension per round"
    )
    p.add_argument(
        "--block",
        type=int,
        default=4,
        help="actual cached verify input width, including any resync token",
    )
    p.add_argument(
        "--reps",
        type=int,
        default=3,
        help="paired independent wall/event measurements per prompt",
    )
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    if min(a.reps, a.rounds, a.gamma) < 1 or a.block < 2:
        p.error("positive reps, rounds, gamma and block >= 2 required")
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = out.open("x", encoding="utf-8")
    except FileExistsError:
        p.exit(2, f"Refusing to overwrite {out}\n")
    with f:
        run_id = uuid.uuid4().hex

        def emit(row):
            f.write(
                json.dumps(
                    dict(schema=SCHEMA, run_id=run_id, **row),
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())

        emit(
            dict(
                record_type="run_start",
                args=vars(a),
                unix_time=time.time(),
                scope=(
                    "Independent single-edge schedule: external point-mass proposals, "
                    "actual verify/reject and sampled extension. Not a main pipeline "
                    "trace; no little/cloud/policy/network/EOS stopping."
                ),
            )
        )
        try:
            matched, samples = validate(a, emit)
        except Exception as exc:
            emit(dict(record_type="run_end", **bench.failure(exc)))
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return 1
        emit(
            dict(
                record_type="run_end",
                status="ok" if matched == samples else "partial",
                matched=matched,
                samples=samples,
            )
        )
        return int(matched != samples)


if __name__ == "__main__":
    raise SystemExit(main())
