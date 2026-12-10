#!/usr/bin/env python3
"""Export diagnostic pairs of archived A800 and 4090/4060 holdout forward sites.

CPU/stdlib only. Match actual ID tuples, not their lengths, hashes, questions or
nearest calibration cells. Only valid KV prefix tokens (not KV tensor values),
logical and physical input IDs, model config, dispatch, K and capacity are tied.
Neither identical wall-time boundaries nor an exact target *method workload*
follow: the destination ran an independent single-edge schedule. Sites reused by
multiple source ops are the same observations, not independent measurements.
Run with --write to publish exact_matches.csv or --check to compare in memory.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
EDGE = HERE.parents[2] / "experiments/edge_device_model"
CSV = HERE / "exact_matches.csv"
FAMILIES = {
    "llama": ("tiny-llama-1.1b", "4060_expansion/hardware/raw/tiny/tiny-holdout.jsonl"),
    "qwen15": (
        "qwen15-1.8b",
        "4060_expansion/hardware/raw/qwen15-bracket/qwen15-holdout.jsonl",
    ),
    "qwen3": ("qwen3-1.7b", "laptop/run-20261126T175020Z/raw/qwen3-holdout.jsonl"),
}
METHODS = ("cee", "static", "dssd", "dsd", "tk-slt", "cuhlm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def verified_ids(row, field):
    ids = tuple(row[field])
    require(
        all(type(i) is int and i >= 0 for i in ids)
        and digest(ids) == row[field + "_sha256"],
        f"bad {field} payload/hash",
    )
    return ids


class Operand(NamedTuple):
    config: str
    prefix: tuple
    logical: tuple
    physical: tuple
    capacity: int
    mode: str
    bucket: int | None


def target_sites(fixture, sample, args):
    """Reconstruct validate_edge_stage.edge_stage's external blocks and draws."""
    prompt = verified_ids(fixture, "input_ids")
    proposals = verified_ids(fixture, "proposal_ids")
    require(
        fixture["id"] == sample["sample_id"]
        and all(
            sample[k] == fixture[k]
            for k in ("input_ids_sha256", "proposal_ids_sha256", "prompt_tokens")
        ),
        "fixture/sample disagreement",
    )
    require(
        len(prompt) == sample["prompt_tokens"]
        and len(proposals) == fixture["proposal_tokens"],
        "fixture width mismatch",
    )
    out = prompt + tuple(sample["generated_output_ids"])
    require(
        len(out) == len(prompt) + sample["new_tokens"]
        and all(type(i) is int and i >= 0 for i in out),
        "invalid generated_output_ids",
    )
    cap = sample["capacity_tokens"]
    require(
        sample["requested_mode"] == args["mode"] == "graph"
        and sample["cache_class"] == "StaticCache",
        "not a static-graph holdout",
    )
    pre = sample["prefill"]
    require(
        (
            pre["operation"],
            pre["context_tokens"],
            pre["input_tokens"],
            pre["effective_mode"],
            pre["graph_bucket_k"],
        )
        == ("prefill", len(prompt), len(prompt), "eager_static_prefill", None),
        "bad prefill route",
    )
    yield (
        ((), prompt, prompt, cap, pre["effective_mode"], None),
        "prefill",
        0,
        pre,
        [r["prefill_cuda_event_ms"] for r in sample["raw_ms"]],
    )

    rounds, trace = sample["rounds"], sample["cached_trace"]
    require(
        len(rounds) == args["rounds"]
        and len(trace)
        == sample["cached_forwards"]
        == len(rounds) * (1 + args["gamma"]),
        "incomplete round/trace sequence",
    )
    kv, end, pos, site = prompt, len(prompt), 0, 0

    def step(tokens, operation):
        nonlocal kv, site
        r = trace[site]
        q, k = len(tokens), r["graph_bucket_k"]
        require(
            r["operation"] == operation
            and r["context_tokens"] == len(kv)
            and r["input_tokens"] == q,
            "cached_trace context, operation or q disagrees with reconstructed input",
        )
        # All six archived holdouts replay unpadded buckets. Do not invent zero
        # padding for larger buckets: the unused graph buffer can contain old IDs.
        require(
            r["effective_mode"] == "graph_replay"
            and k == q
            and k in sample["captured_sizes"]
            and len(kv) + k <= cap,
            "physical operand unavailable or non-replay target",
        )
        key = (kv, tokens, tokens, cap, "graph_step" if q == 1 else "graph_verify", k)
        result = key, f"cached_trace[{site}]", round_no, r, r["observed_cuda_event_ms"]
        kv += tokens
        site += 1
        return result

    for round_no, decision in enumerate(rounds, 1):
        width = args["block"] if round_no == 1 else args["block"] - 1
        block = proposals[pos : pos + width]
        require(
            len(block) == decision["proposed"] == width
            and len(kv) == end - int(round_no > 1),
            "bad block/resync",
        )
        pos += width
        # From round two, the last sampled ID is committed but not yet in KV.
        yield step(out[len(kv) : end] + block, "verify")
        accepted, keep = decision["accepted"], decision["rollback_to"]
        require(
            0 <= accepted <= width
            and end + accepted == keep
            and decision["rollback_tokens"] == len(kv) - keep,
            "inconsistent accepted/rollback boundary",
        )
        kv = kv[:keep]
        require(kv == out[:keep], "accepted proposal IDs disagree with retained output")
        n = decision["generated"]
        end = keep + 1 + n  # correction/bonus, then n real sampled draws
        require(n == args["gamma"] and end <= len(out), "incomplete sampled extension")
        for _ in range(n):
            yield step(out[len(kv) : len(kv) + 1], "decode")
    require(
        end == len(out) and kv == out[:-1] and site == len(trace),
        "unconsumed output/sites",
    )


def target_index(family):
    name, laptop = FAMILIES[family]
    blob = (EDGE / "holdout/inputs" / (name + ".json")).read_bytes()
    fixture = json.loads(blob)
    config = fixture["config_sha256"]
    require(
        fixture["schema"] == "duodecoding.edge_holdout_inputs.v1",
        "unknown fixture schema",
    )
    index = defaultdict(list)
    for label, file in [
        ("4090", f"autodl/results/{family}-real-stage-r1.jsonl"),
        ("4060", laptop),
    ]:
        start, setup, *samples, footer = jsonl(EDGE / file)
        require(
            [start["record_type"], setup["record_type"], footer["record_type"]]
            == ["run_start", "setup", "run_end"]
            and footer["status"] == "ok"
            and footer["samples"] == len(samples) == 4
            and len({s["sample_id"] for s in samples}) == 4
            and all(s["record_type"] == "sample" for s in samples),
            f"incomplete {file}",
        )
        require(
            all(
                r["schema"] == "duodecoding.edge_holdout.v1"
                and r["run_id"] == start["run_id"]
                for r in (start, setup, *samples, footer)
            ),
            "mixed target run",
        )
        require(
            setup["inputs_sha256"] == hashlib.sha256(blob).hexdigest()
            and setup["config_sha256"] == config
            and setup["model"] == fixture["model"]
            and label in setup["device"],
            "target identity mismatch",
        )
        for f, s in zip(fixture["samples"], samples, strict=True):
            for key, site, round_no, route, times in target_sites(f, s, start["args"]):
                require(
                    len(times) == start["args"]["reps"]
                    and all(math.isfinite(t) and t > 0 for t in times),
                    "bad event reps",
                )
                index[Operand(config, *key)].append(
                    dict(
                        target_device=setup["device"],
                        target_run_id=start["run_id"],
                        target_file=file,
                        target_sample=s["sample_id"],
                        target_site=site,
                        target_round=round_no,
                        target_operation=route["operation"],
                        target_effective_mode=route["effective_mode"],
                        target_event_reps=len(times),
                        target_observed_cuda_event_mean_ms=statistics.mean(times),
                    )
                )
    return fixture, index


def paths(family, method):
    cascade = method in ("cee", "static")
    if family == "llama":
        stem = method + ("-trace-n80-r1" if cascade else "-trace-n8-b1")
        base = EDGE / "a800_main/collected/cells" / stem
        return base / (
            "replay-inputs.jsonl" if cascade else "extra-trace.jsonl"
        ), base / "trace.jsonl" if cascade else None
    stem = f"{family}-{method}-trace-n{80 if cascade else 8}-v1"
    return EDGE / "a800_qwen/collected/cells" / stem / "observe.jsonl", None


def source_rows(path, timing_path):
    """The cascade timer is in a distinct stream. Join by *exact* native op identity."""
    timers = (
        (r for r in jsonl(timing_path) if r["event"] == "forward")
        if timing_path
        else None
    )
    expected_schema = {
        "replay-inputs.jsonl": "duodecoding.replay-inputs.v1",
        "extra-trace.jsonl": "duodecoding.native-baseline-trace/v1",
        "observe.jsonl": "duodecoding.qwen-native-trace/v1",
    }[path.name]
    for r in jsonl(path):
        require(r["schema"] == expected_schema, "unknown source schema")
        if timers is not None and r["event"] == "forward":
            t = next(timers, None)
            fields = (
                "run_id",
                "request_id",
                "op_id",
                "role",
                "stage",
                "round_id",
                "op",
                "cache_method",
                "kv_before",
                "kv_after",
                "input_width",
                "physical_width",
                "cache_capacity",
                "mode",
                "graph_bucket",
                "graph_captures",
            )
            require(
                t is not None and all(t[k] == r[k] for k in fields),
                "replay/timer join failed",
            )
            r.update({k: t[k] for k in ("device", "cuda_timing", "cuda_stream_ms")})
        yield r
    require(timers is None or next(timers, None) is None, "extra timer rows")


def match(family, method, fixture, index):
    path, timing_path = paths(family, method)
    base = path.parent
    loaded = json.loads((base / "loaded.json").read_bytes())["models"]
    receipts = json.loads((base / "inputs.json").read_bytes())["roles"]
    gpu = json.loads((base / "runtime.json").read_bytes())["gpu"]
    config = fixture["config_sha256"]
    roles = {
        role
        for role in loaded
        if receipts[role]["metadata_sha256"]["config.json"] == config
    }
    if not roles:
        return  # in particular, DSD/TK-SLT/CUHLM do not run the middle model
    for role in roles:
        m = loaded[role]
        require(
            m["device"] == "cuda:0"
            and m["dtype"] == "torch.bfloat16"
            and m["attention"] == "sdpa"
            and m["directory"] == receipts[role]["directory"]
            and "A800" in gpu,
            "wrong loaded model/device",
        )

    run_id, request, last_op, completed = None, None, -1, 0
    closed = False
    for r in source_rows(path, timing_path):
        event = r["event"]
        if run_id is None:
            require(event == "session_start", "missing trace header")
            run_id = r["run_id"]
        require(r["run_id"] == run_id and not closed, "mixed or closed trace")
        if event == "request_start":
            require(
                request is None and r["request_id"] == completed,
                "missing/duplicate request",
            )
            request, last_op, stacks = r["request_id"], r["op_id"], {}
            prompt = verified_ids(r, "prompt_ids")
        elif event == "request_end":
            require(request == r["request_id"], "mismatched request end")
            request = None
            completed += 1
        elif event == "session_end":
            require(
                request is None
                and r["complete"]
                and completed
                == r["requests"]
                == (80 if method in ("cee", "static") else 8),
                "incomplete trace",
            )
            closed = True
        elif event in ("forward", "rollback") and r["role"] in roles:
            role, op = r["role"], r["op_id"]
            require(
                request == r["request_id"] and op > last_op, "out-of-order cache op"
            )
            last_op = op
            if timing_path:
                cache = (
                    role  # the cascade replay schema has one cache per role per request
                )
            else:
                cache = r["cache_id"]
                require(
                    r["kv_path_verified"]
                    and r["role_source"] == "decoder_model_identity"
                    and r["model_source"]
                    in (loaded[role]["directory"], receipts[role]["loader_argument"]),
                    "unverified cache/model",
                )
            stack = stacks.setdefault((role, cache), ())
            require(len(stack) == r["kv_before"], "source KV gap")
            if event == "rollback":
                after = r["kv_after"]
                require(
                    0 <= after == min(len(stack), r["requested_end"]),
                    "invalid source rollback",
                )
                stacks[role, cache] = stack[:after]
                continue
            ids, pad = verified_ids(r, "input_ids"), verified_ids(r, "padding_ids")
            full = ids + pad
            require(
                len(ids) == r["input_width"] > 0
                and len(full) == r["physical_width"]
                and len(stack) + len(ids) == r["kv_after"],
                "invalid source widths/endpoint",
            )
            next_stack = stacks[role, cache] = stack + ids  # never append padding
            require(
                next_stack[: len(prompt)] == prompt[: len(next_stack)],
                "source KV diverged inside prompt",
            )
            key = Operand(
                config,
                stack,
                ids,
                full,
                r["cache_capacity"],
                r["mode"],
                r["graph_bucket"],
            )
            # Legacy cascade hooks leave graph_captures null in _decode_step:
            # graph_step/graph_verify are stamped only after actual replay; captures
            # occur in _prefill. Never treat a null prefill counter as zero.
            if r["graph_captures"] != 0 and not (
                timing_path
                and r["graph_captures"] is None
                and r["cache_method"] == "_decode_step"
                and key.mode in ("graph_step", "graph_verify")
            ):
                continue
            for target in index.get(key, ()):
                ms = r["cuda_stream_ms"]
                require(
                    r["cuda_timing"] == "complete"
                    and math.isfinite(ms)
                    and ms > 0
                    and r["device"] == "cuda:0",
                    "invalid source timer",
                )
                yield dict(
                    family=family,
                    model=fixture["model"],
                    model_config_sha256=config,
                    method=method,
                    source_device=gpu,
                    source_run_id=run_id,
                    source_request=request,
                    source_op_id=op,
                    source_role=role,
                    source_cache=cache,
                    source_round=r["round_id"],
                    source_op=r["op"],
                    source_stage=r["stage"],
                    source_operand_file=path.relative_to(EDGE).as_posix(),
                    source_timer_file=(timing_path or path)
                    .relative_to(EDGE)
                    .as_posix(),
                    source_cuda_stream_ms=ms,
                    kv_before=len(stack),
                    logical_q=len(ids),
                    physical_K=len(full),
                    capacity_tokens=key.capacity,
                    mode=key.mode,
                    graph_bucket=key.bucket,
                    kv_prefix_ids_sha256=digest(stack),
                    logical_ids_sha256=digest(ids),
                    physical_ids_sha256=digest(full),
                    **target,
                    scope="operand pair only; not matched wall or method workload",
                )
    require(closed, "missing session footer")


def generate():
    rows = []
    for family in FAMILIES:
        fixture, index = target_index(family)
        for method in METHODS:
            rows.extend(match(family, method, fixture, index))
    return rows


def render(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = p.parse_args()
    rows = generate()
    data = render(rows)
    if args.check:
        require(
            CSV.read_bytes() == data, "exact_matches.csv differs from rebuilt bytes"
        )
    else:
        CSV.write_bytes(data)
    print(f"{'Checked' if args.check else 'Wrote'} {len(rows)} diagnostic site pairs.")
    for family in FAMILIES:
        print(
            family,
            dict(
                Counter(
                    (r["method"], r["target_device"])
                    for r in rows
                    if r["family"] == family
                )
            ),
        )


if __name__ == "__main__":
    main()
