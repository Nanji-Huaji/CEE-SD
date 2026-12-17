#!/usr/bin/env python3
"""Summarize named bench_edge_device.py v1 files on CPU (stdlib only).

One file = one process. Name independent repeats and smoke runs separately.
Timings are steady milliseconds/call, not per token or end-to-end request latency.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

SCHEMA = "duodecoding.edge_device.v1"
CLOCKS = ("cuda_event_ms", "sync_wall_ms")
KINDS = ("calibration", "validation")
SLOT = ("record_type", "operation", "requested_mode", "context_tokens", "input_tokens")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def duration(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def sample_stats(block, reps):
    raw = block["raw"]
    require(isinstance(raw, list) and len(raw) == reps and reps > 0, "raw sample count != reps")
    require(all(duration(x) for x in raw), "invalid raw milliseconds")
    median, mean = st.median(raw), st.fmean(raw)
    for field, expected in (("mean", mean), ("median", median)):
        require(duration(block[field]) and math.isclose(block[field], expected, rel_tol=1e-12),
                f"{field} inconsistent with raw samples")
    q1, _, q3 = st.quantiles(raw, n=4, method="inclusive") if reps > 1 else (None,) * 3
    return dict(n=reps, mean=block["mean"], median=block["median"], q1=q1, q3=q3,
                iqr=q3-q1 if reps > 1 else None, mad=st.median(abs(x-median) for x in raw) if reps > 1 else None)


def validation_score(row, clock):
    """Use the producer's held-out prediction; never fit or impute from validation."""
    actual = row["timings"][clock]["median"] if row["status"] == "ok" else None
    require(actual == row["observed_ms"][clock], f"{clock}: observed_ms inconsistent with successful timing")
    pred = row["predicted_ms"][clock] if row["predicted_ms"] is not None else None
    require(pred is None or duration(pred), f"{clock}: invalid predicted_ms")
    return dict(observed_ms=actual, predicted_ms=pred,
                pct_of_observed=100*pred/actual if pred is not None and actual else None,
                ape_pct=100*abs(pred-actual)/actual if pred is not None and actual else None)


def slot(row):
    return tuple(row[k] for k in SLOT)


def requested_slots(args):
    modes = ("eager", "graph") if args["mode"] == "both" else (args["mode"],)
    for ctx in args["contexts"]:
        for mode in modes:
            yield "calibration", "prefill", mode, ctx, ctx
            for k in args["lengths"]:
                yield "calibration", "decode" if k == 1 else "verify", mode, ctx, k
            if args["validation_lengths"]:
                yield "validation", "cached_sequence", mode, ctx, sum(args["validation_lengths"])


def load_run(name, path):
    run = dict(name=name, path=path, run_id=None, run_start=None, device=None, model=None,
               run_end=None, calibration=[], validation=[])
    with Path(path).open(encoding="utf-8") as fp:
        for n, line in enumerate(fp, 1):
            try:
                row = json.loads(line)
                require(isinstance(row, dict) and row.get("schema") == SCHEMA, f"expected {SCHEMA}")
                kind, rid = row["record_type"], row["run_id"]
                if run["run_start"] is None:
                    require(kind == "run_start" and rid, "expected run_start and run_id")
                    run["run_id"] = rid
                require(rid == run["run_id"], "changed run_id within file")
                require(run["run_end"] is None, "record after run_end")
                if kind in KINDS:
                    require(row["status"] in ("ok", "oom", "error", "unsupported"), "unknown cell status")
                    require(run["model"] is not None and run["device"] is not None, "cell before device/model")
                    if row["status"] == "ok":
                        setting(run, row)  # do not publish unidentified calibration even in single-device mode
                        require(type(row["last_argmax_id"]) is int and row["last_argmax_id"] >= 0,
                                "missing/invalid last_argmax_id on successful cell")
                    row["timings"] = ({c: sample_stats(row["timings"][c], run["run_start"]["args"]["reps"])
                                       for c in CLOCKS} if row["status"] == "ok" else {})
                    if kind == "validation":
                        row["score"] = {c: validation_score(row, c) for c in CLOCKS}
                    row["line"] = n
                    run[kind].append(row)
                elif kind in ("run_start", "device", "model", "run_end"):
                    require(run[kind] is None, f"duplicate {kind}")
                    require(kind != "model" or run["device"] is not None, "model before device")
                    run[kind] = row
                else:
                    raise ValueError(f"unknown record_type {kind!r}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
    require(run["run_start"] is not None, f"{path}: empty file")
    requested = list(requested_slots(run["run_start"]["args"]))
    seen = [slot(r) for kind in KINDS for r in run[kind]]
    observed = set(seen)
    require(len(observed) == len(seen), f"{path}: duplicate cell")
    require(observed <= set(requested), f"{path}: cell not requested by run_start")
    run["missing"] = [dict(zip(SLOT, k), status="missing") for k in requested if k not in observed]
    return run


def setting(run, row):
    """No system paths or device-specific inventory in equivalence; no inferred route."""
    parts = (
        (run["run_start"], ("source_sha256",)),
        (run["run_start"]["args"], ("graph_sizes", "warmup", "reps", "smoke")),
        (run["device"], ("cuda_runtime", "torch_version", "transformers_version")),
        (run["model"], ("config_sha256", "model_class", "dtype", "param_dtypes", "attention",
                        "batch_size", "hidden_states", "temperature")),
        (row, (*SLOT, "input_ids_sha256", "seed", "cached_tokens_before", "capacity_tokens", "effective_mode",
               "graph_bucket_k", "captured_sizes", "cache_class")),
    )
    key = {f: src[f] for src, fields in parts for f in fields}
    if row["record_type"] == "validation":
        key["steps"] = row["steps"]  # ordered contexts, lengths, routes and actual replay Ks
        key["validation_lengths"] = run["run_start"]["args"]["validation_lengths"]
    for f, v in key.items():
        require(f == "graph_bucket_k" or v is not None, f"missing {f} on successful cell")
    for f in ("input_ids_sha256", "config_sha256"):
        require(isinstance(key[f], str) and re.fullmatch("[0-9a-f]{64}", key[f]), f"invalid {f}")
    for filename in ("bench_edge_device.py", "model_gpu.py", "graph_decode.py"):
        require(re.fullmatch("[0-9a-f]{64}", key["source_sha256"].get(filename, "")), f"missing source SHA-256: {filename}")
    return key


def compare(name, left, right):
    """Align requested slots first, including failures without runtime key fields."""
    maps = [{slot(r): r for kind in (*KINDS, "missing") for r in run[kind]} for run in (left, right)]
    cells = []
    for key in dict.fromkeys(k for m in maps for k in m):
        a, b = (m.get(key, {"status": "not_requested"}) for m in maps)
        cell = dict(zip(SLOT, key), left_status=a["status"], right_status=b["status"],
                    status="unavailable", ratio_4060_over_4090=None)
        if a["status"] == b["status"] == "ok":
            ka, kb = setting(left, a), setting(right, b)
            diff = {f: [ka[f], kb[f]] for f in ka if ka[f] != kb[f]}
            if diff:
                cells.append(dict(cell, status="setting_mismatch", mismatches=diff))
                continue
            cell["last_argmax_ids"] = [a["last_argmax_id"], b["last_argmax_id"]]
            if a["last_argmax_id"] != b["last_argmax_id"]:
                cells.append(dict(cell, status="argmax_mismatch"))
                continue
            cell["status"] = "matched"
            cell["ratio_4060_over_4090"] = {
                c: b["timings"][c]["median"] / a["timings"][c]["median"] if a["timings"][c]["median"] else None
                for c in CLOCKS}
        cells.append(cell)
    return dict(name=name, left=left["run_id"], right=right["run_id"], cells=cells)


def repeat_argmax_flags(runs):
    """Diagnostic only for the same device and full setting. Never pool samples."""
    groups = {}
    for run in runs:
        for kind in KINDS:
            for row in run[kind]:
                if row["status"] != "ok":
                    continue
                gpu = run["device"]["device"]
                key = (gpu, json.dumps(setting(run, row), sort_keys=True))
                group = groups.setdefault(key, dict(zip(SLOT, slot(row)), device=gpu, observations=[]))
                group["observations"].append(dict(run=run["name"], line=row["line"], last_argmax_id=row["last_argmax_id"]))
    return [g for g in groups.values() if len({o["last_argmax_id"] for o in g["observations"]}) > 1]


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c if c is not None else "—").replace("|", "\\|").replace("\n", " ") for c in cells) + " |"
    return [line(headers), line(["---"]*len(headers)), *(line(r) for r in rows)]


def spread(row, clock):
    block = row["timings"].get(clock, {})
    return " / ".join(fmt(block.get(k)) for k in ("median", "iqr", "mad"))


def markdown(data):
    ctx = data["context_filter"]
    out = ["# Edge forwards" + (f" at context {ctx}" if ctx is not None else ""), "",
           "Milliseconds per steady batch call. CUDA events and synchronized wall time use separate executions. "
           "Each row stays in its original process. No smoke/main or cross-process pooling.", "",
           "Calibration: **median / IQR / MAD** from individual repetitions (inclusive Q3−Q1; unscaled "
           "median absolute deviation). These describe within-process spread, not confidence intervals. "
           "Calibration excludes validation. Full-precision means and quartiles are available with --json.", "",
           "Validation: a held-out cached sequence on growing positions, not an end-to-end request. "
           "The recorded prediction sums calibration medians at the initial context for matching steps/routes. "
           "APE = 100 × |pred − observed| / observed. A matching final argmax is not proof of identical outputs."]
    if not data["pairs"]:
        out += ["", "**No cross-device pair supplied.** No 4090↔4060 ratio; absence of a device input is not an OOM."]
    for run in data["runs"]:
        a, d, m = run["run_start"]["args"], run["device"] or {}, run["model"] or {}
        end = run["run_end"] or {"status": "incomplete (no run_end)"}
        out += ["", f"## {run['name']}", "", f"Source: {run['path']} · run_id: {run['run_id']} · run_end: {end['status']}."]
        if end.get("error"):
            out.append(end["error"])
        if d:
            out.append(f"GPU: {d['device']} · CUDA {d['cuda_runtime']} · torch {d['torch_version']} · Transformers {d['transformers_version']}.")
        if m:
            out.append(f"Config SHA-256: {m['config_sha256']} · {m['dtype']} · {m['attention']} · hidden states {m['hidden_states']} · batch {m['batch_size']}.")
        out.append(f"Requested K ladder {a['graph_sizes']} (K=1 implicit); {a['warmup']} warmups, {a['reps']} samples/clock/cell.")
        if run["calibration"]:
            out += ["", "**Calibration**", ""] + table(
                ("ctx", "operation", "input", "cap", "request → route", "replay K", "last argmax", "status", "event ms", "wall ms"),
                ((r["context_tokens"], r["operation"], r["input_tokens"], r["capacity_tokens"],
                  f"{r['requested_mode']} → {r['effective_mode'] or '—'}", r["graph_bucket_k"], r["last_argmax_id"],
                  r["status"], *(spread(r, c) for c in CLOCKS)) for r in run["calibration"]))
        if run["validation"]:
            out += ["", f"**Held out** (lengths in order: {a['validation_lengths']})", ""] + table(
                ("ctx", "request", "step routes (actual K)", "clock", "observed ms", "predicted ms", "pred as % observed", "APE %"),
                ((r["context_tokens"], r["requested_mode"], ", ".join(f"{s['effective_mode']}({s['graph_bucket_k']})" for s in r["steps"]) or "—",
                  c, fmt(t["observed_ms"]), fmt(t["predicted_ms"]), fmt(t["pct_of_observed"], 2), fmt(t["ape_pct"], 2))
                 for r in run["validation"] for c, t in r["score"].items()))
        for kind in KINDS:
            for r in run[kind]:
                note = r.get("error") or r.get("prediction_unavailable_reason")
                if note:
                    out.append(f"- {r['status']}: {slot(r)} — {note}")
        if run["missing"]:
            out += ["", "**Requested but missing (no cell record)**", ""] + table(SLOT, (slot(r) for r in run["missing"]))
        elif not run["calibration"] and not run["validation"]:
            out += ["", "No cells requested at this context."]
    for flag in data["same_device_argmax_flags"]:
        out += ["", f"**Argmax mismatch across processes**: {flag['device']}, {slot(flag)}: {flag['observations']}"]
    for pair in data["pairs"]:
        out += ["", f"## Device pair: {pair['name']}", "", "Ratios are 4060 / 4090 same-clock medians, only for matching settings and final argmax.", ""]
        rows = []
        for r in pair["cells"]:
            ratio = r["ratio_4060_over_4090"] or {}
            note = ", ".join(r.get("mismatches", {})) or r.get("last_argmax_ids", "—")
            rows.append((*slot(r), r["left_status"], r["right_status"], r["status"], note, *(fmt(ratio.get(c)) for c in CLOCKS)))
        out += table((*SLOT, "4090", "4060", "comparison", "mismatch fields / argmax IDs", "event ratio", "wall ratio"), rows)
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", nargs=2, metavar=("NAME", "JSONL"), default=[])
    p.add_argument("--pair", action="append", nargs=3, metavar=("NAME", "4090_JSONL", "4060_JSONL"), default=[])
    p.add_argument("--context", type=int, help="show cells at only this initial context (all by default)")
    p.add_argument("--json", action="store_true", help="machine-readable report")
    a = p.parse_args(argv)
    try:
        require(a.run or a.pair, "supply --run or --pair; no file discovery")
        data = dict(runs=[load_run(name, path) for name, path in a.run], pairs=[])
        for name, desktop, laptop in a.pair:
            left, right = load_run(name + "/4090", desktop), load_run(name + "/4060", laptop)
            for run, gpu in ((left, "4090"), (right, "4060")):
                if run["device"] is not None:
                    actual = run["device"]["device"]
                    require(re.search(rf"\b{gpu}\b", actual), f"{run['path']}: expected {gpu}, device record says {actual}")
            data["runs"].extend((left, right))
            data["pairs"].append(compare(name, left, right))
        for field in ("name", "run_id"):
            values = [r[field] for r in data["runs"]]
            require(len(set(values)) == len(values), f"duplicate {field}: supply each named process only once")
        data["context_filter"] = a.context
        if a.context is not None:
            require(any(a.context in r["run_start"]["args"]["contexts"] for r in data["runs"]),
                    f"context {a.context} not requested by any input")
            for run in data["runs"]:
                for kind in (*KINDS, "missing"):
                    run[kind] = [r for r in run[kind] if r["context_tokens"] == a.context]
            for pair in data["pairs"]:
                pair["cells"] = [r for r in pair["cells"] if r["context_tokens"] == a.context]
        data["same_device_argmax_flags"] = repeat_argmax_flags(data["runs"])
        print(json.dumps(data, allow_nan=False, indent=2) if a.json else markdown(data))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
