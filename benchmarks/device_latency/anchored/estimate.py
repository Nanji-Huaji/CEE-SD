"""Orin / RTX 4090 / A800 conditional main20 replay. No GPU or network.

Use --legacy only to reproduce the retired GSM8K tables with the old Middle DSSD.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from anchors import Anchors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
D = ROOT / "experiments/edge_device_model"
FAMILIES = ("llama", "qwen15", "qwen3")
METHODS = ("cee", "static", "dssd", "dsd", "tk-slt", "cuhlm", "ar", "sd")
SMALL = dict(llama="llama-68m", qwen15="qwen15-0.5b", qwen3="qwen3-0.6b")
MID = dict(llama="tiny-1.1b", qwen15="qwen15-1.8b", qwen3="qwen3-1.7b")
SOURCES = {}


def track(p):
    k = p.relative_to(ROOT).as_posix()
    if k not in SOURCES:
        digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        SOURCES[k] = digest.hexdigest()
    return p


def obj(p):
    return json.loads(track(p).read_bytes())


def lines(p):
    with track(p).open() as f:
        for line in f:
            yield json.loads(line)


def only(it):
    (x,) = it
    return x


def csvout(path, rows):
    assert rows
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dig(s):
    return hashlib.sha256(s.encode()).hexdigest()


def scenarios(fam, *, legacy=False):
    if not legacy:
        return [("orin", "4090")]
    boards = [("4060", "4090")]
    if fam == "llama":
        boards += [("orin", "4060"), ("orin", "4090")]
    return boards


def role_mapping(fam, m, small="orin", mid="4090"):
    """Migrating runtime roles. The Target (and any local control) stays on A800."""
    if m in ("cee", "static"):
        return {"little": (small, SMALL[fam]), "draft": (mid, MID[fam])}
    if m in ("dsd", "dssd", "tk-slt", "cuhlm"):
        return {"draft": (small, SMALL[fam])}
    if m not in ("sd", "ar"):
        raise ValueError(f"unrecognized method {m!r}")
    return {}


def paths(fam, m, *, legacy=False):
    if m == "dssd" and not legacy:
        raise ValueError("Historical Middle DSSD is invalid for main20")
    if fam == "llama":
        base = D / "a800_main/collected/cells"
        stem = m
        clean = base / (stem + "-clean-n80-" + ("r1" if m in ("cee", "static") else "b1"))
        if m not in ("ar", "sd"):
            cascade = m in ("cee", "static")
            trace = base / (stem + ("-trace-n80-r1" if cascade else "-trace-n8-b1"))
            stream = trace / ("trace.jsonl" if cascade else "extra-trace.jsonl")
    else:
        base = D / "a800_qwen/collected/cells"
        stem = fam + "-" + m
        clean = base / (stem + "-clean-n80-v1")
        if m not in ("ar", "sd"):
            trace = base / (stem + "-trace-n" + ("80" if m in ("cee", "static") else "8") + "-v1")
            stream = trace / "observe.jsonl"
    return clean, None if m in ("ar", "sd") else (trace, stream)


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-7), (x, y)


def load(fam, m, *, legacy=False):
    clean, tp = paths(fam, m, legacy=legacy)
    rows = list(lines(only(clean.glob("*gsm8k.jsonl"))))
    met = obj(only(clean.glob("*metrics.json")))
    assert len(rows) == 80 and all(
        r["new_tokens"] == len(r["gen_ids"]) > 0 and r["time"] > 0 for r in rows
    )
    close(sum(r["new_tokens"] for r in rows), met["generated_tokens"])
    assert met["eval_dataset"] == "gsm8k" if "eval_dataset" in met else True
    close(met["queuing_time"], 0.05 * met["target_forward_times"])
    assert met["min_bandwidth_mbps"] == 2
    if not tp:
        return rows, met, None
    td, stream = tp
    trows = list(lines(only(td.glob("*gsm8k.jsonl"))))
    tm = obj(only(td.glob("*metrics.json")))
    n = len(trows)
    assert n == (80 if m in ("cee", "static") else 8)
    fwd = [[] for _ in range(n)]
    wire = [0.0] * n
    nc = Counter()
    visited = set()
    run = None
    for e in lines(stream):
        if run is None:
            run = e["run_id"]
        assert run == e["run_id"]
        i = e["request_id"]
        k = e["event"]
        if i is None:
            continue
        assert 0 <= i < n
        if k == "forward":
            assert (
                e["cuda_timing"] == "complete" and e["cuda_stream_ms"] >= 0 and e["device"] == "cuda:0"
            )
            if i > 0:
                assert not e["graph_captures"], "unexpected cold graph event on warm request"
            fwd[i].append(
                {
                    a: e.get(a)
                    for a in (
                        "role",
                        "op",
                        "mode",
                        "kv_before",
                        "input_width",
                        "physical_width",
                        "cache_capacity",
                        "graph_bucket",
                        "cuda_stream_ms",
                    )
                }
            )
            nc[e["role"]] += 1
        elif k in ("settlement", "link"):
            wire[i] += e["simulated_s"]
        elif k == "sample":
            assert i not in visited and e["question_sha256"] == dig(rows[i]["question"])
            visited.add(i)
    assert visited == set(range(n))
    for i, t in enumerate(trows):
        assert all(
            t[k] == rows[i][k] for k in ("gen_ids", "question", "prompt_len", "correct", "new_tokens")
        ), (fam, m, i, "clean vs traced identity")
    for role in ("little", "draft", "target"):
        assert nc[role] == tm[role + "_forward_times"]
    close(sum(wire), tm["communication_time"])
    close(0.05 * nc["target"], tm["queuing_time"])
    return rows, met, (trows, fwd, wire)


def scale_credit(clean, trace, all_ms):
    assert clean > 0 and trace > 0 and all_ms > 0
    # A model, not a recovered uninstrumented GPU interval: allocate trace fraction
    # proportionally to clean wall, never inflate an event or debit more than wall.
    return min(1, clean / trace, 1000 * clean / all_ms)


def legacy_case(fam, m, sd, md, rows, met, trace, anchors, summaries, requests, shapes, validations):
    # Byte-reproduction only: the retired DSSD actually loaded the Middle model.
    plan = {"draft": (md, MID[fam])} if m == "dssd" else role_mapping(fam, m, sd, md)
    base = {"family": fam, "method": m, "small_board": sd, "middle_board": md, "target_board": "A800"}
    local = not plan
    byrole = defaultdict(Counter)
    per = []
    role_rows = []
    n = len(trace[0]) if trace else 0
    if not local:
        trows, fw, wire = trace
        for i in range(1, n):
            c = rows[i]["time"]
            t = trows[i]["time"]
            events = fw[i]
            F = sum(e["cuda_stream_ms"] for e in events)
            credit = scale_credit(c, t, F)
            qsum = Counter()
            qrole = defaultdict(Counter)
            for e in events:
                role = e["role"]
                if role not in plan:
                    continue
                board, model = plan[role]
                p = anchors.estimate(board, model, e)
                rolecost = qrole[role]
                rolecost["all_calls"] += 1
                if p is None:
                    rolecost["no_anchor"] += 1
                    continue
                src = e["cuda_stream_ms"] / 1000
                new = p["ms"] / 1000
                stress = p["stress_ms"] / 1000
                assert math.isfinite(new) and 0 < new and math.isfinite(stress) and stress > 0
                fixed_f = dict(e)
                if e["op"] == "prefill":
                    fixed_f.update(input_width=320, physical_width=320)
                else:
                    fixed_f.update(kv_before=320)
                rep = anchors.estimate(board, model, fixed_f)
                assert rep is not None
                rolecost.update(
                    dict(
                        fixed320_new_s=rep["ms"] / 1000,
                        anchored_calls=1,
                        proxy_width_calls=int(p["proxy_width"]),
                        out_of_kv_grid_calls=int(p["kv_extrapolated"]),
                        capacity_proxy_calls=int(p["capacity_proxy"]),
                        source_raw_s=src,
                        old_credit_s=src * credit,
                        new_s=new,
                        shape_stress_new_s=stress,
                        delta_s=new - src * credit,
                    )
                )
                k = (
                    fam,
                    m,
                    sd,
                    md,
                    role,
                    model,
                    board,
                    e["mode"],
                    e["input_width"] if e["op"] != "prefill" else "var",
                    e["physical_width"] if e["op"] != "prefill" else "var",
                    p["grade"],
                    p["clock"],
                )
                sc = shapes[k]
                sc["n"] += 1
                sc["dest_s"] += new
                sc["source_stream_s"] += src
                sc["old_credit_s"] += src * credit
            role_rows.append(qrole)
            for role, rc in qrole.items():
                byrole[role].update(rc)
                qsum.update(rc)
            qsum.update(
                dict(
                    target_calls=sum(e["role"] == "target" for e in events),
                    simulated_comm_s=wire[i],
                    trace_wall_s=t,
                    all_stream_s=F / 1000,
                )
            )
            per.append(qsum)
            requests.append(
                {
                    **base,
                    "ordinal": i,
                    "question_sha256": dig(rows[i]["question"]),
                    "prompt_tokens": rows[i]["prompt_len"],
                    "output_tokens": rows[i]["new_tokens"],
                    "clean_s": c,
                    "trace_s": t,
                    "all_trace_forward_s": F / 1000,
                    "source_credit_fraction": credit,
                    "all_moved_calls": qsum["all_calls"],
                    "anchored_calls": qsum["anchored_calls"],
                    "width_proxy_calls": qsum["proxy_width_calls"],
                    "no_anchor_calls": qsum["no_anchor"],
                    "dest_s": qsum["new_s"],
                    "raw_source_s": qsum["source_raw_s"],
                    "old_credit_s": qsum["old_credit_s"],
                    "compute_conditional_s": c + qsum["delta_s"],
                    "ledger_comm_s": wire[i],
                    "ledger_queue_s": 0.05 * qsum["target_calls"],
                }
            )
    if n == 80:
        train = defaultdict(Counter)
        for rr in role_rows[:7]:
            for role, rc in rr.items():
                train[role].update(rc)
        total_abs = total_dest = total_pred = 0.0
        for rr in role_rows[7:]:
            actual = sum(rc["new_s"] for rc in rr.values())
            pred = sum(
                train[role]["new_s"] / train[role]["all_calls"] * rc["all_calls"]
                for role, rc in rr.items()
            )
            total_abs += abs(actual - pred)
            total_pred += pred
            total_dest += actual
        validations.append(
            {
                **base,
                "fit_ordinals": "1..7",
                "test_ordinals": "8..79",
                "test_requests": 72,
                "dest_cost_from_7_role_means_s": total_pred,
                "dest_cost_from_all_test_shapes_s": total_dest,
                "sum_abs_error_s": total_abs,
                "shape_reconstruction_wape": total_abs / total_dest,
            }
        )
    for scope in (
        ("common_warm7", "full80") if local or n == 8 else ("common_warm7", "observed_warm79", "full80")
    ):
        indices = list(
            range(1, 8)
            if scope == "common_warm7"
            else range(1, 80)
            if scope == "observed_warm79"
            else range(80)
        )
        full = scope == "full80"
        h = Counter()
        extrap = []
        if not local:
            if full:
                for role, rc in byrole.items():
                    N = met[role + "_forward_times"]
                    assert rc["all_calls"] and N >= rc["all_calls"]
                    w = N / rc["all_calls"]
                    extrap.append(f"{role}:{N}/{int(rc['all_calls'])}")
                    # Include all actual WARM requests once; fill the missing calls at
                    # this role's warm mean, not 80/8 times a request mean.
                    h.update({k: v * w for k, v in rc.items()})
            else:
                for i in indices:
                    h.update(per[i - 1])
        a = sum(rows[i]["time"] for i in indices)
        tokens = sum(rows[i]["new_tokens"] for i in indices)
        new = h["new_s"]
        old = h["old_credit_s"]
        cond = a + new - old
        assert cond > 0 and old <= a, "extrapolated source credit exceeds the entire clean clock"
        if full:
            wire = met["communication_time"]
            queue = met["queuing_time"]
            proto = met["wall_time"] + new - old
        else:
            wire = 0 if local else h["simulated_comm_s"]
            queue = (0.05 * tokens if m == "ar" else None) if local else 0.05 * h["target_calls"]
            proto = None
        # Do not label C+wire+queue as the archived protocol clock.
        summaries.append(
            {
                **base,
                "scope": scope,
                "n": len(indices),
                "output_tokens": tokens,
                "status": "observed_A800_local_reference"
                if local
                else "hybrid_missing_fwd_anchor"
                if h["no_anchor"]
                else "conditional_call_mix_N80"
                if full
                else "conditional_observed_trace_counts",
                "trace_n": n,
                "calibration_hidden_states": None if local else True,
                "source_role_hidden_states": None if local else m == "cee",
                "calibration_workload": (
                    "none"
                    if local
                    else f"ordinals 1..{n - 1}"
                    if full
                    else f"ordinals {indices[0]}..{indices[-1]}"
                ),
                "role_extrapolation_full_over_warm_calls": ";".join(extrap),
                "moved_calls": h["all_calls"],
                "anchored_calls": h["anchored_calls"],
                "width_proxy_calls": h["proxy_width_calls"],
                "out_of_kv_grid_calls": h["out_of_kv_grid_calls"],
                "capacity_proxy_calls": h["capacity_proxy_calls"],
                "missing_calls": h["no_anchor"],
                "A800_clean_s": a,
                "A800_clean_tps": tokens / a,
                "A800_trace_event_raw_s": h["source_raw_s"],
                "A800_clean_credit_proxy_s": old,
                "dest_conditional_s": new,
                "dest_width_stress_s": h["shape_stress_new_s"],
                "delta_s": new - old,
                "fixed320_dest_s": h["fixed320_new_s"],
                "fixed320_compute_tps": tokens / (a + h["fixed320_new_s"] - old),
                "fixed320_native_protocol_tps": None
                if not full
                else tokens / (met["wall_time"] + h["fixed320_new_s"] - old),
                "conditional_compute_s": cond,
                "conditional_compute_tps": tokens / cond,
                "no_old_credit_tps": tokens / (a + new),
                "width_stress_tps": tokens / (a + h["shape_stress_new_s"] - old),
                "ledger_comm_s": wire,
                "ledger_queue_s": queue,
                "serial_compute_plus_ledger_tps": None
                if queue is None
                else tokens / (cond + wire + queue),
                "native_protocol_baseline_s": met["wall_time"] if full else None,
                "conditional_native_protocol_tps": tokens / proto if proto else None,
                "no_old_credit_native_protocol_tps": tokens / (met["wall_time"] + new) if full else None,
                "width_stress_native_protocol_tps": tokens
                / (met["wall_time"] + h["shape_stress_new_s"] - old)
                if full
                else None,
            }
        )


def legacy_generate(dest):
    SOURCES.clear()
    anchors = Anchors(D, main20=False)
    sums = []
    req = []
    validations = []
    shapes = defaultdict(Counter)
    dest.mkdir(exist_ok=False, parents=True)
    for fam in FAMILIES:
        for method in METHODS:
            rows, metrics, trace = load(fam, method, legacy=True)
            for sb, mb in scenarios(fam, legacy=True):
                legacy_case(fam, method, sb, mb, rows, metrics, trace, anchors, sums, req, shapes, validations)

    def tidy(rows):
        return [{k: (round(v, 9) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]

    csvout(dest / "mix_validation.csv", tidy(validations))
    csvout(dest / "estimates.csv", tidy(sums))
    csvout(dest / "requests.csv", tidy(req))
    col = (
        "family",
        "method",
        "small_board",
        "middle_board",
        "role",
        "model",
        "board",
        "source_mode",
        "logical_q",
        "physical_K",
        "anchor_grade",
        "clock",
    )
    csvout(
        dest / "call_groups.csv",
        tidy(
            [
                {**dict(zip(col, k)), **v}
                for k, v in sorted(shapes.items(), key=lambda x: tuple(map(str, x[0])))
            ]
        ),
    )
    csvout(dest / "target_calibration.csv", anchors.cells)
    (dest / "input_sha256.json").write_text(
        json.dumps({**SOURCES, **anchors.sources}, sort_keys=True, indent=2) + "\n"
    )
    return sums


def generate(dest, *, legacy=False):
    if not __debug__:
        raise RuntimeError("The evidence checks require Python without -O")
    if legacy:
        return legacy_generate(dest)
    from replay import build
    return build(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--check", action="store_true")
    p.add_argument("--legacy", action="store_true", help="reproduce retired Middle-DSSD tables only")
    a = p.parse_args()
    if a.check:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t) / "tables"
            generate(tmp, legacy=a.legacy)
            pub = HERE / "tables" if a.legacy else HERE.parent / "main20"
            assert sorted(p.name for p in tmp.iterdir()) == sorted(p.name for p in pub.iterdir())
            for f in tmp.iterdir():
                assert f.read_bytes() == (pub / f.name).read_bytes(), f.name
        print(f"Verified {pub.name} result tables and input hashes byte-for-byte.")
    else:
        generate(a.out, legacy=a.legacy)


if __name__ == "__main__":
    main()
