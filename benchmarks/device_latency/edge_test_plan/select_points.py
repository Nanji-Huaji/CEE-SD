"""Propose edge timing points, without executing a model or reading holdout event shapes.
Run from any working directory: python3 select_points.py > proposed_points.csv
One row locates a real calibration forward. This is an index, not a timing or an operand pack.
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E = ROOT / "experiments/edge_device_model"
Q = E / "a800_qwen"
L = E / "a800_main"


def obj(p):
    return json.loads(p.read_bytes())


def trace(family, method):
    if family == "llama":
        folder, name = (
            ("dssd-trace-n8-b1", "extra-trace.jsonl")
            if method == "dssd"
            else (f"{method}-trace-n80-r1", "trace.jsonl")
        )
        return L / "collected/cells" / folder / name
    n = 8 if method == "dssd" else 80
    return Q / "collected/cells" / f"{family}-{method}-trace-n{n}-v1" / "observe.jsonl"


def main():
    excluded = set(
        obj(Q / "release/fixtures/manifest.json")["global_holdout_request_ids"]
    )
    assert len(excluded) == 16 and 0 in excluded
    assert (
        set(
            obj(L / "release-b1/baseline-calibration/manifest.json")[
                "global_holdout_request_ids"
            ]
        )
        == excluded
    )
    lm = obj(L / "release-r1/analysis/sparse/manifest.json")["arms"]
    assert all(set(lm[m]["holdout_request_ids"]) == excluded for m in ("cee", "static"))
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "family method tier stratum hidden_states kv_capacity mode q K context_axis context_value stratum_calls eligible_edge_calls requests_in_stratum source_trace request_id op_id run_id measured_ms".split()
    )
    for family in ("qwen3", "qwen15", "llama"):
        for method in ("cee", "static", "dssd"):
            src = trace(family, method)
            groups = defaultdict(list)
            stream = defaultdict(float)
            run = None
            with src.open() as f:
                for line in f:
                    if (
                        '"event":"forward"' not in line
                        and '"event": "forward"' not in line
                    ):
                        continue
                    a = json.loads(line)
                    if a["request_id"] in excluded or a["role"] != "draft":
                        continue
                    assert not a["graph_captures"] and a["cache_capacity"] == 768
                    pre = a["op"] == "prefill"
                    width = a["input_width"]
                    rid = a["request_id"]
                    opid = a["op_id"]
                    key = (
                        a["mode"],
                        0 if pre else width,
                        0 if pre else a["physical_width"],
                        pre,
                    )
                    groups[key].append((width if pre else a["kv_before"], rid, opid))
                    stream[key] += a["cuda_stream_ms"]
                    if run is None:
                        run = a["run_id"]
                    assert a["run_id"] == run
            N = sum(map(len, groups.values()))
            total = sum(stream.values())
            assert N > 0 and total > 0
            for key, values in sorted(groups.items(), key=lambda item: -len(item[1])):
                mode, q, K, pre = key
                n = len(values)
                nr = len({v[1] for v in values})
                assert not pre or mode.startswith("eager")
                level = (
                    1
                    if q == K == 1
                    else 2
                    if pre or n / N >= 0.01 or stream[key] / total >= 0.01
                    else 3
                )
                # Tiny groups are kept visible as tail diagnostics; visits from one prompt are not independent.
                qs = (
                    (0, 0.05, 0.5, 0.95, 1)
                    if level == 1
                    else (0, 0.5, 1)
                    if level == 2
                    else (0.5,)
                )
                ordered = sorted(values)
                first = {}
                for row in ordered:
                    first.setdefault(row[0], row)
                used = set()
                for pct in qs:
                    j = max(0, math.ceil(pct * n) - 1)
                    x = ordered[j][0]
                    if x in used:
                        continue
                    used.add(x)
                    _, rid, opid = first[x]
                    w.writerow(
                        [
                            family,
                            method,
                            level,
                            "prefill" if pre else "cached",
                            int(method == "cee"),
                            768,
                            mode,
                            x if pre else q,
                            x if pre else K,
                            "prompt_length" if pre else "kv_before",
                            x,
                            n,
                            N,
                            nr,
                            src.relative_to(ROOT),
                            rid,
                            opid,
                            run,
                            "",
                        ]
                    )


if __name__ == "__main__":
    main()
