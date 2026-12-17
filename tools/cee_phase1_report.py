"""Validate a complete phase-one suite and replay ID-only WAN20 bills offline."""

import argparse
import hashlib
import json
import math
import sys
from itertools import pairwise
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.arp_gpu_report import compare, paired
from tools.arp_rl_report import TRACE
from tools.cee_phase1_plan import Plan, dimensions, plans
from tools.cee_route_cost import QUEUE_S, bill_plan
from tools.cee_route_report import BYTES, LINKS, SPLIT_SHA256

TRACE_SHA256 = "aa59a3a4b37dc5320dab322790d1bcd703cb04cf38b50986baf07b9066f1c419"
INACTIVE = {"end_cloud": "draft", "edge_cloud": "little"}


def _check(row, plan: Plan, prompt_len):
    ids, rounds = row.get("gen_ids"), row.get("rounds")
    if (
        not isinstance(row.get("correct"), bool)
        or not isinstance(rounds, list)
        or not rounds
        or not isinstance(ids, list)
        or not 0 < len(ids) <= 128
        or ids != row.get("argmax")
        or any(type(x) is not int or x < 0 for x in ids + row["argmax"])
    ):
        raise ValueError("Invalid correctness flag, rounds, generated IDs or argmax")

    # Phase one switches at most once, after the first commit. A newly active
    # proposer must ingest the entire committed prefix, not just the new IDs.
    catchup = {}
    counts = ("inner", "inner_accepted", "outer", "outer_accepted", "committed")
    for i, step in enumerate(rounds):
        route = plan.routes[min(i, len(plan.routes) - 1)]
        if not isinstance(step, dict) or step.get("route") != route:
            raise ValueError("Round route disagrees with plan")
        if any(type(step.get(k)) is not int for k in counts):
            raise ValueError("Expected integer round counts")
        full = route == "full"
        carried = step["inner_accepted"] + 1 if full else 0
        if step["inner"] != (plan.window if full else 0) or (
            step["outer"] != carried + plan.window
        ):
            raise ValueError("Wrong proposal window")
        if i == 1 and route != plan.routes[0] and plan.routes[0] in INACTIVE:
            catchup = {INACTIVE[plan.routes[0]]: prompt_len + rounds[0]["committed"]}
        if step.get("catchup") != (catchup if i == 1 else {}) or any(
            type(n) is not int for n in step["catchup"].values()
        ):
            raise ValueError("Wrong cache catchup")
    # bill_plan checks acceptance bounds and permits truncation only at the end.
    if sum(r["committed"] for r in rounds) != len(ids):
        raise ValueError("Commit count differs from generated IDs")
    times = [
        row.get(k) for k in ("time", "computation_time", "first_compute_s", "sync_s")
    ]
    if any(type(t) not in (int, float) or not 0 <= t < math.inf for t in times):
        raise ValueError("Missing or invalid timing")
    local, compute, first, sync = times
    if (
        not (local > 0 and 0 < first <= compute)
        or bool(catchup) != (sync > 0)
        or first + sync > compute + 1e-6
    ):
        raise ValueError("Inconsistent first commit or catchup timing")


def _runs(rows, design, prompts, repeats):
    runs = {p.name: [[] for _ in range(repeats)] for p in design}
    expected = (
        (rep, prompt, plan)
        for rep in range(1, repeats + 1)
        for prompt in prompts
        for plan in (design if rep == 1 else design[::-1])
    )
    for row, (rep, (_, index, pid, length), plan) in zip(rows, expected, strict=True):
        if (
            not isinstance(row, dict)
            or type(row.get("index")) is not int
            or type(row.get("repeat")) is not int
            or (row["index"], row.get("prompt_id"), row["repeat"], row.get("plan"))
            != (index, pid, rep, plan.name)
        ):
            raise ValueError(
                f"Expected repeat {rep}, question {index}, plan {plan.name}"
            )
        _check(row, plan, length)
        passes = runs[plan.name]
        current = passes[rep - 1]
        if rep > 1:
            ref = passes[0][len(current)]
            if any(row[k] != ref[k] for k in ("gen_ids", "correct", "rounds")):
                raise ValueError(
                    f"{plan.name}: inconsistent repeat for question {index}"
                )
        current.append(row)
    return runs


def _summary(runs, prompts):
    first = runs[0]
    all_rows = [row for rows in runs for row in rows]
    totals = {
        k: sum(row[k] for row in all_rows) / len(runs)
        for k in ("time", "computation_time", "sync_s")
    }
    steps = [s for row in first for s in row["rounds"]]
    tokens = sum(len(row["gen_ids"]) for row in first)
    totals.update(
        generated_tokens=tokens,
        rounds=len(steps),
        at_128=sum(len(row["gen_ids"]) == 128 for row in first),
        correct=sum(row["correct"] for row in first),
        switches=sum(
            a["route"] != b["route"]
            for row in first
            for a, b in pairwise(row["rounds"])
        ),
        catchup_tokens=sum(sum(s["catchup"].values()) for s in steps),
    )

    # Both passes share the same decisions. Catchup is inside computation_time;
    # switch control is inside edge_end_data_bytes. Never add either twice.
    def bills(mode):
        return [
            bill_plan(p[-1], row["rounds"], mode=mode)
            for p, row in zip(prompts, first, strict=True)
        ]

    costs = bills("ids")
    for k in (*LINKS, *BYTES, "switch_control_bytes"):
        totals[k] = sum(c[k] for c in costs)
    totals["wall_time"] = totals["computation_time"] + sum(totals[k] for k in LINKS)
    for rows in runs:
        for row, c in zip(rows, costs, strict=True):
            row["wall_time"] = row["computation_time"] + sum(c[k] for k in LINKS)
            row["target_forward_times"] = len(row["rounds"])
    honest = bills("honest")
    honest_s = totals["computation_time"] + sum(c[k] for c in honest for k in LINKS)
    return {
        "protocol_tps": tokens / totals["wall_time"],
        "decode_tps": tokens / totals["time"],
        "tokens_per_round": tokens / len(steps),
        "argmax_checked_tokens": tokens * len(runs),
        "mean_ttft_s": fmean(r["first_compute_s"] for r in all_rows)
        + fmean(c["first_communication_time"] for c in costs)
        + QUEUE_S,
        "per_pass": totals,
        "honest": {
            "protocol_tps": tokens / honest_s,
            **{k: sum(c[k] for c in honest) for k in BYTES},
        },
    }


def _paired(full, other):
    """No speedup claim for smoke, or for questions with different outputs."""
    result = compare(full[0], other[0])
    n = result["identical"]
    result["identical_only"] = None
    if n and len(full) == 2:
        runs = {
            f"{arm}{rep}": [r for r in rows if r["index"] not in result["first_diff"]]
            for arm, passes in (("head", full), ("fit", other))
            for rep, rows in enumerate(passes, 1)
        }
        delta = paired(runs, n)["protocol_tps"]
        result["identical_only"] = {
            "full_protocol_tps": delta["head"],
            "protocol_tps": delta["fit"],
            "change_pct": delta["change_pct"],
            "question_bootstrap_95_pct": delta["question_bootstrap_95_pct"]
            if n > 1
            else None,
        }
    return result


def make_report(root: Path) -> dict:
    inputs = json.loads((root / "inputs.json").read_text())
    suite = inputs.get("suite")
    questions, repeats = dimensions(suite)
    design = plans(suite)
    if (
        inputs.get("trace_sha256") != TRACE_SHA256
        or hashlib.sha256(Path(TRACE).read_bytes()).hexdigest() != TRACE_SHA256
    ):
        raise ValueError("Unexpected WAN trace digest")
    if (
        hashlib.sha256(json.dumps(inputs.get("splits")).encode()).hexdigest()
        != SPLIT_SHA256
    ):
        raise ValueError("Unexpected prompt manifest")
    if (
        (inputs.get("topk"), inputs.get("capacity")) != (32, 608)
        or not all(inputs.get(k) for k in ("gpu", "torch", "cuda"))
        or inputs.get("plans")
        != [dict(name=p.name, routes=list(p.routes), window=p.window) for p in design]
    ):
        raise ValueError("Unexpected run conditions or plan manifest")
    prompts = [p for p in inputs["splits"] if p[0] == "test"][:questions]
    raw = (root / "rows.jsonl").read_bytes()
    runs = _runs(map(json.loads, raw.splitlines()), design, prompts, repeats)
    summaries = {name: _summary(rows, prompts) for name, rows in runs.items()}
    return {
        "suite": suite,
        "questions": questions,
        "repeats": repeats,
        "inputs": {k: inputs[k] for k in ("gpu", "torch", "cuda", "topk", "capacity")},
        "split_sha256": SPLIT_SHA256,
        "trace_sha256": TRACE_SHA256,
        "rows_sha256": hashlib.sha256(raw).hexdigest(),
        "plans": summaries,
        "paired_vs_full_5": {
            name: _paired(runs["full-5"], rows)
            for name, rows in runs.items()
            if name != "full-5"
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(make_report(parser.parse_args().root), indent=2, allow_nan=False))
