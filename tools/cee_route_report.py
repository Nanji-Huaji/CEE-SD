"""Audit and compare two counterbalanced passes over the three fixed CEE routes."""

import argparse
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.arp_gpu_report import compare, load_rows, paired
from tools.arp_rl_report import TRACE
from tools.cee_route_cost import bill

ROUTES = ("full", "end_cloud", "edge_cloud")
# Same serialized manifest as arp_rl_experiment.prompts, without loading GSM8K.
SPLIT_SHA256 = "052c2baaa0d61e163ff3340f60b8d03cdc4153f3b6861ce6c0b89795a9d7e59c"
LINKS = ("edge_end_comm_time", "edge_cloud_comm_time", "queuing_time")
BYTES = ("edge_end_data_bytes", "edge_cloud_data_bytes")


def _check(row):
    ids, rounds = row["gen_ids"], row["rounds"]
    if (
        not isinstance(row["correct"], bool)
        or not isinstance(rounds, list)
        or not isinstance(ids, list)
        or not 0 < len(ids) <= 128
    ):
        raise ValueError("Invalid correctness flag, rounds or output length")
    if ids != row["argmax"] or any(
        type(x) is not int or x < 0 for x in ids + row["argmax"]
    ):
        raise ValueError("Generated tokens must match verifier argmax")
    times = (row["time"], row["computation_time"], row["first_compute_s"])
    if any(type(t) not in (int, float) or not 0 < t < math.inf for t in times) or (
        row["first_compute_s"] > row["computation_time"]
    ):
        raise ValueError("Invalid timing")
    full = row["route"] == "full"
    fields = ("inner", "inner_accepted", "outer", "outer_accepted", "committed")
    for i, r in enumerate(rounds):
        if any(type(r.get(k)) is not int for k in fields):
            raise ValueError("Expected integer round counts")
        inner, a, outer, b, committed = (r[k] for k in fields)
        if (
            inner != (5 if full else 0)
            or not 0 <= a <= inner
            or outer != (a + 6 if full else 5)
            or not 0 <= b <= outer
            or not 1 <= committed <= b + 1
            or (i < len(rounds) - 1 and committed != b + 1)
        ):
            raise ValueError("Invalid fixed window, acceptance or commit count")
    if sum(r["committed"] for r in rounds) != len(ids):
        raise ValueError("Committed token count differs from output length")


def _runs(rows, prompts):
    runs = {route: ([], []) for route in ROUTES}
    expected = (
        (rep, route, index, pid)
        for rep, order in enumerate((ROUTES, ROUTES[::-1]), 1)
        for _, index, pid, _ in prompts
        for route in order
    )
    for row, key in zip(rows, expected, strict=True):
        if (
            type(row["repeat"]) is not int
            or type(row["index"]) is not int
            or tuple(row[k] for k in ("repeat", "route", "index", "prompt_id")) != key
        ):
            raise ValueError("Unexpected prompt, repeat or route order")
        _check(row)
        rep, route, index, _ = key
        first, second = runs[route]
        if rep == 2:
            baseline = first[len(second)]
            if any(row[k] != baseline[k] for k in ("gen_ids", "correct", "rounds")):
                raise ValueError(f"{route}: inconsistent repeat for question {index}")
        runs[route][rep - 1].append(row)
    return runs


def _summary(route, runs, prompts, *, mode="honest", shifted=False):
    # Repeated rounds are identical, so both timings share each question's bill.
    first, second = runs
    costs = [
        bill(
            route,
            prompt[-1],
            row["rounds"],
            mode=mode,
            topk=32,
            offset=(i * 37 + 11) % 145 if shifted else 0,
        )
        for i, (prompt, row) in enumerate(zip(prompts, first, strict=True))
    ]
    both = first + second
    totals = {k: sum(c[k] for c in costs) for k in (*LINKS, *BYTES)}
    totals["computation_time"] = sum(r["computation_time"] for r in both) / 2
    totals["wall_time"] = totals["computation_time"] + sum(totals[k] for k in LINKS)
    tokens = sum(len(r["gen_ids"]) for r in first)
    protocol_tps = tokens / totals["wall_time"]
    if shifted or mode == "ids":
        return {"protocol_tps": protocol_tps, **{k: totals[k] for k in BYTES}}

    # Populate the timing fields used by arp_gpu_report.paired on each pass.
    for rows in runs:
        for row, cost in zip(rows, costs, strict=True):
            row["wall_time"] = row["computation_time"] + sum(cost[k] for k in LINKS)
            row["target_forward_times"] = len(row["rounds"])
    totals.update(
        generated_tokens=tokens,
        rounds=sum(len(r["rounds"]) for r in first),
        time=sum(r["time"] for r in both) / 2,
        at_128=sum(len(r["gen_ids"]) == 128 for r in first),
        correct=sum(r["correct"] for r in first),
    )
    rounds = [step for row in first for step in row["rounds"]]
    return {
        "proposals_per_pass": {
            stage: {
                "proposed": sum(step[stage] for step in rounds),
                "accepted": sum(step[stage + "_accepted"] for step in rounds),
                "rejections": sum(
                    step[stage + "_accepted"] < step[stage] for step in rounds
                ),
            }
            for stage in ("inner", "outer")
        },
        "protocol_tps": protocol_tps,
        "decode_tps": tokens / totals["time"],
        "tokens_per_round": tokens / totals["rounds"],
        "argmax_checked_tokens": sum(len(r["argmax"]) for r in both),
        "mean_ttft_s": fmean(r["first_compute_s"] for r in both)
        + fmean(c["first_communication_time"] for c in costs)
        + 0.05,
        "per_pass": totals,
    }


def _paired(full, short):
    runs = dict(head1=full[0], head2=full[1], fit1=short[0], fit2=short[1])
    results = paired(runs, len(full[0]))
    return {
        key: {k: results[key][k] for k in ("change_pct", "question_bootstrap_95_pct")}
        for key in ("protocol_tps", "decode_tps")
    }


def _request_oracle(runs):
    """Hindsight only, on the post-hoc subset with identical outputs.

    One route per prompt, minimizing mean time across both passes, not
    the best single repeat. This does not bound round-level switching.
    """
    wins = dict.fromkeys(ROUTES, 0)
    fixed = dict.fromkeys(ROUTES, 0.0)
    tokens = 0
    total = 0.0
    for i, ref in enumerate(runs["full"][0]):
        if any(runs[r][0][i]["gen_ids"] != ref["gen_ids"] for r in ROUTES):
            continue
        seconds = {r: fmean(rows[i]["wall_time"] for rows in runs[r]) for r in ROUTES}
        for route, elapsed in seconds.items():
            fixed[route] += elapsed
        winner = min(ROUTES, key=seconds.get)
        wins[winner] += 1
        total += seconds[winner]
        tokens += len(ref["gen_ids"])
    if not tokens:
        return None
    best = min(ROUTES, key=fixed.get)
    return {
        "questions": sum(wins.values()),
        "fastest_counts": wins,
        "best_fixed": best,
        "fixed_protocol_tps": {r: tokens / fixed[r] for r in ROUTES},
        "protocol_tps": tokens / total,
        "gain_over_best_fixed_pct": 100 * (fixed[best] / total - 1),
    }


def _queue_only(main):
    """Changing queue alone doesn't alter the WAN trace clock, unlike NTT."""
    fixed, slope = {}, {}
    for r in ROUTES:
        m = main[r]["per_pass"]
        fixed[r] = (m["wall_time"] - m["queuing_time"]) / m["generated_tokens"]
        slope[r] = m["rounds"] / m["generated_tokens"]
    ties = {}
    for r in ROUTES[1:]:
        extra = slope[r] - slope["full"]
        ties[r] = (fixed["full"] - fixed[r]) / extra if extra else None
    return {
        "zero_queue_protocol_tps": {r: 1 / fixed[r] for r in ROUTES},
        "algebraic_tie_with_full_s_per_round": ties,
    }


def make_report(root: Path) -> dict:
    inputs = json.loads((root / "inputs.json").read_text())
    if (
        inputs.get("trace_sha256")
        != hashlib.sha256(Path(TRACE).read_bytes()).hexdigest()
    ):
        raise ValueError("Unexpected WAN trace digest")
    if (inputs["window"], inputs["topk"], inputs["capacity"]) != (5, 32, 608):
        raise ValueError("Unexpected window, topk or capacity")
    splits = inputs["splits"]
    if hashlib.sha256(json.dumps(splits).encode()).hexdigest() != SPLIT_SHA256:
        raise ValueError("Unexpected prompt manifest")
    prompts = [p for p in splits if p[0] == "test"]
    runs = _runs(load_rows(root / "rows.jsonl"), prompts)
    main = {r: _summary(r, runs[r], prompts) for r in ROUTES}
    oracle = _request_oracle(runs)
    all_equal = oracle is not None and oracle["questions"] == len(prompts)
    sensitivity = {
        name: {r: _summary(r, runs[r], prompts, **kw) for r in ROUTES}
        for name, kw in (("ids", {"mode": "ids"}), ("shifted", {"shifted": True}))
    }
    sensitivity["queue_only"] = _queue_only(main)
    if not all_equal:
        sensitivity["identical_output_oracle"] = oracle
    return {
        "inputs": {
            k: inputs[k] for k in ("gpu", "torch", "cuda", "window", "topk", "capacity")
        },
        "split_sha256": SPLIT_SHA256,
        "trace_sha256": inputs["trace_sha256"],
        "questions": len(prompts),
        "routes": main,
        "request_oracle": oracle if all_equal else None,
        "paired": {r: _paired(runs["full"], runs[r]) for r in ROUTES[1:]},
        "output": {
            f"{a}:{b}": compare(runs[a][0], runs[b][0])
            for a, b in combinations(ROUTES, 2)
        },
        "sensitivity": sensitivity,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(make_report(parser.parse_args().root), indent=2, allow_nan=False))
