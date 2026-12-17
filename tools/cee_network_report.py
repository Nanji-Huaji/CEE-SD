"""Compare four frozen CEE groups within each measured network scenario.

Rates are ratios of totals. A draw selects complete questions, including every
selected temperature and all four arms. Changes are candidate/base - 1, so a
negative WAN change means fewer bytes. The legacy sampler shares the seed, not
necessarily the output or the random draws, with shared_match.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import cee_temperature_report as temp
from tools.cee_credit import compute_costs
from tools.check_cee_temperature import check_actions

V3 = "v3:rejection"
FIXED = "fixed:shared_match"
CALIBRATED = "calibrated:shared_match"
NEW = "new:shared_match"
GROUPS = (V3, FIXED, CALIBRATED, NEW)
PAIRS = ((V3, NEW), (FIXED, NEW), (CALIBRATED, NEW), (V3, FIXED), (V3, CALIBRATED))
NETWORK = ("bw_mbps", "ntt_ms", "queue_ms", "mode")
METRICS = ("estimated_tps", "protocol_tps", "decode_tps", "wan_bytes_per_token")
# cee_temperature.configure sets these without logging any controller actions.
FIXED_THRESHOLDS = {"little": 0.6, "main": 0.7}


def _network(data):
    if not isinstance(data, dict):
        raise ValueError("expected network object")
    for k in ("bw_mbps", "ntt_ms", "queue_ms"):
        if not temp.nonnegative(data[k]) or (k == "bw_mbps" and not data[k]):
            raise ValueError(f"invalid network {k}")
    if not isinstance(data["mode"], str) or not data["mode"].strip():
        raise ValueError("invalid network mode")
    return {k: data[k] for k in NETWORK}


def _check_row(r, costs):
    temp.check_and_price(r, costs)
    name = r["scenario"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("invalid scenario")
    if r["split"] != "test" or r["repeat"] != 1:
        raise ValueError("expected split=test and repeat=1")
    if type(r["prompt_len"]) is not int or r["prompt_len"] <= 0:
        raise ValueError("invalid prompt_len")
    if not r["edge_cloud_data_bytes"]:
        raise ValueError("expected positive WAN bytes")
    group = f"{r['arm']}:{r['verification']}"
    if group not in GROUPS:
        raise ValueError(f"unexpected group {group}")
    return name, _network(r["network"]), group


def _read(paths, costs):
    networks = {}
    grids = defaultdict(lambda: defaultdict(dict))
    for path in map(Path, paths):
        if path.is_dir():
            path /= "rows.jsonl"
        with path.open() as stream:
            line = 0
            for line, raw in enumerate(stream, 1):
                try:
                    r = json.loads(raw)
                    name, net, group = _check_row(r, costs)
                    if networks.setdefault(name, net) != net:
                        raise ValueError(f"inconsistent network for {name}")
                    key = r["index"], float(r["temp"])
                    slot = grids[name][key]
                    if group in slot:
                        raise ValueError(f"duplicate {name} {key} {group}")
                    slot[group] = r
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path}:{line}: {exc}") from exc
            if not line:
                raise ValueError(f"{path}: no measurements")
    if not grids:
        raise ValueError("no measurement inputs")
    return networks, grids


def _group(rows, temperatures, hist):
    g = temp.aggregate(rows)
    tokens = g["generated_tokens"]
    g["mean_output_tokens"] = tokens / len(rows)
    g["edge_end_bytes_per_token"] = g["edge_end_data_bytes"] / tokens
    g["per_128"] = {
        k: 128 * g[k] / tokens
        for k in (
            "little_forward_times",
            "draft_forward_times",
            "computation_time",
            "estimated_computation_time",
            "communication_time",
            "queuing_time",
            "edge_cloud_data_bytes",
            "edge_end_data_bytes",
        )
    }
    arm = rows[0]["arm"]
    fixed = arm in ("fixed", "calibrated")
    g["threshold_source"] = "configuration" if fixed else "actions"
    n = 0 if fixed else g["target_forward_times"] - len(rows)
    g["effective_decisions_per_policy"] = n
    for role, default in FIXED_THRESHOLDS.items():
        mean = default
        if not fixed:
            counts = [hist[arm][str(t)][role] for t in temperatures]
            if sum(c.total() for c in counts) != n:
                raise ValueError(f"{arm}: incomplete effective {role} thresholds")
            total = math.fsum(float(v) * k for c in counts for v, k in c.items())
            mean = total / n if n else None
        g[f"{role}_threshold_mean"] = mean
    return g


def _bootstrap(rows, width, draws):
    # Each contiguous block is one question, not independent temperature rows.
    def totals(field):
        values = np.array([r[field] for r in rows], dtype=float)
        by_question = values.reshape(-1, width).sum(axis=1)
        return by_question[draws].sum(axis=1)

    tokens = totals("generated_tokens")
    rates = {metric: tokens / totals(key) for metric, key in temp.TIMES.items()}
    rates["wan_bytes_per_token"] = totals("edge_cloud_data_bytes") / tokens
    return rates


def _summarize(slots, temperatures, hist, draws):
    groups, samples = {}, {}
    for name in GROUPS:
        rows = [slot[name] for slot in slots]
        groups[name] = _group(rows, temperatures, hist)
        samples[name] = _bootstrap(rows, len(temperatures), draws)

    paired = []
    for base, candidate in PAIRS:
        pair = dict(base=base, candidate=candidate)
        pair["exact_sequences"] = sum(
            slot[base]["gen_ids"] == slot[candidate]["gen_ids"] for slot in slots
        )
        for m in METRICS:
            delta = 100 * (samples[candidate][m] / samples[base][m] - 1)
            pair[m] = {
                "change_pct": 100 * (groups[candidate][m] / groups[base][m] - 1),
                "question_bootstrap_95_pct": np.percentile(delta, [2.5, 97.5]).tolist(),
            }
        paired.append(pair)
    return dict(
        temperatures=temperatures,
        questions=draws.shape[1],
        rows_per_arm=len(slots),
        groups=groups,
        paired=paired,
    )


def _scenario(grid):
    questions = sorted({i for i, _ in grid})
    temperatures = sorted({t for _, t in grid})
    seen = set()
    hist = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for i in questions:
        prompts = set()
        for t in temperatures:
            slot = grid.get((i, t), {})
            missing = sorted(set(GROUPS) - slot.keys())
            if missing:
                raise ValueError(f"index={i} T={t}: missing {missing}")
            if len({r["seed"] for r in slot.values()}) != 1:
                raise ValueError(f"index={i} T={t}: unpaired seeds")
            for group, r in slot.items():
                prompts.add((r["prompt_id"], r["prompt_len"]))
                try:
                    # Checks both full histories and counts only threshold[:-1].
                    check_actions(r, hist)
                except (KeyError, TypeError, AttributeError, ValueError) as exc:
                    raise ValueError(f"index={i} T={t} {group}: {exc}") from exc
        if len(prompts) != 1:
            raise ValueError(f"index={i}: unpaired prompt_id or prompt_len")
        pid, _ = prompts.pop()
        if pid in seen:
            raise ValueError(f"ambiguous prompt_id {pid}")
        seen.add(pid)

    n = len(questions)
    draws = np.random.default_rng(temp.SEED).integers(n, size=(temp.SAMPLES, n))

    def summary(temps):
        slots = [grid[i, t] for i in questions for t in temps]
        return _summarize(slots, temps, hist, draws)

    pooled = {"all": summary(temperatures)}
    positive = [t for t in temperatures if t > 0]
    if positive:
        pooled["positive"] = summary(positive)
    individual = {str(t): summary([t]) for t in temperatures}
    return dict(temperatures=individual, pooled=pooled)


def make_report(paths):
    """Merge files/directories, requiring a full observed grid per scenario."""
    costs = compute_costs(json.loads((temp.ROOT / temp.COST).read_bytes()))
    networks, grids = _read(paths, costs)
    scenarios = {}
    for name in sorted(grids):
        try:
            scenarios[name] = dict(network=networks[name], **_scenario(grids[name]))
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return {
        "cost_model": temp.COST,
        "compute_costs": costs,
        "bootstrap": {"unit": "question", "samples": temp.SAMPLES, "seed": temp.SEED},
        "scenarios": scenarios,
    }


GROUP_COLUMNS = (
    *METRICS,
    "rounds_per_128_tokens",
    "mean_output_tokens",
    "generated_tokens",
    "at_128",
    "correct",
    "accuracy",
    "little_accept_rate",
    "draft_accept_rate",
    "edge_cloud_data_bytes",
    "edge_end_data_bytes",
    "edge_end_bytes_per_token",
    "little_threshold_mean",
    "main_threshold_mean",
    "threshold_source",
    "effective_decisions_per_policy",
)


def write_csv(report, path, *, paired=False):
    """One row per scenario, temperature selection and group (or directed pair)."""
    columns = ["scenario", *NETWORK, "temperature", "questions", "rows_per_arm"]
    if paired:
        columns.extend(("candidate", "base", "exact_sequences"))
        for m in METRICS:
            columns.extend((f"{m}_change_pct", f"{m}_low95_pct", f"{m}_high95_pct"))
    else:
        columns.extend(("group", *GROUP_COLUMNS))
    with Path(path).open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for name, scenario in report["scenarios"].items():
            net = [scenario["network"][k] for k in NETWORK]
            sections = {**scenario["temperatures"], **scenario["pooled"]}
            for t, data in sections.items():
                keys = [name, *net, t, data["questions"], data["rows_per_arm"]]
                if not paired:
                    for group, g in data["groups"].items():
                        writer.writerow([*keys, group, *(g[k] for k in GROUP_COLUMNS)])
                    continue
                for p in data["paired"]:
                    row = [*keys, p["candidate"], p["base"], p["exact_sequences"]]
                    for m in METRICS:
                        row.append(p[m]["change_pct"])
                        row.extend(p[m]["question_bootstrap_95_pct"])
                    writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="JSONL files or run dirs")
    parser.add_argument("--out", type=Path, required=True, help="new JSON report")
    parser.add_argument("--csv", type=Path, help="new CSV of group metrics")
    parser.add_argument(
        "--paired-csv", type=Path, help="new CSV of changes and 95%% CIs"
    )
    args = parser.parse_args()
    result = make_report(args.inputs)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.csv:
        write_csv(result, args.csv)
    if args.paired_csv:
        write_csv(result, args.paired_csv, paired=True)
