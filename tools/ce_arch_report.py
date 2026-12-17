"""Report paired architecture measurements from a pre-priced test JSONL.

One chosen window per scenario, arm and temperature; no selection or re-pricing.
Rates are ratios of totals. P95 is over request means (estimated ms/token), not
inter-token gaps. Changes are candidate/base - 1 in percent; deltas subtract
base from candidate. Exact-output subsets are descriptive, not independent tests.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

CAP, SAMPLES, SEED = 128, 10_000, 1234
ARMS = tuple("ABCDEF")
# Candidate first; E vs C is the primary comparison.
PAIRS = ("EC", "FC", "EF", "CB", "ED", "CA", "EA")
TIMES = {
    "estimated_tps": "estimate_s",
    "protocol_tps": "protocol_s",
    "decode_tps": "time",
}


def _check(row):
    if not isinstance(row, dict) or row.get("split", "test") != "test":
        raise ValueError("expected a test row object")
    if row["arm"] not in ARMS:
        raise ValueError("unknown arm")
    for key in ("scenario", "window", "prompt_id"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError(f"invalid {key}")
    for key in ("index", "seed", "wan_bytes", "rounds"):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f"invalid {key}")
    ids = row["gen_ids"]
    if (
        not isinstance(ids, list)
        or not 0 < len(ids) <= CAP
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("invalid gen_ids")
    if not 0 < row["rounds"] <= len(ids) or type(row["correct"]) is not bool:
        raise ValueError("invalid rounds or correct")
    for key in ("temp", "time", "estimate_s", "network_s", "compute_s"):
        if type(row[key]) not in (int, float) or not 0 <= row[key] < math.inf:
            raise ValueError(f"invalid {key}")
    total = row["compute_s"] + row["network_s"]
    if not row["time"] or not row["estimate_s"]:
        raise ValueError("time and estimate_s must be positive")
    if not math.isclose(row["estimate_s"], total, abs_tol=1e-9):
        raise ValueError("inconsistent estimate_s")


def _read(path):
    grids = defaultdict(dict)
    with Path(path).open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw)
                _check(row)
                grid = grids[row["scenario"]]
                key = row["index"], float(row["temp"]), row["arm"]
                if key in grid:
                    raise ValueError(f"duplicate {row['scenario']} {key}")
                grid[key] = row
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    if not grids:
        raise ValueError(f"{path}: no measurements")
    return grids


def aggregate(rows):
    """Compute point estimates from requests, never averaging their rates."""
    tokens = sum(len(r["gen_ids"]) for r in rows)
    windows = {r["window"] for r in rows}
    g = dict(
        window=windows.pop() if len(windows) == 1 else None,
        generated_tokens=tokens,
        rounds=sum(r["rounds"] for r in rows),
        wan_bytes=sum(r["wan_bytes"] for r in rows),
        correct=sum(r["correct"] for r in rows),
        at_128=sum(len(r["gen_ids"]) == CAP for r in rows),
    )
    for key in ("estimate_s", "time", "network_s", "compute_s"):
        g[key] = math.fsum(r[key] for r in rows)
    g["protocol_s"] = g["time"] + g["network_s"]
    for metric, key in TIMES.items():
        g[metric] = tokens / g[key]
    g["rounds_per_128_tokens"] = CAP * g["rounds"] / tokens
    g["wan_bytes_per_token"] = g["wan_bytes"] / tokens
    latencies = [1000 * r["estimate_s"] / len(r["gen_ids"]) for r in rows]
    g["p95_ms_per_token"] = float(np.percentile(latencies, 95))
    return g


def _bootstrap(rows, width, draws):
    # Consecutive temperatures of one question must stay together in every draw.
    values = np.array([(len(r["gen_ids"]), r["estimate_s"], r["rounds"]) for r in rows])
    by_question = values.reshape(-1, width, 3).sum(axis=1)
    tokens, seconds, rounds = (v[draws].sum(axis=1) for v in by_question.T)
    return tokens / seconds, CAP * rounds / tokens


def _changes(candidate, base):
    out = {f"{m}_change_pct": 100 * (candidate[m] / base[m] - 1) for m in TIMES}
    for m in ("rounds_per_128_tokens", "wan_bytes_per_token", "p95_ms_per_token"):
        out[f"{m}_delta"] = candidate[m] - base[m]
    return out


def _compare(a, b, rows, groups, samples):
    same = [
        i for i, r in enumerate(rows[a]) if r["gen_ids"] == rows[b][i]["gen_ids"]
    ]
    changes = _changes(groups[a], groups[b])
    pair = dict(candidate=a, base=b, exact_sequences=len(same), **changes)
    tps_a, rounds_a = samples[a]
    tps_b, rounds_b = samples[b]
    pair["estimated_tps_low95_pct"], pair["estimated_tps_high95_pct"] = np.percentile(
        100 * (tps_a / tps_b - 1), [2.5, 97.5]
    ).tolist()
    lo, hi = np.percentile(rounds_a - rounds_b, [2.5, 97.5]).tolist()
    pair["rounds_per_128_tokens_delta_low95"] = lo
    pair["rounds_per_128_tokens_delta_high95"] = hi
    exact = {}
    if same:
        exact = _changes(
            aggregate([rows[a][i] for i in same]), aggregate([rows[b][i] for i in same])
        )
    pair.update({f"exact_{key}": exact.get(key) for key in changes})
    return pair


def _scenario(grid):
    questions = sorted({i for i, _, _ in grid})
    temps = sorted({t for _, t, _ in grid})
    arms = sorted({a for _, _, a in grid})
    if not {"C", "E"}.issubset(arms):
        raise ValueError("both C and E are required")
    prompts, seeds, windows = {}, {}, {}
    for i, t, a in product(questions, temps, arms):
        row = grid.get((i, t, a))
        if row is None:
            raise ValueError(f"missing index={i} T={t} arm={a}")
        if prompts.setdefault(i, row["prompt_id"]) != row["prompt_id"]:
            raise ValueError(f"index={i}: unpaired prompt_id")
        if seeds.setdefault((i, t), row["seed"]) != row["seed"]:
            raise ValueError(f"index={i} T={t}: unpaired seed")
        if windows.setdefault((a, t), row["window"]) != row["window"]:
            raise ValueError(f"arm={a} T={t}: inconsistent window")
    if len(set(prompts.values())) != len(questions):
        raise ValueError("ambiguous prompt_id")

    n = len(questions)
    draws = np.random.default_rng(SEED).integers(n, size=(SAMPLES, n))

    def summary(selected):
        rows = {a: [grid[i, t, a] for i in questions for t in selected] for a in arms}
        groups = {a: aggregate(rows[a]) for a in arms}
        samples = {a: _bootstrap(rows[a], len(selected), draws) for a in arms}
        pairs = [
            _compare(a, b, rows, groups, samples)
            for a, b in PAIRS
            if a in groups and b in groups
        ]
        return dict(
            temperatures=selected,
            questions=n,
            rows_per_arm=n * len(selected),
            groups=groups,
            paired=pairs,
        )

    pooled = {"all": summary(temps)}
    positive = [t for t in temps if t > 0]
    if positive:
        pooled["positive"] = summary(positive)
    return dict(pooled=pooled, temperatures={str(t): summary([t]) for t in temps})


def make_report(path):
    """Require a complete question × temperature × observed-arm grid per scenario."""
    scenarios = {}
    for name, grid in sorted(_read(path).items()):
        try:
            scenarios[name] = _scenario(grid)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return dict(
        cap=CAP,
        bootstrap=dict(unit="question", samples=SAMPLES, seed=SEED),
        rounds_note="A counts cloud forward passes, not network round trips.",
        p95_note="P95 across requests of 1000 * estimate_s / generated_tokens.",
        window_note="Null in a pool means selected windows vary by temperature.",
        scenarios=scenarios,
    )


def _csv_rows(report, table):
    for name, scenario in report["scenarios"].items():
        sections = {**scenario["pooled"], **scenario["temperatures"]}
        for t, section in sections.items():
            keys = dict(
                scenario=name,
                temperature=t,
                questions=section["questions"],
                rows_per_arm=section["rows_per_arm"],
            )
            if table == "groups":
                for arm, group in section["groups"].items():
                    yield dict(**keys, arm=arm, **group)
            else:
                for pair in section["paired"]:
                    yield {**keys, **pair}


def write_report(report, out):
    """Refuse even an empty existing output directory."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for table in ("groups", "paired"):
        with (out / f"{table}.csv").open("x", newline="", encoding="utf-8") as stream:
            rows = list(_csv_rows(report, table))
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("priced", type=Path, help="test requests in JSONL format")
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    args = parser.parse_args()
    try:
        write_report(make_report(args.priced), args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
