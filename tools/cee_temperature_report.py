"""Pool CEE measurements by temperature; compare groups on paired questions."""

import argparse
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from tools.arp_gpu_report import load_rows
from tools.cee_credit import compute_costs

COST = "configs/compute_cost_model_qwen15_orin4090.json"
TRAIN = (0.0, 0.2, 0.5, 0.7, 1.0)
UNSEEN = (0.3, 0.6, 0.8)
POOLS = {"train": TRAIN, "unseen": UNSEEN, "all": sorted(TRAIN + UNSEEN)}
COUNTS = (
    "generated_tokens",
    "little_forward_times",
    "draft_forward_times",
    "target_forward_times",
    "little_generated_tokens",
    "little_accepted_tokens",
    "draft_generated_tokens",
    "draft_accepted_tokens",
)
BILL = (
    "time",
    "wall_time",
    "computation_time",
    "communication_time",
    "queuing_time",
    "edge_cloud_data_bytes",
    "edge_end_data_bytes",
)
TIMES = {
    "decode_tps": "time",
    "protocol_tps": "wall_time",
    "estimated_tps": "estimated_wall_time",
}
SAMPLES, SEED = 10_000, 1234


def nonnegative(x):
    return type(x) in (int, float) and 0 <= x < math.inf


def check_and_price(r, costs):
    if not isinstance(r, dict):
        raise ValueError("expected a row object")
    for k in ("arm", "verification", "split", "prompt_id"):
        if not isinstance(r[k], str) or not r[k].strip():
            raise ValueError(f"invalid {k}")
    if ":" in r["arm"] or ":" in r["verification"]:
        raise ValueError("ambiguous arm:verification")
    for k in ("index", "repeat", "seed", *COUNTS):
        if type(r[k]) is not int or r[k] < 0:
            raise ValueError(f"invalid {k}")
    for k in ("temp", *BILL):
        if not nonnegative(r[k]):
            raise ValueError(f"invalid {k}")
    if r["repeat"] == 0 or type(r["correct"]) is not bool:
        raise ValueError("invalid repeat or correct")
    if (
        not isinstance(r["gen_ids"], list)
        or len(r["gen_ids"]) != r["generated_tokens"]
        or any(type(i) is not int or i < 0 for i in r["gen_ids"])
    ):
        raise ValueError("invalid gen_ids or generated_tokens")
    rounds = r["target_forward_times"]
    extensions = r["draft_forward_times"] - rounds
    if extensions < 0 or not 0 < rounds <= r["generated_tokens"]:
        raise ValueError("invalid forward counts")
    for stage in ("little", "draft"):
        if r[f"{stage}_accepted_tokens"] > r[f"{stage}_generated_tokens"]:
            raise ValueError(f"invalid {stage} acceptance counts")
    network = r["communication_time"] + r["queuing_time"]
    if min(r["time"], r["wall_time"]) <= 0 or not math.isclose(
        r["wall_time"], r["computation_time"] + network, abs_tol=1e-6
    ):
        raise ValueError("inconsistent timing")
    # Draft verifies once per Target round; only the remaining calls extend.
    r["estimated_computation_time"] = (
        r["little_forward_times"] * costs["little"]
        + extensions * costs["draft"]
        + rounds * (costs["draft_verify"] + costs["target"])
    )
    r["estimated_wall_time"] = r["estimated_computation_time"] + network


def aggregate(rows):
    out = {k: sum(r[k] for r in rows) for k in (*COUNTS, *BILL)}
    details = {k for r in rows for k in r if k.endswith(("_time", "_data_bytes"))}
    for k in sorted(details - out.keys()):
        values = [r.get(k) for r in rows]
        if not all(map(nonnegative, values)):
            raise ValueError(f"missing or invalid {k}")
        out[k] = sum(values)
    out["rows"] = len(rows)
    out["correct"] = sum(r["correct"] for r in rows)
    out["accuracy"] = out["correct"] / len(rows)
    out["at_128"] = sum(r["generated_tokens"] == 128 for r in rows)
    tokens, rounds = out["generated_tokens"], out["target_forward_times"]
    out["tokens_per_round"] = tokens / rounds
    out["wan_bytes_per_token"] = out["edge_cloud_data_bytes"] / tokens
    out["rounds_per_128_tokens"] = 128 * rounds / tokens
    for stage in ("little", "draft"):
        n = out[f"{stage}_generated_tokens"]
        out[f"{stage}_accept_rate"] = out[f"{stage}_accepted_tokens"] / n if n else None
    for name, key in TIMES.items():
        out[name] = tokens / out[key]
    return out


def bootstrap(rows, repeats, idx):
    # Sorted rows keep all repeats of a question together before resampling.
    def sample(key):
        values = np.array([r[key] for r in rows]).reshape(-1, repeats).sum(axis=1)
        return values[idx].sum(axis=1)

    tokens = sample("generated_tokens")
    return {name: tokens / sample(key) for name, key in TIMES.items()}


def summarize(temp, runs):
    reference = next(iter(runs.values()))
    keys = sorted(reference)  # (split, index, prompt_id, repeat[, temperature])
    questions = {k[:3] for k in keys}
    n = len(questions)
    if len({q[:2] for q in questions}) != n or len({q[2] for q in questions}) != n:
        raise ValueError(f"T={temp}: ambiguous question or prompt_id")
    # Each question must cover every (temperature, repeat) slot exactly once.
    widths = defaultdict(int)
    for r in reference.values():
        widths[r["temp"]] = max(widths[r["temp"]], r["repeat"])
    repeats = sum(widths.values())
    if len(keys) != n * repeats:
        raise ValueError(f"T={temp}: incomplete question/repeat grid")
    groups, samples = {}, {}
    if len(runs) > 1:
        idx = np.random.default_rng(SEED).integers(n, size=(SAMPLES, n))
    for name, run in sorted(runs.items()):
        if run.keys() != reference.keys() or any(
            run[k]["seed"] != reference[k]["seed"] for k in keys
        ):
            raise ValueError(f"T={temp} {name}: unpaired questions, repeats or seeds")
        rows = [run[k] for k in keys]
        groups[name] = aggregate(rows)
        if len(runs) > 1:
            samples[name] = bootstrap(rows, repeats, idx)

    paired = []
    for a, b in combinations(groups, 2):
        pair = {"base": a, "candidate": b}
        pair["exact_sequences"] = sum(
            runs[a][k]["gen_ids"] == runs[b][k]["gen_ids"] for k in keys
        )
        for t in TIMES:
            delta = 100 * (samples[b][t] / samples[a][t] - 1)
            pair[t] = {
                "change_pct": 100 * (groups[b][t] / groups[a][t] - 1),
                "question_bootstrap_95_pct": np.percentile(delta, [2.5, 97.5]).tolist(),
            }
        paired.append(pair)
    return dict(questions=n, repeats=repeats, groups=groups, paired=paired)


def pooled_summary(name, temperatures, runs):
    """Keep temperature in the pairing key, but not in the question identity."""
    temps = list(temperatures)
    if not temps or not all(nonnegative(t) and t in runs for t in temps):
        raise ValueError(f"{name}: expected nonempty, measured temperatures")
    if len(set(temps)) != len(temps):
        raise ValueError(f"{name}: duplicate temperature")
    merged = {g: {} for g in runs[temps[0]]}
    for t in temps:
        if runs[t].keys() != merged.keys():
            raise ValueError(f"{name}: different groups at T={t}")
        for g, run in runs[t].items():
            merged[g].update({(*key, t): r for key, r in run.items()})
    return dict(temperatures=temps, **summarize(name, merged))


def make_report(directories, *, pooled=None):
    """Optionally pool named temperature sets; repeats counts rows per question."""
    costs = compute_costs(json.loads((ROOT / COST).read_text()))
    runs = defaultdict(lambda: defaultdict(dict))
    for directory in directories:
        path = Path(directory) / "rows.jsonl"
        rows = load_rows(path)
        if not rows:
            raise ValueError(f"{path}: no measurements")
        for i, r in enumerate(rows, 1):
            try:
                check_and_price(r, costs)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
            name = f"{r['arm']}:{r['verification']}"
            run = runs[float(r["temp"])][name]
            key = r["split"], r["index"], r["prompt_id"], r["repeat"]
            if key in run:
                raise ValueError(f"{path}:{i}: duplicate {name} {key}")
            run[key] = r
    result = {
        "cost_model": COST,
        "compute_costs": costs,
        "bootstrap": {"unit": "question", "samples": SAMPLES, "seed": SEED},
        "temperatures": {str(t): summarize(t, runs[t]) for t in sorted(runs)},
    }
    if pooled is not None:
        result["pooled"] = {
            name: pooled_summary(name, temps, runs) for name, temps in pooled.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--pool",
        action="store_true",
        help="also pool train, unseen and all temperatures",
    )
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    result = make_report(args.directories, pooled=POOLS if args.pool else None)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
