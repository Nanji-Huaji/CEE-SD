"""Fit greedy ARP predictors from a training-only CEE ARP_FIT_TRACE JSONL file."""

import argparse
import json
import math
import sys
from pathlib import Path

from sklearn.linear_model import LogisticRegression

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acc_head_registry import canonicalize_model_name
from src.arp_predictor import FORMAT

STAGES = ("little", "draft")


def _validate(row, i):
    if not isinstance(row, dict) or row.get("stage") not in STAGES:
        raise ValueError(f"row {i}: expected a little or draft stage")
    for key in ("prompt_id", "proposer", "verifier"):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"row {i}: missing or invalid {key}")
    if type(row.get("temperature")) not in (int, float) or row["temperature"] != 0:
        raise ValueError(f"row {i}: expected temperature 0")
    for key in ("margin", "entropy"):
        value = row.get(key)
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
            raise ValueError(f"row {i}: expected finite nonnegative {key}")
    label = row.get("accepted")
    if not isinstance(row.get("reached"), bool):
        raise ValueError(f"row {i}: reached must be boolean")
    if row["reached"]:
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"row {i}: expected accepted 0 or 1 for reached token")
    elif label is not None:
        raise ValueError(f"row {i}: unreached token cannot have an accepted label")


def fit(rows) -> dict:
    """Train independently by stage; support and prompt counts exclude censored rows."""
    pairs = {}
    features = {s: [] for s in STAGES}
    labels = {s: [] for s in STAGES}
    prompts = {s: set() for s in STAGES}
    for i, row in enumerate(rows, 1):
        _validate(row, i)
        stage = row["stage"]
        pair = tuple(canonicalize_model_name(row[k]) for k in ("proposer", "verifier"))
        if not all(pair) or pairs.setdefault(stage, pair) != pair:
            raise ValueError(f"row {i}: invalid or inconsistent {stage} model pair")
        if row["reached"]:
            features[stage].append([row["margin"], row["entropy"]])
            labels[stage].append(row["accepted"])
            prompts[stage].add(row["prompt_id"])

    if len(pairs) != 2:
        raise ValueError("Both little and draft stages are required")
    if pairs["little"][1] != pairs["draft"][0]:
        raise ValueError("little verifier must match draft proposer")

    stages = {}
    for stage in STAGES:
        x, y = features[stage], labels[stage]
        if len(set(y)) != 2:
            raise ValueError(f"{stage}: need both accepted and rejected reached tokens")
        if all(point == x[0] for point in x):
            raise ValueError(f"{stage}: constant features")
        model = LogisticRegression(C=1.0, max_iter=1000, tol=1e-8).fit(x, y)
        bias = float(model.intercept_[0])
        margin, entropy = model.coef_[0].tolist()
        if not all(math.isfinite(v) for v in (bias, margin, entropy)):
            raise ValueError(f"{stage}: non-finite fit")
        stages[stage] = {
            "proposer": pairs[stage][0],
            "verifier": pairs[stage][1],
            "bias": bias,
            "margin": margin,
            "entropy": entropy,
            "prompts": len(prompts[stage]),
            "support": len(y),
            "accepted": sum(y),
        }
    return {
        "format": FORMAT,
        "temperature": 0,
        "prompts": len(prompts["little"] | prompts["draft"]),
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, metavar="INPUT.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8") as stream:
            model = fit(json.loads(line) for line in stream)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(model, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
