"""Fit two mixed-temperature CEE predictors and score held-out prompts vs. ARP."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acc_head_registry import canonicalize_model_name
from src.sampling_arp import (
    FEATURES,
    FORMAT,
    INPUTS,
    STAGES,
    SamplingPredictor,
    feature_vector,
    sampling_protocol,
)

NLL_FLOOR = 1e-15


def _validate(row):
    if not isinstance(row, dict) or row.get("stage") not in STAGES:
        raise ValueError("Expected little or draft stage")
    if row.get("split") not in ("fit", "valid"):
        raise ValueError("Expected fit or valid split")
    for key in ("prompt_id", "proposer", "verifier"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Invalid {key}")
    for key in INPUTS:
        v = row.get(key)
        if type(v) not in (int, float) or not 0 <= v <= sys.float_info.max:
            raise ValueError(f"Invalid {key}")
    if row["selected_q"] > 1:
        raise ValueError("Invalid selected_q")
    positions = ("position", "candidate_offset", "candidate_position")
    if any(k in row for k in positions):
        if any(type(row.get(k)) is not int or row[k] < 0 for k in positions):
            raise ValueError("Invalid candidate positions")
        if row["position"] + row["candidate_offset"] != row["candidate_position"]:
            raise ValueError("Inconsistent candidate_position")
    if type(row.get("reached")) is not bool:
        raise ValueError("Expected boolean reached")
    label = row["accepted"]
    if row["reached"]:
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Expected accepted 0 or 1 for reached token")
    elif label is not None:
        raise ValueError("Unreached token must have null accepted")
    arp = row.get("arp")
    if arp is not None or (row["reached"] and row["split"] == "valid"):
        if type(arp) not in (int, float) or not 0 <= arp <= 1:
            raise ValueError("Invalid original arp probability")


def _partition(rows):
    train = {stage: [] for stage in STAGES}
    valid = {stage: [] for stage in STAGES}
    pairs, splits, protocol = {}, {}, None
    for i, row in enumerate(rows, 1):
        try:
            _validate(row)
            stage, split, prompt = row["stage"], row["split"], row["prompt_id"].strip()
            # Check even censored proposals, across both stages and all temperatures.
            if splits.setdefault(prompt, split) != split:
                raise ValueError(f"prompt_id {prompt} overlaps fit and valid")
            current = sampling_protocol(row["verification"], row["top_k"], row["top_p"])
            if protocol is not None and current != protocol:
                raise ValueError("Mixed verification/top_k/top_p protocols")
            protocol = current
            pair = tuple(
                canonicalize_model_name(row[k]) for k in ("proposer", "verifier")
            )
            if not all(pair) or pairs.setdefault(stage, pair) != pair:
                raise ValueError(f"Inconsistent {stage} model pair")
            if row["reached"]:
                inputs = tuple(float(row[k]) for k in INPUTS)
                if split == "fit":
                    train[stage].append((inputs, row["accepted"]))
                else:
                    valid[stage].append((inputs, row["accepted"], row["arp"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"row {i}: {exc}") from exc
    if len(pairs) != 2:
        raise ValueError("Both little and draft stages are required")
    if pairs["little"][1] != pairs["draft"][0]:
        raise ValueError("little verifier must match draft proposer")
    return train, valid, pairs, protocol


def _logistic(x, y):
    """Damped Newton on summed binary NLL + 1/2 ||w||² (excluding bias)."""
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.0  # constant columns, e.g. for greedy-only traces
    x = np.column_stack((np.ones(len(y)), (x - center) / scale))
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    w = np.zeros(x.shape[1])
    sign = 1 - 2 * y

    def loss(v):
        return np.logaddexp(0, sign * (x @ v)).sum() + 0.5 * (v[1:] @ v[1:])

    for _ in range(50):
        p = np.exp(-np.logaddexp(0, -(x @ w)))
        gradient = x.T @ (p - y) + penalty @ w
        hessian = x.T @ ((p * (1 - p))[:, None] * x) + penalty
        step = np.linalg.solve(hessian, gradient)
        if gradient @ step < max(1e-10, 1e-13 * len(y)):
            # Fold the fit-only standardization into raw-feature coefficients.
            weights = w[1:] / scale
            bias = float(w[0] - center @ weights)
            return SamplingPredictor(bias, tuple(weights.tolist()))
        previous = loss(w)
        for _ in range(30):
            if loss(w - step) <= previous:
                w -= step
                break
            step *= 0.5
        else:
            raise ValueError("Sampling ARP line search failed")
    raise ValueError("Sampling ARP fit did not converge")


def _metrics(samples):
    _, y, head, fitted = samples.T

    def score(p):
        observed = np.where(y == 1, p, 1 - p)
        return {
            "mean": float(p.mean()),
            "brier": float(np.mean((p - y) ** 2)),
            "nll": float(-np.log(np.maximum(observed, NLL_FLOOR)).mean()),
        }

    return {
        "count": len(y),
        "accepted": int(y.sum()),
        "accept_rate": float(y.mean()),
        "head": score(head),
        "fit": score(fitted),
    }


def _summary(samples):
    temperatures = samples[:, 0]
    return {
        "overall": _metrics(samples),
        "by_temperature": {
            str(float(t)): _metrics(samples[temperatures == t])
            for t in np.unique(temperatures)
        },
    }


def fit(rows) -> tuple[dict, dict]:
    """One fit per stage, then paired token-level metrics on reached valid rows."""
    train, valid, pairs, (verification, top_k, top_p) = _partition(rows)
    metadata = dict(format=FORMAT, verification=verification, top_k=top_k, top_p=top_p)
    stages, samples = {}, {}
    for stage in STAGES:
        y = np.array([label for _, label in train[stage]], dtype=float)
        if np.unique(y).size != 2:
            raise ValueError(f"{stage}: need both classes among reached fit tokens")
        if not valid[stage]:
            raise ValueError(f"{stage}: no reached valid tokens")
        x = np.array([feature_vector(*inputs) for inputs, _ in train[stage]])
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                predictor = _logistic(x, y)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"{stage}: invalid numerical fit: {exc}") from exc
        stages[stage] = {
            "proposer": pairs[stage][0],
            "verifier": pairs[stage][1],
            "bias": predictor.bias,
            "weights": dict(zip(FEATURES, predictor.weights, strict=True)),
            "support": len(y),
            "accepted": int(y.sum()),
            "temperatures": np.unique(x[:, INPUTS.index("temperature")]).tolist(),
        }
        samples[stage] = np.array(
            [
                (inputs[-1], label, arp, predictor.probability(*inputs))
                for inputs, label, arp in valid[stage]
            ]
        )
    report = {
        **metadata,
        "split": "valid",
        "nll_probability_floor": NLL_FLOOR,
        **_summary(np.concatenate(list(samples.values()))),
        "stages": {s: _summary(samples[s]) for s in STAGES},
    }
    return {**metadata, "stages": stages}, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.resolve() == args.report.resolve():
            raise ValueError("--out and --report must be distinct")
        for path in (args.out, args.report):
            if path.exists():
                raise ValueError(f"Refusing to overwrite {path}")
        with args.trace.open(encoding="utf-8") as stream:
            config, report = fit(json.loads(line) for line in stream)
        for path, result in ((args.out, config), (args.report, report)):
            with path.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
