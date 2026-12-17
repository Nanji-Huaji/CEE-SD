"""Check the paired Qwen1.5 experiment, without mixing traced and timed runs."""

import argparse
import hashlib
import json
from itertools import combinations, zip_longest
from pathlib import Path

import numpy as np


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def labels(root, splits, split):
    rows = load_rows(root / "collect" / f"{split}.jsonl")
    if {r["prompt_id"] for r in rows} != {p for s, _, p, _ in splits if s == split}:
        raise ValueError(f"{split}: missing or unexpected prompt IDs")
    for r in rows:
        if r["temperature"] != 0 or r["reached"] != (r["accepted"] is not None):
            raise ValueError(f"{split}: bad label or temperature")
    return rows


def scores(y, p):
    # The paired timing reports share this module but never score a classifier.
    from sklearn.metrics import log_loss, roc_auc_score

    return {
        "mean": float(p.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
    }


def calibration(root, config, splits):
    train = labels(root, splits, "train")
    valid = labels(root, splits, "valid")
    summary = {"train_rows": len(train), "valid_rows": len(valid)}
    for name in ("little", "draft"):
        spec = config["stages"][name]
        tr = [r for r in train if r["stage"] == name and r["reached"]]
        rows = [r for r in valid if r["stage"] == name and r["reached"]]
        if any(r[k] != spec[k] for r in tr + rows for k in ("proposer", "verifier")):
            raise ValueError(f"{name}: model pair changed")
        if (
            len(tr) != spec["support"]
            or sum(r["accepted"] for r in tr) != spec["accepted"]
        ):
            raise ValueError(f"{name}: config/trace counts differ")
        y = np.array([r["accepted"] for r in rows])
        old = np.array([r["arp"] for r in rows])
        logits = np.array(
            [
                spec["bias"]
                + spec["margin"] * r["margin"]
                + spec["entropy"] * r["entropy"]
                for r in rows
            ]
        )
        new = 1 / (1 + np.exp(-logits))
        summary[name] = {
            "train_n": len(tr),
            "valid_n": len(rows),
            "valid_rate": float(y.mean()),
            "constant": scores(y, np.full(len(y), spec["accepted"] / len(tr))),
            "head": scores(y, old),
            "fit": scores(y, new),
        }
    return summary


def totals(rows):
    keys = (
        "generated_tokens",
        "time",
        "wall_time",
        "computation_time",
        "communication_time",
        "queuing_time",
        "target_forward_times",
        "little_generated_tokens",
        "draft_generated_tokens",
        "little_accepted_tokens",
        "draft_accepted_tokens",
        "edge_cloud_data_bytes",
        "little_forward_times",
        "draft_forward_times",
    )
    out = {k: sum(r[k] for r in rows) for k in keys}
    out["correct"] = sum(r["correct"] for r in rows)
    out["decode_tps"] = out["generated_tokens"] / out["time"]
    out["protocol_tps"] = out["generated_tokens"] / out["wall_time"]
    return out


def compare(a, b):
    mismatch = {}
    for x, y in zip(a, b, strict=True):
        for i, (p, q) in enumerate(zip_longest(x["gen_ids"], y["gen_ids"])):
            if p != q:
                mismatch[x["index"]] = [i, p, q]
                break
    return {"identical": len(a) - len(mismatch), "first_diff": mismatch}


def paired(runs, size):
    # Resample questions, not tokens or timing repetitions. Average over both orders.
    rng = np.random.default_rng(1234)
    idx = rng.integers(size, size=(10000, size))
    result = {}
    for name, key in (
        ("decode_tps", "time"),
        ("protocol_tps", "wall_time"),
        ("tokens_per_round", "target_forward_times"),
    ):
        estimates = []
        for arm in ("head", "fit"):
            rows = [runs[arm + n] for n in ("1", "2")]
            num = np.array([[len(r["gen_ids"]) for r in rep] for rep in rows]).sum(0)
            den = np.array([[r[key] for r in rep] for rep in rows]).sum(0)
            estimates.append((num.sum() / den.sum(), num[idx].sum(1) / den[idx].sum(1)))
        (a, av), (b, bv) = estimates
        result[name] = {
            "head": float(a),
            "fit": float(b),
            "change_pct": 100 * (b / a - 1),
            "question_bootstrap_95_pct": np.percentile(
                100 * (bv / av - 1), [2.5, 97.5]
            ).tolist(),
        }
    return result


def shared_arguments(argv):
    # Only the data split, result path and stopping predictor are allowed to vary.
    args = argv.copy()

    def pop_value(flag):
        i = args.index(flag)
        _, value = args[i : i + 2]
        del args[i : i + 2]
        return value

    for flag in ("--exp_name", "--arp_predictor", "--eval_data_num", "--sample_seed"):
        pop_value(flag)
    # Older inputs.json records relied on linear defaults for both features.
    scaling = tuple(
        pop_value(flag) if flag in args else "linear"
        for flag in ("--state_bw_scaling", "--state_latency_scaling")
    )
    return args, scaling


def check_run(name, inputs, metrics, base, reference):
    arm = name.rstrip("12")
    mode = "target_only" if arm == "target" else "adaptive_tridecoding"
    if inputs["arm"] != arm or metrics["eval_mode"] != mode:
        raise ValueError(f"{name}: wrong experiment arm or decoding mode")
    for k in ("capacity", "gpu", "torch", "cuda"):
        if inputs[k] != base[k]:
            raise ValueError(f"{name}: {k} changed")
    if metrics["target_model"] != reference["target_model"]:
        raise ValueError(f"{name}: target model changed")
    if arm == "target":
        return
    settings, scaling = shared_arguments(inputs["argv"])
    base_settings, base_scaling = shared_arguments(base["argv"])
    if scaling != base_scaling:
        raise ValueError(
            f"{name}: state scaling {scaling} differs from collect {base_scaling}"
        )
    if settings != base_settings:
        raise ValueError(f"{name}: decoding settings changed")
    if "--disable_rl_update" not in inputs["argv"] or metrics["rl_arp_summary"]:
        raise ValueError(f"{name}: expected frozen RL without summary features")
    for k in ("rl_main", "rl_little", "acc_head_small_draft", "acc_head_draft_target"):
        saved = metrics["checkpoints"][k]
        if saved["source"] != "manifest" or saved != reference["checkpoints"][k]:
            raise ValueError(f"{name}: missing or different {k} weights")


def audit_verifier(root, runs, base, reference, digest):
    """Inspect untimed reruns only; require the exact same outputs as timed runs."""
    audited = {}
    result = {}
    for arm in ("head", "fit"):
        folder = root / ("audit-" + arm)
        inputs = json.loads((folder / "inputs.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        check_run(arm, inputs, metrics, base, reference)
        if not inputs.get("audit_target") or inputs["splits"] != base["splits"]:
            raise ValueError(f"{arm}: not a matching verifier audit")
        if arm == "fit" and metrics["checkpoints"]["arp_predictor"]["sha256"] != digest:
            raise ValueError("different predictor in verifier audit")
        rows = load_rows(folder / "rows.jsonl")
        mismatches = 0
        for r, original in zip(rows, runs[arm + "1"], strict=True):
            if any(r[k] != original[k] for k in ("index", "prompt_id", "gen_ids")):
                raise ValueError(f"{arm}: audit did not reproduce timed outputs")
            winners = r["verifier"]["argmax"]
            mismatches += sum(
                a != b for a, b in zip(r["gen_ids"], winners, strict=True)
            )
        audited[arm] = rows
        result[arm] = {
            "tokens": sum(len(r["gen_ids"]) for r in rows),
            "verifier_argmax_mismatches": mismatches,
        }
    differences = compare(audited["head"], audited["fit"])["first_diff"]
    gaps = {}
    for a, b in zip(audited["head"], audited["fit"], strict=True):
        if a["index"] not in differences:
            continue
        i, x, y = differences[a["index"]]
        if x is None or y is None:
            continue
        left, right = a["verifier"], b["verifier"]
        gaps[a["index"]] = {
            "position": i,
            "head_gap": left["gap"][i],
            "fit_gap": right["gap"][i],
            "same_top_two": left["other"][i] == y and right["other"][i] == x,
        }
    result["first_differences"] = gaps
    return result


def make_report(root, predictor, only_calibration):
    config = json.loads(predictor.read_text())
    base = json.loads((root / "collect" / "inputs.json").read_text())
    reference = json.loads((root / "collect" / "metrics.json").read_text())
    check_run("collect", base, reference, base, reference)
    splits = base["splits"]
    if len({p for _, _, p, _ in splits}) != len(splits):
        raise ValueError("Overlapping prompt IDs")
    expected = [(i, p) for s, i, p, _ in splits if s == "test"]
    report = {"calibration": calibration(root, config, splits)}
    if only_calibration:
        return report
    digest = hashlib.sha256(predictor.read_bytes()).hexdigest()
    runs = {}
    for name in ("head1", "fit1", "fit2", "head2", "target"):
        folder = root / name
        inputs = json.loads((folder / "inputs.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        rows = load_rows(folder / "rows.jsonl")
        if inputs.get("audit_target") or any("verifier" in r for r in rows):
            raise ValueError(f"{name}: do not use audit runs for timing")
        if (
            inputs["splits"] != splits
            or [(r["index"], r["prompt_id"]) for r in rows] != expected
        ):
            raise ValueError(f"{name}: different prompts or order")
        if any(len(r["gen_ids"]) != r["generated_tokens"] for r in rows):
            raise ValueError(f"{name}: token count mismatch")
        if (
            metrics["rows"] != len(rows)
            or metrics["generated_tokens"] != totals(rows)["generated_tokens"]
        ):
            raise ValueError(f"{name}: incomplete metrics")
        if name.startswith("fit"):
            if metrics["checkpoints"]["arp_predictor"]["sha256"] != digest:
                raise ValueError(f"{name}: different predictor")
        elif name.startswith("head") and metrics["arp_predictor"] != "head":
            raise ValueError(f"{name}: missing head")
        check_run(name, inputs, metrics, base, reference)
        if name != "target":
            if any(
                abs(
                    r["wall_time"]
                    - r["computation_time"]
                    - r["communication_time"]
                    - r["queuing_time"]
                )
                > 1e-6
                for r in rows
            ):
                raise ValueError(f"{name}: inconsistent timing")
        runs[name] = rows
    report["predictor_sha256"] = digest
    # Eager target_only trims EOS *after* decoding the full budget. It is a
    # reference for IDs only, not a latency or forward-count comparison.
    report["runs"] = {k: totals(rows) for k, rows in runs.items() if k != "target"}
    report["target_correct"] = sum(r["correct"] for r in runs["target"])
    report["paired"] = paired(runs, len(expected))
    report["output"] = {
        f"{a}:{b}": compare(runs[a], runs[b]) for a, b in combinations(runs, 2)
    }
    # Conditioning on the observed output is a sensitivity check, not a new test set.
    equal = [
        j
        for j in range(len(expected))
        if len({tuple(rows[j]["gen_ids"]) for k, rows in runs.items() if k != "target"})
        == 1
    ]
    if equal:
        subset = {n: [rows[j] for j in equal] for n, rows in runs.items()}
        report["same_output_subset"] = {
            "questions": len(equal),
            **paired(subset, len(equal)),
        }
    if any((root / ("audit-" + arm)).exists() for arm in ("head", "fit")):
        report["audit"] = audit_verifier(root, runs, base, reference, digest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("predictor", type=Path)
    parser.add_argument("--only-calibration", action="store_true")
    args = parser.parse_args()
    report = make_report(args.root, args.predictor, args.only_calibration)
    print(json.dumps(report, indent=2, allow_nan=False))
