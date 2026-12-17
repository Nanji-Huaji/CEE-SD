"""Validate the Qwen1.5 WAN20 retraining experiment and report paired frozen runs."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.arp_gpu_report import compare, load_rows, paired, totals
from tools.cee_credit import COMMITTED, FULL_MIXED, compute_costs

TIMED = ("v31", "new1", "new2", "v32")
ROLES = ("main", "little")
LEGACY_TOPK = [2**i for i in range(11)]
PREDICTOR = "configs/arp/qwen15-greedy-v2.json"
TRACE = "data/sigcomm-5gmemu-5g-mmWave-uplink-data/throughput/static/5g/away_p1.list"


def settings(name, inputs, metrics):
    """Check the protocol and remove only allowed differences between frozen arms."""
    args = inputs["argv"].copy()
    training = name == "train"
    summary = inputs["arm"] != "v3"
    if "training_credit" in inputs or "training_credit" in metrics:
        mode = inputs.get("training_credit")
        if (
            not training
            or mode not in (FULL_MIXED, COMMITTED)
            or metrics.get("training_credit") != mode
        ):
            raise ValueError(f"{name}: inconsistent training credit mode")
    if (
        metrics["eval_mode"] != "adaptive_tridecoding"
        or metrics["rl_arp_summary"] != summary
    ):
        raise ValueError(f"{name}: unexpected decoding mode or RL features")
    for flag, expected in (
        ("--use_cuda_graph", True),
        ("--use_rl_adapter", True),
        ("--use_stochastic_comm", True),
        ("--disable_rl_update", not training),
        ("--rl_arp_summary", summary),
    ):
        if args.count(flag) != int(expected):
            raise ValueError(f"{name}: unexpected {flag}")
    for flag, value in (
        ("--arp_predictor", PREDICTOR),
        ("--arp_stop_mode", "cumulative"),
        ("--comm_trace_mode", "static"),
        ("--edge_cloud_bandwidth", "20"),
        ("--state_bw_scaling", "log"),
        ("--state_latency_scaling", "centi"),
        ("--max_tokens", "128"),
        ("--temp", "0"),
    ):
        if args.count(flag) != 1 or args[args.index(flag) + 1] != value:
            raise ValueError(f"{name}: expected {flag} {value}")
    policies = metrics["policies"]
    threshold_only = policies["main"].get("topk_candidates") == [1]
    expected_grid = [1] if threshold_only else LEGACY_TOPK
    for role in ROLES:
        grid = policies[role].get("topk_candidates", LEGACY_TOPK)
        if grid != expected_grid or any(type(k) is not int for k in grid):
            raise ValueError(f"{name}: invalid {role} topk_candidates")
    if threshold_only and not summary:
        raise ValueError(f"{name}: v3 requires legacy topk_candidates")
    if threshold_only and training and metrics.get("training_credit") != COMMITTED:
        raise ValueError(f"{name}: threshold-only training requires committed credit")
    fixed_k = inputs.get("fixed_k")
    if "fixed_k" in inputs or "fixed_k" in metrics:
        if (
            training
            or type(fixed_k) is not int
            or fixed_k not in (1, 32, 128)
            or type(metrics.get("fixed_k")) is not int
            or metrics["fixed_k"] != fixed_k
        ):
            raise ValueError(f"{name}: invalid or inconsistent fixed_k")
    flag = "--transfer_top_k"
    positions = [i for i, arg in enumerate(args) if str(arg).partition("=")[0] == flag]
    if fixed_k or positions or any("topk_candidates" in policies[r] for r in ROLES):
        value = str(fixed_k or (1 if threshold_only else 300))
        if len(positions) != 1:
            raise ValueError(f"{name}: expected one {flag}")
        i = positions[0]
        if args[i : i + 2] != [flag, value]:
            raise ValueError(f"{name}: expected {flag} {value}")
        # Historical fixtures omit this pair. Compare all other frozen argv verbatim.
        del args[i : i + 2]
    if training:
        return
    if summary:
        args.remove("--rl_arp_summary")
    paths = [
        f"--{role}_rl_{suffix}" for role in ROLES for suffix in ("path", "best_path")
    ]
    for flag in ["--exp_name", *paths]:
        i = args.index(flag)
        del args[i : i + 2]
    return args


def check_credit(credit, bill, costs=None):
    """Main includes both links. The reply priced to k is a subset of WAN TX."""
    fields = {
        "main_bytes",
        "main_comm_s",
        "little_bytes",
        "little_comm_s",
        "reply_k_bytes",
        "reply_k_tx_s",
    }
    if costs is not None:
        fields.update(
            (
                "committed_tokens",
                "little_committed_tokens",
                "main_compute_s",
                "little_compute_s",
            )
        )
    if (
        not isinstance(credit, dict)
        or credit.keys() != fields
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in credit.values()
        )
    ):
        raise ValueError("train: invalid credit fields")
    wan = bill["edge_cloud_data_bytes"]
    local = bill["edge_end_data_bytes"]
    # Fixed WAN20 NTT is checked in make_report; it is not reply transmission.
    wan_s = bill["communication_time"] - bill["edge_end_comm_time"]
    if (
        credit["main_bytes"] != wan + local
        or credit["little_bytes"] != local
        or not math.isclose(credit["main_comm_s"], bill["communication_time"])
        or not math.isclose(credit["little_comm_s"], bill["edge_end_comm_time"])
        or credit["reply_k_bytes"] > wan
        or credit["reply_k_tx_s"] > wan_s - 0.05 * bill["target_forward_times"] + 1e-9
        or bool(credit["reply_k_bytes"]) != bool(credit["reply_k_tx_s"])
    ):
        raise ValueError("train: credit inconsistent with communication bill")
    if costs is None:
        return
    committed = credit["committed_tokens"]
    little = credit["little_committed_tokens"]
    if (
        type(committed) is not int
        or type(little) is not int
        or committed != bill["generated_tokens"]
        or little
        > min(committed, bill["little_accepted_tokens"], bill["draft_accepted_tokens"])
    ):
        raise ValueError("train: credit inconsistent with committed tokens")
    # Each Target round accounts for one Draft verify, not a generation step.
    rounds = bill["target_forward_times"]
    draft_steps = bill["draft_forward_times"] - rounds
    local_s = (
        bill["little_forward_times"] * costs["little"] + rounds * costs["draft_verify"]
    )
    total_s = local_s + draft_steps * costs["draft"] + rounds * costs["target"]
    if not math.isclose(credit["little_compute_s"], local_s) or not math.isclose(
        credit["main_compute_s"], total_s
    ):
        raise ValueError("train: credit inconsistent with compute bill")


def check_rows(name, rows, splits, metrics, audit, *, costs=None):
    training = name == "train"
    split = "train" if training else "test"
    expected = [(s, i, p) for s, i, p, _ in splits if s == split]
    if [(r["split"], r["index"], r["prompt_id"]) for r in rows] != expected:
        raise ValueError(f"{name}: different prompts or order")
    mode = metrics.get("training_credit")
    if (mode == COMMITTED) != (costs is not None):
        raise ValueError(f"{name}: compute costs required only for committed credit")
    full = mode in (FULL_MIXED, COMMITTED)
    credit = Counter()
    transitions = dict.fromkeys(ROLES, 0)
    policies = metrics["policies"]
    # Only the joint policy can affect the terminal reply; both thresholds lag.
    immediate_k = full and policies["main"].get("topk_candidates") != [1]
    for r in rows:
        for field in ("verifier", "actions"):
            if (field in r) != audit:
                raise ValueError(f"{name}: missing or misplaced {field} data")
        if not 0 < len(r["gen_ids"]) == r["generated_tokens"] <= 128:
            raise ValueError(f"{name}: invalid token count")
        wall = r["computation_time"] + r["communication_time"] + r["queuing_time"]
        if (
            not math.isclose(wall, r["wall_time"], abs_tol=1e-6)
            or min(wall, r["time"]) <= 0
        ):
            raise ValueError(f"{name}: inconsistent timing")
        rounds = r["target_forward_times"]
        if full:
            if type(rounds) is not int or rounds <= 0:
                raise ValueError(f"{name}: invalid credit round count")
            check_credit(r.get("credit"), r, costs)
            credit.update(r["credit"])
        elif "credit" in r:
            raise ValueError(f"{name}: misplaced credit")
        transitions["main"] += rounds if immediate_k else rounds - 1
        transitions["little"] += rounds - 1
        expected_updates = {
            role: max(0, count - 31) if training else policies[role]["before"]
            for role, count in transitions.items()
        }
        if r.get("updates") != expected_updates:
            raise ValueError(f"{name}: unexpected policy updates at {r['index']}")
    if metrics["rows"] != len(rows) or metrics["generated_tokens"] != sum(
        len(r["gen_ids"]) for r in rows
    ):
        raise ValueError(f"{name}: incomplete metrics")
    for role in ROLES:
        p = policies[role]
        steps = transitions[role] - 31 if training else p["before"]
        if steps <= 0 or p["after"] != steps or (training and p["before"] != 0):
            raise ValueError(f"{name}: unexpected {role} update count")
        if not p["sha256"] or p["feature_dim"] != (
            14 if metrics["rl_arp_summary"] else 10
        ):
            raise ValueError(f"{name}: invalid {role} policy")
    if full:
        if metrics.get("target_forward_times") != sum(
            r["target_forward_times"] for r in rows
        ):
            raise ValueError(f"{name}: inconsistent credit round count")
        if costs is not None:
            for field in (
                "little_accepted_tokens",
                "draft_accepted_tokens",
                "little_forward_times",
                "draft_forward_times",
            ):
                if metrics.get(field) != sum(r[field] for r in rows):
                    raise ValueError(f"{name}: inconsistent credit total for {field}")
        check_credit(credit, metrics, costs)
    return dict(credit)


def action_histograms(name, rows, *, candidates=LEGACY_TOPK, fixed_k=None):
    hist = {k: Counter() for k in ("main_topk", "main_threshold", "little_threshold")}
    if fixed_k is not None:
        hist["main_policy_topk"] = Counter()
    for row in rows:
        actions = row["actions"]
        rounds = row["target_forward_times"]
        if fixed_k is None and "policy_topk" in actions["main"]:
            raise ValueError(f"{name}: unexpected policy_topk at {row['index']}")
        for key, counts in hist.items():
            role, field = key.split("_", 1)
            values = actions[role].get(field)
            if not isinstance(values, list) or len(values) != rounds:
                raise ValueError(f"{name}: wrong {key} length at {row['index']}")
            # Top-k applies immediately; a threshold only affects the next round.
            if field == "threshold":
                counts.update(values[:-1])
            else:
                allowed = [fixed_k] if fixed_k and field == "topk" else candidates
                if any(type(k) is not int or k not in allowed for k in values):
                    raise ValueError(f"{name}: invalid {key} at {row['index']}")
                counts.update(values)
    return hist


def aggregate(rows):
    return dict(
        totals(rows), rows=len(rows), at_128=sum(len(r["gen_ids"]) == 128 for r in rows)
    )


def _cost_and_shared_hashes(name, inputs):
    """Separate the compute profile named in argv from shared input files."""
    argv = inputs["argv"]
    flag = "--rl_compute_cost_json"
    if argv.count(flag) != 1 or argv[-1] == flag:
        raise ValueError(f"{name}: expected one {flag} path")
    path = argv[argv.index(flag) + 1]
    hashes = inputs["inputs_sha256"].copy()
    if path in (PREDICTOR, TRACE) or not hashes.get(path):
        raise ValueError(f"{name}: missing compute cost digest")
    return hashes.pop(path), hashes


def make_report(root):
    base = json.loads((root / "train" / "inputs.json").read_text())
    splits = base["splits"]
    if Counter(s for s, *_ in splits) != {"warmup": 1, "train": 400, "test": 32}:
        raise ValueError("Expected 1 warmup, 400 train and 32 test prompts")
    if len({p for _, _, p, _ in splits}) != len(splits) or len(
        {(s, i) for s, i, _, _ in splits}
    ) != len(splits):
        raise ValueError("Overlapping prompts or duplicate indices")
    hashes = base["inputs_sha256"]
    if not hashes[PREDICTOR] or not hashes[TRACE]:
        raise ValueError("Missing ARP v2 or WAN20 digest")
    runs, policies, audit, links = {}, {}, {}, {}
    overrides = {}
    frozen_settings = assets = shared_hashes = None
    frozen_hashes = hashes
    for name in ("train", *TIMED, "audit-v3", "audit-new"):
        folder = root / name
        inputs = json.loads((folder / "inputs.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        rows = load_rows(folder / "rows.jsonl")
        arm = name.removeprefix("audit-").rstrip("12")
        auditing = name.startswith("audit-")
        if inputs["arm"] != arm or inputs["audit_target"] is not auditing:
            raise ValueError(f"{name}: wrong arm or audit flag")
        for key in ("splits", "capacity", "gpu", "torch", "cuda"):
            if inputs[key] != base[key]:
                raise ValueError(f"{name}: {key} changed")
        if name == "v31" and shared_hashes is not None:
            if _cost_and_shared_hashes(name, inputs)[1] != shared_hashes:
                raise ValueError(f"{name}: inputs_sha256 changed")
            frozen_hashes = inputs["inputs_sha256"]
        if inputs["inputs_sha256"] != frozen_hashes:
            raise ValueError(f"{name}: inputs_sha256 changed")
        checkpoints = metrics["checkpoints"]
        if checkpoints["arp_predictor"]["sha256"] != hashes[PREDICTOR]:
            raise ValueError(f"{name}: different ARP predictor")
        current_assets = (
            metrics["models"],
            checkpoints["acc_head_small_draft"],
            checkpoints["acc_head_draft_target"],
        )
        if assets is None:
            assets = current_assets
        elif current_assets != assets:
            raise ValueError(f"{name}: model or acceptance head metadata changed")
        # The full trace mean is not the mean effective bandwidth of short requests.
        links[name] = {
            key: metrics[key]
            for key in (
                "edge_cloud_bandwidth_mbps_stats",
                "edge_cloud_ntt_ms_stats",
                "edge_end_data_bytes",
            )
        }
        if not links[name]["edge_cloud_bandwidth_mbps_stats"] or links[name][
            "edge_cloud_ntt_ms_stats"
        ] != {"min": 50, "mean": 50, "max": 50}:
            raise ValueError(f"{name}: missing bandwidth or unexpected WAN latency")
        args = settings(name, inputs, metrics)
        fixed_k = inputs.get("fixed_k")
        if arm in policies and fixed_k != overrides.get(arm):
            raise ValueError(f"{name}: fixed_k changed within arm")
        if fixed_k is not None:
            overrides[arm] = fixed_k
        if name == "v31":
            frozen_settings = args
        elif name != "train" and args != frozen_settings:
            raise ValueError(f"{name}: frozen decoding settings changed")
        costs = None
        if metrics.get("training_credit") == COMMITTED:
            digest, shared_hashes = _cost_and_shared_hashes(name, inputs)
            blob = (folder / "compute_cost.json").read_bytes()
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError("train: compute cost digest mismatch")
            costs = compute_costs(json.loads(blob))
        credit = check_rows(name, rows, splits, metrics, auditing, costs=costs)
        if name == "train":
            train = aggregate(rows)
            if credit:
                train.update(training_credit=metrics["training_credit"], credit=credit)
            if costs is not None:
                train["compute_costs"] = costs
        current = metrics["policies"]
        policies.setdefault(arm, current)
        reference = policies["train" if arm == "new" else arm]
        for role in ROLES:
            if current[role].get("topk_candidates", LEGACY_TOPK) != reference[role].get(
                "topk_candidates", LEGACY_TOPK
            ):
                raise ValueError(f"{name}: different {role} topk_candidates")
            if any(current[role][k] != reference[role][k] for k in ("sha256", "after")):
                raise ValueError(f"{name}: different {role} policy")
        if name != "train" and name != arm + "1":
            if compare(runs[arm + "1"], rows)["first_diff"]:
                raise ValueError(f"{name}: did not reproduce timed outputs")
        if auditing:
            audit[arm] = {
                "tokens": metrics["generated_tokens"],
                "actions": action_histograms(
                    name,
                    rows,
                    candidates=current["main"].get("topk_candidates", LEGACY_TOPK),
                    fixed_k=fixed_k,
                ),
                "verifier_argmax_mismatches": sum(
                    x != y
                    for r in rows
                    for x, y in zip(r["gen_ids"], r["verifier"]["argmax"], strict=True)
                ),
            }
        else:
            runs[name] = rows
    # The original paired bootstrap uses head as baseline and fit as treatment.
    aliases = {"head": "v3", "fit": "new"}
    pairs = {k + n: runs[arm + n] for k, arm in aliases.items() for n in "12"}
    results = paired(pairs, len(runs["v31"]))
    return {
        "inputs_sha256": hashes,
        "links": links,
        "train": train,
        "policies": policies,
        **({"fixed_k": overrides} if overrides else {}),
        "runs": {name: aggregate(runs[name]) for name in TIMED},
        "paired": {
            key: {aliases.get(k, k): v for k, v in d.items()}
            for key, d in results.items()
        },
        "output": compare(runs["v31"], runs["new1"]),
        "audit": audit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(make_report(parser.parse_args().root), indent=2, allow_nan=False))
