"""CPU-only tests for the standalone frozen-policy report."""

import hashlib
import json
import subprocess
import sys

import pytest

from tools import arp_rl_report as report


@pytest.fixture
def experiment(tmp_path):
    return _experiment(tmp_path, full=False)


PRICES = dict(little=0.01, draft=0.02, draft_verify=0.03, target=0.04)


@pytest.fixture
def committed(tmp_path):
    return _experiment(tmp_path, full=True, committed=True)


@pytest.fixture
def greedy(tmp_path):
    return _experiment(tmp_path, full=True, committed=True, greedy=True)


def _experiment(tmp_path, *, full, committed=False, greedy=False, fixed_k=None):
    mode = "committed_mixed" if committed else "full_mixed"
    splits = [["warmup", 400, "warmup", 20]]
    for split, count in (("train", 400), ("test", 32)):
        splits.extend([split, i, f"{split}-{i}", 20] for i in range(count))
    for name in ("train", "v31", "new1", "new2", "v32", "audit-v3", "audit-new"):
        folder = tmp_path / name
        folder.mkdir()
        audit = name.startswith("audit-")
        train = name == "train"
        arm = "train" if train else "v3" if "v3" in name else "new"
        summary = arm != "v3"
        argv = (
            f"--exp_name {name} --arp_predictor {report.PREDICTOR} "
            "--arp_stop_mode cumulative --use_rl_adapter --use_stochastic_comm "
            "--comm_trace_mode static --edge_cloud_bandwidth 20 --temp 0 "
            "--state_bw_scaling log --state_latency_scaling centi "
            "--use_cuda_graph --max_tokens 128"
        ).split()
        threshold_only = greedy and summary
        override = (fixed_k or {}).get(arm)
        if greedy or fixed_k:
            initial_k = override or (1 if threshold_only else 300)
            argv += ["--transfer_top_k", str(initial_k)]
        if summary:
            argv.append("--rl_arp_summary")
        if not train:
            argv.append("--disable_rl_update")
            for role in ("main", "little"):
                for suffix in ("path", "best_path"):
                    argv += [f"--{role}_rl_{suffix}", f"{name}/{role}"]
        inputs = dict(
            arm=arm,
            argv=argv,
            splits=splits,
            gpu="GPU",
            torch="2.6",
            cuda="12.4",
            capacity=608,
            audit_target=audit,
            inputs_sha256={report.PREDICTOR: "v2", report.TRACE: "wan"},
        )
        if override is not None:
            inputs["fixed_k"] = override
        if full and train:
            inputs["training_credit"] = mode
        if committed:
            source = "/remote/device.json" if train else "/remote/legacy.json"
            argv += ["--rl_compute_cost_json", source]
            blob = json.dumps({**PRICES, "_meta": "trial"} if train else {}).encode()
            inputs["inputs_sha256"][source] = hashlib.sha256(blob).hexdigest()
            if train:
                (folder / "compute_cost.json").write_bytes(blob)
        (folder / "inputs.json").write_text(json.dumps(inputs))
        steps = dict.fromkeys(report.ROLES, 369 if summary else 800)
        if full and summary and not threshold_only:
            steps["main"] = 769
        rows = []
        for split, i, pid, _ in splits:
            if split != ("train" if train else "test"):
                continue
            ids = [1, 7 if i == 1 and summary else 8] if i else [4] * 128
            row = dict(
                split=split,
                index=i,
                prompt_id=pid,
                gen_ids=ids,
                generated_tokens=len(ids),
                correct=True,
                target_forward_times=2,
                little_generated_tokens=2,
                little_accepted_tokens=1,
                draft_generated_tokens=2,
                draft_accepted_tokens=1,
                little_forward_times=2,
                draft_forward_times=2,
                edge_cloud_data_bytes=128,
                time=100 if audit else 1 if summary else 2,
                wall_time=3,
                computation_time=1,
                communication_time=1,
                queuing_time=1,
                updates=dict.fromkeys(report.ROLES, max(0, i - 30)) if train else steps,
            )
            if full and train:
                if not threshold_only:
                    row["updates"]["main"] = max(0, 2 * i - 29)
                row.update(edge_end_data_bytes=128, edge_end_comm_time=0.25)
                row["credit"] = dict(
                    main_bytes=256,
                    main_comm_s=1,
                    little_bytes=128,
                    little_comm_s=0.25,
                    reply_k_bytes=16,
                    reply_k_tx_s=0.001,
                )
                if committed:
                    row.update(little_forward_times=3, draft_forward_times=5)
                    row["credit"].update(
                        committed_tokens=len(ids),
                        little_committed_tokens=1,
                        little_compute_s=0.09,
                        main_compute_s=0.23,
                    )
            if audit:
                row["verifier"] = {"argmax": [1, 8] if i == 1 else ids}
                topk = [1, 1] if threshold_only else [4 if summary else 2, 8]
                row["actions"] = {
                    "main": {"topk": topk, "threshold": [0.8, 0.2]},
                    "little": {"threshold": [0.5, 0.9]},
                }
                if override is not None:
                    row["actions"]["main"].update(policy_topk=topk, topk=[override] * 2)
            rows.append(row)
        (folder / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
        policies = {
            role: dict(
                before=0 if train else steps[role],
                after=steps[role],
                sha256=f"{role}-{steps[role]}",
                feature_dim=14 if summary else 10,
            )
            for role in report.ROLES
        }
        if greedy or fixed_k:
            for policy in policies.values():
                policy["topk_candidates"] = (
                    [1] if threshold_only else [2**i for i in range(11)]
                )
        metrics = dict(
            rows=len(rows),
            generated_tokens=sum(len(r["gen_ids"]) for r in rows),
            policies=policies,
            rl_arp_summary=summary,
            eval_mode="adaptive_tridecoding",
            models={"target": {"resolved": "target"}},
            checkpoints={
                "arp_predictor": {"sha256": "v2"},
                "acc_head_small_draft": {"dir": "small"},
                "acc_head_draft_target": {"dir": "large"},
            },
            edge_cloud_bandwidth_mbps_stats={"min": 2, "mean": 9, "max": 27},
            edge_cloud_ntt_ms_stats=dict.fromkeys(["min", "mean", "max"], 50),
            edge_end_data_bytes=128 * len(rows),
        )
        if override is not None:
            metrics["fixed_k"] = override
        if full and train:
            metrics.update(
                training_credit=mode,
                little_forward_times=1200 if committed else 800,
                draft_forward_times=2000 if committed else 800,
                little_accepted_tokens=400,
                draft_accepted_tokens=400,
                target_forward_times=800,
                communication_time=400,
                edge_end_comm_time=100,
                edge_cloud_data_bytes=51200,
            )
        (folder / "metrics.json").write_text(json.dumps(metrics))
    return tmp_path


def test_threshold_only_drops_terminal_updates_but_bills_every_round(greedy):
    data = report.make_report(greedy)
    assert data["train"]["target_forward_times"] == 800
    assert data["train"]["credit"]["main_bytes"] == 102400
    for role in report.ROLES:
        assert data["policies"]["train"][role]["after"] == 369
    assert data["audit"]["new"]["actions"]["main_topk"] == {1: 64}
    assert "fixed_k" not in data


def test_historical_v3_without_grid_or_transfer_flag_pairs_with_greedy(greedy):
    for run in ("v31", "v32", "audit-v3"):
        folder = greedy / run
        inputs = json.loads((folder / "inputs.json").read_text())
        argv = inputs["argv"]
        i = argv.index("--transfer_top_k")
        del argv[i : i + 2]
        (folder / "inputs.json").write_text(json.dumps(inputs))
        metrics = json.loads((folder / "metrics.json").read_text())
        for policy in metrics["policies"].values():
            del policy["topk_candidates"]
        (folder / "metrics.json").write_text(json.dumps(metrics))
    actions = report.make_report(greedy)["audit"]["v3"]["actions"]
    assert actions["main_topk"] == {2: 32, 8: 32}


@pytest.mark.parametrize(
    "run,roles,grid,transfer",
    [
        ("train", ("little",), [1, 2], "1"),
        ("new1", ("little",), [True], "1"),
        ("new2", report.ROLES, None, "300"),  # Missing means legacy, unlike train.
        ("v31", report.ROLES, [1], "1"),
        ("audit-v3", report.ROLES, [1, 2, 4], "300"),
    ],
)
def test_rejects_wrong_policy_grid(greedy, run, roles, grid, transfer):
    folder = greedy / run
    metrics = json.loads((folder / "metrics.json").read_text())
    for role in roles:
        if grid is None:
            del metrics["policies"][role]["topk_candidates"]
        else:
            metrics["policies"][role]["topk_candidates"] = grid
    (folder / "metrics.json").write_text(json.dumps(metrics))
    inputs = json.loads((folder / "inputs.json").read_text())
    argv = inputs["argv"]
    argv[argv.index("--transfer_top_k") + 1] = transfer
    (folder / "inputs.json").write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match=f"{run}: .*topk"):
        report.make_report(greedy)


@pytest.mark.parametrize("full", [False, True])
def test_threshold_only_requires_committed_credit(tmp_path, full):
    _experiment(tmp_path, full=full, greedy=True)
    with pytest.raises(ValueError, match="train: .*committed"):
        report.make_report(tmp_path)


@pytest.mark.parametrize(
    "run,flags",
    [
        ("train", "--transfer_top_k 300"),
        ("train", "--transfer_top_k 1 --transfer_top_k=300"),
        ("new1", ""),
        ("v31", "--transfer_top_k 1"),
        ("v31", ""),
        ("new2", "--transfer_top_k 1 --transfer_top_k 1"),
    ],
)
def test_transfer_top_k_must_match_policy(greedy, run, flags):
    path = greedy / run / "inputs.json"
    inputs = json.loads(path.read_text())
    argv = inputs["argv"]
    i = argv.index("--transfer_top_k")
    argv[i : i + 2] = flags.split()
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match=f"{run}: .*--transfer_top_k"):
        report.make_report(greedy)


@pytest.mark.parametrize(
    "greedy,overrides",
    [(True, {"v3": 1, "new": 32}), (False, {"new": 128}), (True, {"new": 1})],
)
def test_fixed_k_discloses_executed_and_original_actions(tmp_path, greedy, overrides):
    root = _experiment(
        tmp_path, full=True, committed=True, greedy=greedy, fixed_k=overrides
    )
    data = report.make_report(root)
    assert data["fixed_k"] == overrides
    for arm, k in overrides.items():
        actions = data["audit"][arm]["actions"]
        assert actions["main_topk"] == {k: 64}
        if greedy and arm == "new":
            assert actions["main_policy_topk"] == {1: 64}
        else:
            assert actions["main_policy_topk"] == {2 if arm == "v3" else 4: 32, 8: 32}
        assert actions["main_threshold"] == {0.8: 32}


@pytest.mark.parametrize(
    "run,inputs_k,metrics_k",
    [
        ("train", 1, 1),
        ("new1", 1, None),
        ("new1", None, 1),
        ("new1", True, 1),
        ("new1", 1, 1.0),
        ("new1", 2, 2),
        ("audit-new", 1, 32),
    ],
)
def test_requires_matching_explicit_frozen_overrides(greedy, run, inputs_k, metrics_k):
    for file, k in (("inputs.json", inputs_k), ("metrics.json", metrics_k)):
        path = greedy / run / file
        data = json.loads(path.read_text())
        data["fixed_k"] = k
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"{run}: .*fixed_k"):
        report.make_report(greedy)


@pytest.mark.parametrize("run", ["new2", "audit-new"])
def test_same_arm_cannot_drop_even_redundant_fixed_k(tmp_path, run):
    root = _experiment(
        tmp_path, full=True, committed=True, greedy=True, fixed_k={"new": 1}
    )
    for file in ("inputs.json", "metrics.json"):
        path = root / run / file
        data = json.loads(path.read_text())
        del data["fixed_k"]
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"{run}: .*fixed_k"):
        report.make_report(root)


@pytest.mark.parametrize(
    "arm,field,values",
    [
        ("new", "topk", [1, 32]),
        ("new", "policy_topk", [32, 1]),
        ("new", "policy_topk", [True, 1]),
        ("new", "policy_topk", [1]),
        ("new", "policy_topk", None),
        ("v3", "policy_topk", [1, 2]),
        ("v3", "topk", [2, 3]),
    ],
)
def test_validates_both_k_sequences_per_request(tmp_path, arm, field, values):
    root = _experiment(
        tmp_path, full=True, committed=True, greedy=True, fixed_k={"new": 32}
    )
    path = root / f"audit-{arm}" / "rows.jsonl"
    rows = report.load_rows(path)
    actions = rows[0]["actions"]["main"]
    if values is None:
        del actions[field]
    else:
        actions[field] = values
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match=f"audit-{arm}: .*{field}"):
        report.make_report(root)


def test_committed_training_uses_snapshot_not_remote_source(committed):
    data = report.make_report(committed)
    train = data["train"]
    assert train["training_credit"] == "committed_mixed"
    assert train["compute_costs"] == PRICES
    assert train["credit"] == pytest.approx(
        dict(
            main_bytes=102400,
            main_comm_s=400,
            little_bytes=51200,
            little_comm_s=100,
            reply_k_bytes=6400,
            reply_k_tx_s=0.4,
            committed_tokens=926,
            little_committed_tokens=400,
            little_compute_s=36,
            main_compute_s=92,
        )
    )
    assert data["policies"]["train"]["main"]["after"] == 769
    assert data["policies"]["train"]["little"]["after"] == 369


def test_rejects_changed_cost_snapshot_even_if_prices_match(committed):
    path = committed / "train" / "compute_cost.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="train: .*digest"):
        report.make_report(committed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("committed_tokens", 127),
        ("committed_tokens", 128.0),
        ("little_committed_tokens", 1.0),
        ("little_accepted_tokens", 0),
        ("draft_accepted_tokens", 0),
    ],
)
def test_committed_tokens_must_be_real_outputs_of_both_stages(committed, field, value):
    folder = committed / "train"
    rows = report.load_rows(folder / "rows.jsonl")
    inputs = json.loads((folder / "inputs.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    row = rows[0]
    (row if field in row else row["credit"])[field] = value
    with pytest.raises(ValueError, match="train: .*credit"):
        report.check_rows("train", rows, inputs["splits"], metrics, False, costs=PRICES)


@pytest.mark.parametrize("field", ["little_compute_s", "main_compute_s"])
def test_rejects_offsetting_per_request_compute_errors(committed, field):
    path = committed / "train" / "rows.jsonl"
    rows = report.load_rows(path)
    rows[0]["credit"][field] += 0.01
    rows[1]["credit"][field] -= 0.01
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="train: .*credit.*compute"):
        report.make_report(committed)


@pytest.mark.parametrize("run", ["train", "v31"])
@pytest.mark.parametrize("bad", ["duplicate", "missing_digest", "missing_flag"])
def test_cost_exception_requires_one_declared_file(committed, run, bad):
    path = committed / run / "inputs.json"
    data = json.loads(path.read_text())
    if bad == "duplicate":
        data["argv"] += ["--rl_compute_cost_json", "undeclared.json"]
    elif bad == "missing_digest":
        del data["inputs_sha256"][data["argv"][-1]]
    else:
        del data["argv"][-2:]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"{run}: .*cost"):
        report.make_report(committed)


@pytest.mark.parametrize(
    "field", ["little_accepted_tokens", "draft_accepted_tokens", "draft_forward_times"]
)
def test_committed_credit_checks_aggregate_counters(committed, field):
    path = committed / "train" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics[field] += 1
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="train: .*credit"):
        report.make_report(committed)


def test_committed_mode_cannot_fall_back_to_unpriced_six_field_credit(tmp_path):
    folder = _experiment(tmp_path, full=True) / "train"
    rows = report.load_rows(folder / "rows.jsonl")
    metrics = json.loads((folder / "metrics.json").read_text())
    splits = json.loads((folder / "inputs.json").read_text())["splits"]
    metrics["training_credit"] = "committed_mixed"
    with pytest.raises(ValueError, match="train: .*cost"):
        report.check_rows("train", rows, splits, metrics, False)


def test_full_credit_counts_terminal_main_actions_only(tmp_path):
    data = report.make_report(_experiment(tmp_path, full=True))
    assert data["policies"]["train"]["main"]["after"] == 769
    assert data["policies"]["train"]["little"]["after"] == 369
    assert data["train"]["training_credit"] == "full_mixed"
    assert data["train"]["credit"] == pytest.approx(
        {
            "main_bytes": 102400,
            "main_comm_s": 400,
            "little_bytes": 51200,
            "little_comm_s": 100,
            "reply_k_bytes": 6400,
            "reply_k_tx_s": 0.4,
        }
    )
    assert "credit" not in data["runs"]["new1"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("main_bytes", 255),
        ("main_comm_s", 0.75),
        ("little_bytes", 129),
        ("little_comm_s", 0.26),
        ("reply_k_bytes", 129),
        ("reply_k_tx_s", 0.8),
        ("reply_k_tx_s", float("nan")),
        ("reply_k_bytes", -1),
        ("reply_k_bytes", 0),
    ],
)
def test_rejects_bad_credit_per_question(tmp_path, key, value):
    path = _experiment(tmp_path, full=True) / "train" / "rows.jsonl"
    rows = report.load_rows(path)
    rows[0]["credit"][key] = value
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="train: .*credit"):
        report.make_report(tmp_path)


@pytest.mark.parametrize(
    "run,file,key,value",
    [
        ("train", "inputs.json", "training_credit", "bad_mode"),
        ("train", "metrics.json", "training_credit", None),
        ("train", "metrics.json", "target_forward_times", 799),
        ("train", "metrics.json", "edge_cloud_data_bytes", 51199),
        ("train", "metrics.json", "edge_end_comm_time", 101),
        ("new1", "inputs.json", "training_credit", "full_mixed"),
    ],
)
def test_rejects_inconsistent_credit_metadata(tmp_path, run, file, key, value):
    path = _experiment(tmp_path, full=True) / run / file
    fields = json.loads(path.read_text())
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    path.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match=run):
        report.make_report(tmp_path)


@pytest.mark.parametrize("role", ["main", "little"])
def test_rejects_wrong_intermediate_full_credit_updates(tmp_path, role):
    path = _experiment(tmp_path, full=True) / "train" / "rows.jsonl"
    rows = report.load_rows(path)
    rows[31]["updates"][role] += 1
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="policy updates at 31"):
        report.make_report(tmp_path)


def test_cli_excludes_audits_from_timing(experiment):
    output = subprocess.check_output(
        [sys.executable, "-B", report.__file__, experiment]
    )
    data = json.loads(output)
    assert data["train"]["target_forward_times"] == 800
    assert data["policies"]["train"]["main"]["after"] == 369
    assert set(data["runs"]) == {"v31", "new1", "new2", "v32"}
    assert data["runs"]["new2"]["at_128"] == 1
    assert data["links"]["new2"]["edge_cloud_bandwidth_mbps_stats"]["mean"] == 9
    tps = data["paired"]["decode_tps"]
    assert (tps["v3"], tps["new"]) == (190 / 64, 190 / 32)
    assert tps["question_bootstrap_95_pct"] == [100, 100]
    assert data["output"] == {"identical": 31, "first_diff": {"1": [1, 8, 7]}}
    assert data["audit"]["v3"]["verifier_argmax_mismatches"] == 0
    assert data["audit"]["new"]["verifier_argmax_mismatches"] == 1
    for arm, first_k in (("new", "4"), ("v3", "2")):
        assert data["audit"][arm]["actions"] == {
            "main_topk": {first_k: 32, "8": 32},
            "main_threshold": {"0.8": 32},
            "little_threshold": {"0.5": 32},
        }


@pytest.mark.parametrize(
    "role,field", [("main", "topk"), ("main", "threshold"), ("little", "threshold")]
)
def test_checks_action_lengths_per_question(experiment, role, field):
    path = experiment / "audit-new" / "rows.jsonl"
    rows = report.load_rows(path)
    moved = rows[0]["actions"][role][field].pop()
    rows[1]["actions"][role][field].append(moved)
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match=f"{role}_{field} length"):
        report.make_report(experiment)


@pytest.mark.parametrize(
    "key",
    [
        "models",
        "acc_head_small_draft",
        "acc_head_draft_target",
        "edge_cloud_ntt_ms_stats",
        "edge_cloud_bandwidth_mbps_stats",
    ],
)
def test_rejects_changed_assets_or_missing_network(experiment, key):
    path = experiment / "new1" / "metrics.json"
    metrics = json.loads(path.read_text())
    section = metrics["checkpoints"] if key.startswith("acc_head") else metrics
    section[key] = {}
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="new1"):
        report.make_report(experiment)


@pytest.mark.parametrize(
    "run,field,value",
    [
        ("train", "after", 370),
        ("v32", "after", 801),
        ("audit-new", "before", 368),
        ("new1", "sha256", "wrong"),
        ("audit-v3", "sha256", "wrong"),
        ("new2", "feature_dim", 10),
    ],
)
def test_rejects_wrong_policy(experiment, run, field, value):
    path = experiment / run / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["policies"]["little"][field] = value
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match=run):
        report.make_report(experiment)


@pytest.mark.parametrize(
    "flag",
    [
        "--disable_rl_update",
        "--use_cuda_graph",
        "--use_stochastic_comm",
        "--rl_arp_summary",
        "--state_bw_scaling",
    ],
)
def test_rejects_protocol_drift(experiment, flag):
    path = experiment / "new2" / "inputs.json"
    inputs = json.loads(path.read_text())
    inputs["argv"].remove(flag)
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match="new2"):
        report.make_report(experiment)


@pytest.mark.parametrize(
    "run,key",
    [
        ("train", "prompt_id"),
        ("v31", "updates"),
        ("v32", "gen_ids"),
        ("audit-new", "gen_ids"),
        ("new1", "verifier"),
        ("new1", "actions"),
    ],
)
def test_rejects_misaligned_rows(experiment, run, key):
    path = experiment / run / "rows.jsonl"
    rows = report.load_rows(path)
    rows[1][key] = [3, 4]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match=run):
        report.make_report(experiment)
