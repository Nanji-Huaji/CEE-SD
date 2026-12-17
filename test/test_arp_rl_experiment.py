"""Exercise the isolated WAN20 DDQN training path without an LLM or a GPU."""

import json
import random
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.baselines import runtime
from src.rl_adapter import RLNetworkAdapter
from tools.arp_rl_experiment import (
    PAIRS,
    FixedTransfer,
    NextDraft,
    arguments,
    audit_actions,
    check_policy,
    checkpoint,
    parse_options,
    reset_request,
    split_indices,
    verify_checkpoint,
)


def test_default_training_prices_orin_and_4090_separately(tmp_path):
    args, argv = arguments("train", tmp_path / "train")
    path = argv[argv.index("--rl_compute_cost_json") + 1]
    assert args.rl_compute_cost_json == path
    with open(path) as f:
        prices = json.load(f)
    # BF16 hot wall-clock means, seconds per call (not per verified token).
    assert prices["little"] == pytest.approx(0.0104906191)
    assert prices["draft"] == pytest.approx(0.0055663313)
    assert prices["draft_verify"] == pytest.approx(0.0062679022)
    assert prices["target"] == pytest.approx(0.0145660812)


@pytest.mark.parametrize(
    "invalid", [None, -1, 0, True, "0.02", float("nan"), float("inf")]
)
def test_training_rejects_incomplete_or_invalid_compute_prices(tmp_path, invalid):
    path = tmp_path / "price.json"
    profile = dict(little=0.01, draft=0.004, target=0.016)
    if invalid is not None:
        profile["draft_verify"] = invalid
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="draft_verify"):
        arguments("train", tmp_path, compute_cost_json=path)


def test_training_price_override_has_no_speed_order_constraint(tmp_path):
    path = tmp_path / "test-prices.json"
    profile = dict(little=0.002, draft=0.004, draft_verify=0.005, target=0.018)
    path.write_text(json.dumps(profile))
    opt = parse_options(["train", "--out", "dest", "--compute-cost-json", str(path)])
    args, _ = arguments(
        opt.arm, opt.out, credit=opt.credit, compute_cost_json=opt.compute_cost_json
    )
    assert args.rl_compute_cost_json == str(path)
    with pytest.raises(SystemExit):
        parse_options(["v3", "--out", "dest", "--compute-cost-json", str(path)])


def test_training_cli_defaults_to_committed_credit_and_can_replay_old_modes(tmp_path):
    for flags, mode in [
        ([], "committed_mixed"),
        (["--round-credit"], "committed_mixed"),
        (["--legacy-credit"], "pre_reply"),
        (["--legacy-round-credit"], "full_mixed"),
    ]:
        opt = parse_options(["train", "--out", str(tmp_path), *flags])
        assert opt.credit == mode
        args, _ = arguments(opt.arm, opt.out, credit=opt.credit)
        with open(args.rl_compute_cost_json) as f:
            prices = json.load(f)
        if mode == "committed_mixed":
            assert prices["little"] > prices["draft"]
        else:
            assert (prices["little"], prices["draft"]) == (0.0055, 0.0061)
    for arm in ("v3", "new"):
        assert parse_options([arm, "--out", "dest"]).credit is None
        for flag in ("--round-credit", "--legacy-credit", "--legacy-round-credit"):
            with pytest.raises(SystemExit):
                parse_options([arm, "--out", "dest", flag])
    with pytest.raises(SystemExit):
        parse_options(
            ["train", "--out", "dest", "--legacy-credit", "--compute-cost-json", "x"]
        )


def test_legacy_joint_training_keeps_the_old_grid_and_initial_k(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runtime, "RLNetworkAdapter", partial(RLNetworkAdapter, device="cpu")
    )
    for flag in ("--legacy-joint", "--legacy-credit", "--legacy-round-credit"):
        opt = parse_options(["train", "--out", str(tmp_path / flag), flag])
        args, _ = arguments(
            opt.arm, opt.out, credit=opt.credit, legacy_joint=opt.legacy_joint
        )
        main, little = runtime._build_rl_adapters(args)
        assert args.transfer_top_k == 300
        assert (main.action_dim, little.action_dim) == (88, 66)
    for arm in ("v3", "new"):
        with pytest.raises(SystemExit):
            parse_options([arm, "--out", "dest", "--legacy-joint"])


@torch.no_grad()
def test_frozen_k_respects_joint_argmax_and_audits_the_wire(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runtime, "RLNetworkAdapter", partial(RLNetworkAdapter, device="cpu")
    )
    old = tmp_path / "train"
    args, _ = arguments("train", old, legacy_joint=True)
    policies = {}
    for role, policy in zip(PAIRS, runtime._build_rl_adapters(args), strict=True):
        train = NextDraft(policy)
        for _ in range(33):
            train.select_config(20, 50, [0.7], 2.0, "gsm8k")
            train.step(1.0)
        train.save()
        # The historical metrics did not include topk_candidates.
        policies[role] = {"sha256": verify_checkpoint(policy, 0, 1, None)["sha256"]}
    (old / "metrics.json").write_text(json.dumps({"policies": policies}))

    states = [(bw, 50, [0.7], 2.0, "gsm8k") for bw in (20, 2, 5, 8, 13, 25)]
    for k in (None, 1, 32, 128):
        opts = ["new", "--trained", str(old), "--out", str(tmp_path / f"new-{k}")]
        opt = parse_options(opts if k is None else [*opts, "--fixed-k", str(k)])
        args, _ = arguments(opt.arm, opt.out, opt.trained, fixed_k=opt.fixed_k)
        assert args.transfer_top_k == (300 if k is None else k)
        main, little = runtime._build_rl_adapters(args)
        assert (main.action_dim, little.action_dim) == (88, 66)
        applied = main if opt.fixed_k is None else FixedTransfer(main, opt.fixed_k)
        choices = [applied.select_config(*state, training=False) for state in states]
        audit = audit_actions(applied, "main", 0, len(states))
        if k is None:
            original = choices
            assert "policy_topk" not in audit
        else:
            assert choices == [(k, t) for _, t in original]
            assert audit["policy_topk"] == [value for value, _ in original]
        assert audit["topk"] == [value for value, _ in choices]
        assert audit["threshold"] == [t for _, t in choices]
        verify_checkpoint(main, 1, 1, policies["main"]["sha256"])
    for arm, k in [("train", "1"), ("v3", "0"), ("new", "1024")]:
        with pytest.raises(SystemExit):
            parse_options([arm, "--out", "dest", "--fixed-k", k])


def test_splits_exclude_previous_prompts_and_test_prefix():
    parts = split_indices()
    train = parts["warmup"] + parts["train"]
    test = parts["test"]
    assert len(set(train)) == 401 and len(set(test)) == 32
    assert not set(train).intersection(random.Random(20261213).sample(range(7473), 161))
    assert min(test) >= 400
    for seed, count in [(1234, 80), (1241, 32)]:
        assert not set(test).intersection(
            random.Random(seed).sample(range(1319), count)
        )


@torch.no_grad()
def test_credit_is_for_next_draft_and_not_across_requests(tmp_path):
    p = RLNetworkAdapter(
        SimpleNamespace(rl_arp_summary=True),
        device="cpu",
        init_seed=73,
        init_strategy="fresh",
        model_path=str(tmp_path / "latest.pth"),
        best_model_path=str(tmp_path / "best.pth"),
    )
    train = NextDraft(p)
    actions = []
    for rewards in ([100.0, 1.0, 2.0], [300.0], [400.0, 4.0]):
        train.acceptance_ema = 0.5
        assert p.acceptance_ema == 0.5
        for reward in rewards:
            train.select_config(20, 50, [0.5], 1, "gsm8k")
            actions.append(p.last_action)
            train.observe_acceptance(1, 1)
            train.step(reward)
        train.save()
    assert [(a, r, d) for _, a, r, _, d in p.agent.memory] == [
        (actions[0], 1.0, False),
        (actions[1], 2.0, True),
        (actions[4], 4.0, True),
    ]
    assert np.array_equal(p.agent.memory[0][3], p.agent.memory[1][0])
    assert p.agent.memory[0][3][-1, -1] == pytest.approx(0.6)
    assert not train.episode


@torch.no_grad()
def test_fresh_train_save_freeze_both_agents(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runtime, "RLNetworkAdapter", partial(RLNetworkAdapter, device="cpu")
    )
    folder = tmp_path / "train"
    args, _ = arguments("train", folder)
    assert args.use_stochastic_comm and args.edge_cloud_bandwidth == 20
    assert args.rl_charge_queue and not args.disable_rl_update and args.seed == 1234
    assert (args.state_bw_scaling, args.state_latency_scaling) == ("log", "centi")
    assert args.transfer_top_k == 1
    policies = {}
    for role, p in zip(PAIRS, runtime._build_rl_adapters(args), strict=True):
        assert p.topk_candidates == [1]
        assert p.action_dim == (8 if role == "main" else 6)
        adapter = SimpleNamespace(
            keep_head_feature=False, threshold=0.6, reset_step=lambda: None
        )
        initial = check_policy(p, adapter, role, "train", folder)
        p.frozen = True
        p.select_config(20, 50, [0.7], 2.0, training=False)
        reset_request(p, adapter, initial)
        assert not np.any(p.state_history)
        p.frozen = False
        old = [t.clone() for t in p.agent.policy_net.parameters()]
        train = NextDraft(p)
        for _ in range(34):
            k, _ = train.select_config(20, 50, [0.7], 2.0, "gsm8k", training=True)
            assert k == 1
            train.step(2.0)
        train.save()
        assert any(
            not torch.equal(a, b)
            for a, b in zip(old, p.agent.policy_net.parameters(), strict=True)
        )
        policies[role] = verify_checkpoint(p, 0, 2, None)
    (folder / "metrics.json").write_text(json.dumps({"policies": policies}))
    args, _ = arguments("new", tmp_path / "new", folder)
    assert args.disable_rl_update and args.rl_arp_summary
    assert args.transfer_top_k == 1
    assert args.rl_compute_cost_json == "configs/compute_cost_model_qwen15.json"
    for role, p in zip(PAIRS, runtime._build_rl_adapters(args), strict=True):
        assert p.frozen and not p.agent.memory
        assert policies[role]["topk_candidates"] == p.topk_candidates == [1]
        assert p.action_dim == (8 if role == "main" else 6)
        p.select_config(20, 50, [0.8], 3.0)
        k, t = p.select_config(19, 50, [0.6], 2.0)
        observed = audit_actions(p, role, 1, 1)
        assert observed == (
            {"threshold": [t], "topk": [k]} if role == "main" else {"threshold": [t]}
        )
        with pytest.raises(RuntimeError, match="Incomplete"):
            audit_actions(p, role, 0, 1)
        p.step(1.0)
        p.save()
        assert k == 1
        verify_checkpoint(p, 2, 2, policies[role]["sha256"])
        # A same-width relabelling must not pass as a valid training result.
        data = torch.load(p.model_path, map_location="cpu", weights_only=True)
        data["topk_candidates"] = [32]
        torch.save(data, p.model_path)
        with pytest.raises(RuntimeError, match="grid"):
            verify_checkpoint(p, 0, 2, None)
    policies["little"].pop("topk_candidates")
    (folder / "metrics.json").write_text(json.dumps({"policies": policies}))
    with pytest.raises(ValueError, match="grids"):
        arguments("new", tmp_path / "mismatched", folder)
    policies["little"]["topk_candidates"] = [1]
    (folder / "metrics.json").write_text(json.dumps({"policies": policies}))
    checkpoint(folder / "policies", "main").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint"):
        arguments("new", tmp_path / "broken", folder)
