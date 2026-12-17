"""CPU checks for the opt-in mixed-temperature CEE policy and its checkpoints."""

from argparse import Namespace

import numpy as np
import pytest
import torch

from src.rl_adapter import RLNetworkAdapter


OBS = (250, 100, [0.8, 0.5], 3.0, "gsm8k", False)


def _adapter(root, policy="token_match", *, resume=False, k=(1,), **options):
    if policy != "legacy":
        options.setdefault("rl_arp_summary", True)
    if policy not in ("legacy", "summary"):
        options.update(rl_temperature_state=True, cee_verification=policy)
        options.setdefault("temp", 0.0)
    return RLNetworkAdapter(
        Namespace(**options),
        model_path=str(root / "latest.pth"),
        best_model_path=str(root / "best.pth"),
        k_candidates=None if k is None else list(k),
        device="cpu",
        init_seed=73,
        init_strategy="resume" if resume else "fresh",
        batch_size=1,
    )


def test_temperature_and_sampling_entropy_follow_existing_summary(tmp_path):
    summary = _adapter(tmp_path, "summary")
    policy = _adapter(tmp_path)
    assert policy.feature_dim == policy.agent.feature_dim == 16
    assert policy.action_dim == len(policy.threshold_candidates)
    for temp, entropy, normalized in [
        (0.0, 0.0, 0.0),
        (0.7, 2.5, 0.25),
        (1.2, 12.0, 1.0),
    ]:
        summary.select_config(*OBS)  # old positional API, no args.temp
        policy.args.temp = temp
        k, _ = policy.select_config(*OBS, sampling_entropy=entropy)
        assert k == 1
        assert policy.last_state_seq.shape == (8, 16)
        np.testing.assert_array_equal(
            policy.last_state_seq[:, :14], summary.last_state_seq
        )
        np.testing.assert_allclose(policy.last_state_seq[-1, 14:], [temp, normalized])
    np.testing.assert_allclose(policy.last_state_seq[-2, 14:], [0.7, 0.25])


@pytest.mark.parametrize(
    "options, error",
    [
        ({"rl_arp_summary": False}, "rl_arp_summary"),
        ({"k": None}, "k_candidates"),
        ({"k": [2]}, "k_candidates"),
        ({"k": [1, 2]}, "k_candidates"),
        ({"rl_action_space": "topk_thr_gamma"}, "fixed gamma"),
        ({"rl_include_gamma_in_state": True}, "rl_include_gamma_in_state"),
        ({"policy": "rejection"}, "cee_verification"),
        ({"policy": None}, "cee_verification"),
    ],
)
def test_temperature_policy_requires_fixed_match(tmp_path, options, error):
    with pytest.raises(ValueError, match=error):
        _adapter(tmp_path, **options)


def test_bad_observation_does_not_advance_history_or_flush_reward(tmp_path):
    policy = _adapter(tmp_path)
    policy.select_config(*OBS, sampling_entropy=1.0)
    policy.step(2.0)
    before = policy.last_state_seq.copy()
    with pytest.raises(TypeError):
        policy.select_config(*OBS, 1.0)
    with pytest.raises(ValueError, match="sampling_entropy"):
        policy.select_config(*OBS)
    for invalid in (-0.1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="sampling_entropy"):
            policy.select_config(*OBS, sampling_entropy=invalid)
    for temp in (-0.1, float("nan"), float("inf")):
        policy.args.temp = temp
        with pytest.raises(ValueError, match="temp"):
            policy.select_config(*OBS, sampling_entropy=1.0)
    np.testing.assert_array_equal(np.array(policy.state_history), before)
    assert not policy.agent.memory and policy.last_reward == 2.0


@pytest.mark.parametrize("protocol", ["token_match", "shared_match"])
def test_temperature_checkpoint_round_trip_across_temperatures(tmp_path, protocol):
    policy = _adapter(tmp_path, protocol)
    policy.select_config(*OBS, sampling_entropy=0.0)
    policy.step(1.0)
    policy.save()
    path = tmp_path / "latest.pth"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["temperature_state"] == {"version": 1, "cee_verification": protocol}
    assert data["arp_summary"] is True and data["topk_candidates"] == [1]
    frozen = _adapter(tmp_path, protocol, resume=True, temp=0.7, disable_rl_update=True)
    assert frozen.frozen and frozen.agent.update_count == 1
    assert frozen.agent.memory[-1][0].shape == (8, 16)
    frozen.select_config(*OBS, sampling_entropy=4.0)
    np.testing.assert_allclose(frozen.state_history[-1][-2:], [0.7, 0.4])


@pytest.mark.parametrize(
    "source, other",
    [
        ("legacy", "token_match"),
        ("summary", "token_match"),
        ("token_match", "legacy"),
        ("token_match", "summary"),
        ("token_match", "shared_match"),
    ],
)
def test_schema_mismatch_rejects_resume_and_overwrite(tmp_path, source, other):
    writer = _adapter(tmp_path, source)
    incompatible = _adapter(tmp_path, other)
    writer.save()
    path = tmp_path / "latest.pth"
    buffer = tmp_path / "latest.pth.buffer"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert ("temperature_state" in data) == (source == "token_match")
    before = path.read_bytes(), buffer.read_bytes()
    with pytest.raises(ValueError, match="rl_temperature_state"):
        _adapter(tmp_path, other, resume=True)
    with pytest.raises(ValueError, match="rl_temperature_state"):
        incompatible.save()
    assert (path.read_bytes(), buffer.read_bytes()) == before
    assert not list(tmp_path.glob("*.corrupt"))


def test_checkpoint_grid_must_not_override_placeholder(tmp_path):
    _adapter(tmp_path).save()
    path = tmp_path / "latest.pth"
    data = torch.load(path, map_location="cpu", weights_only=True)
    data["topk_candidates"] = [2]  # same output shape, different semantics
    torch.save(data, path)
    with pytest.raises(ValueError, match="topk_candidates"):
        _adapter(tmp_path, resume=True)


def test_unselected_diagnostic_policy_and_replay_are_protected(tmp_path):
    writer = _adapter(tmp_path, "shared_match")
    other = _adapter(tmp_path, "token_match")
    writer.agent.save(str(tmp_path / "best.pth"))
    path = tmp_path / "best_tps.pth"
    buffer = tmp_path / "best_tps.pth.buffer"
    other.agent.store_transition("s", 0, 1, "t", True)
    other.agent.save(str(path))
    before = path.read_bytes(), buffer.read_bytes()
    resumed = _adapter(tmp_path, "shared_match", resume=True, rl_track_best_tps=True)
    with pytest.raises(ValueError, match="cee_verification"):
        resumed.save(4.0)
    assert (path.read_bytes(), buffer.read_bytes()) == before
