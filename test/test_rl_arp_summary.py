"""Opt-in ARP observations must not silently replace a different policy."""

from argparse import Namespace

import numpy as np
import pytest
import torch

from src.rl_adapter import RLNetworkAdapter


def _adapter(root, summary, *, strategy="fresh", **args):
    # Omit the new flag entirely for pre-summary callers.
    if summary:
        args["rl_arp_summary"] = True
    return RLNetworkAdapter(
        Namespace(**args),
        model_path=str(root / "latest.pth"),
        best_model_path=str(root / "best.pth"),
        device="cpu",
        init_seed=73,
        init_strategy=strategy,
    )


@pytest.mark.parametrize("gamma", [False, True])
def test_summary_appends_to_legacy_state_and_uses_prior_verification(tmp_path, gamma):
    args = dict(rl_include_gamma_in_state=gamma, gamma1=4)
    legacy = _adapter(tmp_path, False, **args)
    summary = _adapter(tmp_path, True, **args)
    for adapter in (legacy, summary):
        adapter.select_config(250, 100, [0.8, 0.5], 3, "gsm8k", training=False)
    base = [0.25, 0.2, 0.3, 0.5, 0, 1, 0, 0, 0, 0] + ([0.25] if gamma else [])
    assert legacy.last_state_seq.shape == (8, len(base))
    assert summary.last_state_seq.shape == (8, len(base) + 4)
    np.testing.assert_allclose(legacy.last_state_seq[-1], base)
    np.testing.assert_array_equal(summary.last_state_seq[:, :-4], legacy.last_state_seq)
    # E[accepted] = P(first) + P(first and second).
    expected = [0.65, 0.5, 1.2 / 2.2, 0.5]
    np.testing.assert_allclose(summary.last_state_seq[-1, -4:], expected)
    summary.observe_acceptance(3, 4)
    summary.observe_acceptance(0, 0)
    summary.step(1.0)
    summary.select_config(250, 100, [], 3, training=False)
    before, _, _, after, _ = summary.agent.memory[-1]
    np.testing.assert_allclose(before[-1, -4:], expected)
    np.testing.assert_allclose(after[-1, -4:], [0.5, 0.5, 0, 0.55])
    assert after[-1, 3] == 0.5


@pytest.mark.parametrize("summary", [False, True])
def test_round_trip_and_mismatch_never_quarantines_healthy_agent(tmp_path, summary):
    first = _adapter(tmp_path, summary)
    first.agent.update_count = 7
    first.save(2.0)
    path = tmp_path / "latest.pth"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert ("arp_summary" in data) == summary
    original = path.read_bytes()
    with pytest.raises(ValueError, match="--rl_arp_summary"):
        _adapter(tmp_path, not summary, strategy="resume")
    assert not (tmp_path / "latest.pth.corrupt").exists()
    assert path.read_bytes() == original
    restored = _adapter(tmp_path, summary, strategy="resume")
    assert restored.agent.update_count == 7
    restored.save(3.0)


@pytest.mark.parametrize("summary", [False, True])
@pytest.mark.parametrize("destination", ["latest.pth", "best_tps.pth"])
def test_unselected_save_target_and_buffer_protected(tmp_path, summary, destination):
    writer = _adapter(tmp_path, summary)
    other = _adapter(tmp_path, not summary)
    writer.agent.save(str(tmp_path / "best.pth"))
    target = tmp_path / destination
    buffer = tmp_path / (destination + ".buffer")
    other.agent.store_transition("s", 0, 1, "t", True)
    other.agent.save(str(target))
    before = target.read_bytes(), buffer.read_bytes()
    resumed = _adapter(tmp_path, summary, strategy="resume", rl_track_best_tps=True)
    with pytest.raises(ValueError, match="--rl_arp_summary"):
        resumed.save(4.0)
    assert (target.read_bytes(), buffer.read_bytes()) == before
    assert not list(tmp_path.glob("*.corrupt"))


def test_summary_evaluation_never_falls_back_to_random_or_writes(tmp_path):
    args = dict(strategy="resume", disable_rl_update=True)
    with pytest.raises(FileNotFoundError, match="--rl_arp_summary"):
        _adapter(tmp_path, True, **args)
    with pytest.raises(ValueError, match="--rl_arp_summary"):
        _adapter(tmp_path, True, disable_rl_update=True)
    _adapter(tmp_path, True).save(1.0)
    path = tmp_path / "latest.pth"
    original = path.read_bytes()
    with pytest.raises(RuntimeError):
        _adapter(tmp_path, True, rl_include_gamma_in_state=True, **args)
    frozen = _adapter(tmp_path, True, **args)
    frozen.save(4.0)
    assert path.read_bytes() == original
    path.write_bytes(b"torn checkpoint")
    with pytest.raises(RuntimeError):
        _adapter(tmp_path, True, **args)
    assert path.read_bytes() == b"torn checkpoint"
    assert not list(tmp_path.glob("*.corrupt"))
