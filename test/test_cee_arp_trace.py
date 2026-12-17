"""Public CEE trace contracts with real verification, wire quantization and rollback."""

import hashlib
import importlib.util
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.adapter import DecodingAdapter
from src.arp_predictor import GreedyPredictor
from src.baselines import runtime

# Reuse the CPU hardware doubles without instantiating another test case. `test`
# may resolve to Python's standard library when running this test on its own.
_SPEC = importlib.util.spec_from_file_location(
    "cee_round_support",
    Path(__file__).resolve().parents[1] / "test/test_adaptive_tridecoding_rounds.py",
)
support = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(support)


class _Head:
    device = torch.device("meta")
    delayed = False

    def __init__(self, base):
        self.base = base

    def reset_step(self):
        self.step_acc_probs = []
        self.step_features = []

    def predict(self, hidden_states):
        i = len(self.step_features)
        self.step_features.append((self.base + i, self.base + i + 0.5))
        if not self.delayed or i:
            self.step_acc_probs.append((self.base + i) / 100)
        return False


def _rows(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


@pytest.fixture
def decoder(monkeypatch):
    for key in ("ARP_FIT_TRACE", "ARP_CALIB_TRACE", "TOPK_TRACE", "CACHE_CHECK_TRACE"):
        monkeypatch.delenv(key, raising=False)

    class Cache(support._RowScriptedCache):
        instances = []
        scripts = {}

        def forward_context(self, prefix):
            self.hidden_states = torch.zeros(1, 1, 1)
            return super().forward_context(prefix)

    monkeypatch.setattr(runtime, "KVCacheModel", Cache)
    monkeypatch.setattr(torch.cuda, "Event", support._FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    obj = object.__new__(support._TestBaselines)
    obj.args = SimpleNamespace(
        gamma1=3,
        gamma2=1,
        max_tokens=1,
        temp=0.0,
        top_k=0,
        top_p=0.0,
        edge_cloud_bandwidth=10.0,
        edge_end_bandwidth=10.0,
        cloud_end_bandwidth=10.0,
        batch_delay=0.0,
        disable_rl_update=True,
        disable_eos_stop=True,
        little_model="little",
        draft_model="draft",
        target_model="target",
    )
    obj.vocab_size = 4
    obj.num_acc_tokens = []
    obj.accelerator = SimpleNamespace(is_main_process=True)
    obj.draft_forward_times = obj.target_forward_times = 0
    for role in ("little", "draft", "target"):
        setattr(
            obj, f"{role}_model", SimpleNamespace(kind=role, device=torch.device("cpu"))
        )
    obj.small_draft_adapter = _Head(10.0)
    obj.draft_target_adapter = _Head(20.0)
    obj.little_rl_adapter = obj.rl_adapter = None
    return obj


def test_calibration_uses_extension_wire_probability_before_rollback(
    decoder, monkeypatch, tmp_path
):
    path = tmp_path / "calib.jsonl"
    monkeypatch.setenv("ARP_CALIB_TRACE", str(path))
    decoder.args.temp = 1.0
    decoder.args.prob_payload_bits = 8
    # Prompt length two, then carried [1, 1]. The first draft token is 2. Its
    # 0.488 proposal mass rounds to 0.5 over the wire. At u=0.75 this changes
    # the outcome: 0.37/0.488 > u, but 0.37/0.5 < u. Suffix rows must survive.
    runtime.KVCacheModel.scripts = {
        "draft": {3: (0, 0.512, 0.488, 0), 4: support._one_hot(3)},
        "target": {3: (0, 0.50, 0.37, 0.13), 4: support._one_hot(3)},
    }
    monkeypatch.setattr(torch, "rand", lambda size, **kw: torch.full(size, 0.75, **kw))
    # All samples other than the first extension token have unique support.
    sample = torch.multinomial

    def choose(weights, *args, **kwargs):
        if weights[0, 2] > 0 and weights[0, 1] > 0:
            return torch.tensor([[2]])
        return sample(weights, *args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", choose)
    decoder.adaptive_tridecoding(torch.tensor([[3, 0]]), transfer_top_k=0)
    rows = _rows(path)
    assert [row["tok"] for row in rows] == [2, 3, 1]
    assert [row["arp"] for row in rows] == [0.20, 0.21, 0.22]
    assert [row["stage"] for row in rows] == ["draft"] * 3
    assert [row["position"] for row in rows] == [0, 1, 2]
    assert [row["candidate_offset"] for row in rows] == [2, 2, 2]
    assert [row["candidate_position"] for row in rows] == [2, 3, 4]
    assert [row["reached"] for row in rows] == [True, False, False]
    assert [row["accepted"] for row in rows] == [0, None, None]
    assert rows[0]["pd"] == pytest.approx(0.5)
    assert rows[0]["pt"] == pytest.approx(0.37)
    assert rows[0]["wire_label"] == rows[0]["ratio"] == pytest.approx(0.74)
    assert [row["gmatch"] for row in rows] == [0, 1, 1]
    assert runtime.KVCacheModel.instances[-1].current_length == 4


def test_greedy_fit_pairs_both_stages_and_keeps_unreached_separate(
    decoder, monkeypatch, tmp_path
):
    fit, calib = tmp_path / "fit.jsonl", tmp_path / "calib.jsonl"
    monkeypatch.setenv("ARP_FIT_TRACE", str(fit))
    monkeypatch.setenv("ARP_CALIB_TRACE", str(calib))
    decoder.args.gamma2 = 3
    # Little proposes three ones. Draft rejects the second, correcting it to
    # 2. Target rejects that correction before reaching any new draft token.
    runtime.KVCacheModel.scripts = {"draft": {1: support._one_hot(2)}}
    decoder.adaptive_tridecoding(torch.tensor([[3]]))
    rows = _rows(fit)
    assert [r["stage"] for r in rows] == ["little"] * 3 + ["draft"] * 3
    assert [r["proposer"] for r in rows] == ["little"] * 3 + ["draft"] * 3
    assert [r["verifier"] for r in rows] == ["draft"] * 3 + ["target"] * 3
    assert all(r["temperature"] == 0 for r in rows)
    assert [r["position"] for r in rows] == [0, 1, 2] * 2
    assert [r["margin"] for r in rows] == [10, 11, 12, 20, 21, 22]
    assert [r["entropy"] for r in rows] == [10.5, 11.5, 12.5, 20.5, 21.5, 22.5]
    assert [r["accepted"] for r in rows] == [1, 0, None, None, None, None]
    assert all(r["reached"] is (r["accepted"] is not None) for r in rows)
    main = _rows(calib)
    assert len(main) == 3
    assert all(r["accepted"] is None and not r["reached"] for r in main)
    assert all(r["ratio"] == 1.0 for r in main)  # not observed acceptances


def test_fit_prompt_hash_stable_across_rounds_and_zero_extension(
    decoder, monkeypatch, tmp_path
):
    fit = tmp_path / "fit.jsonl"
    monkeypatch.setenv("ARP_FIT_TRACE", str(fit))
    decoder.args.max_tokens = 6
    decoder.args.gamma1 = 0
    decoder.adaptive_tridecoding(torch.tensor([[3, 0]], dtype=torch.int32))
    rows = _rows(fit)
    assert len(rows) == 2
    assert [r["accepted"] for r in rows] == [1, 1]
    assert {r["stage"] for r in rows} == {"little"}
    assert {r["prompt_id"] for r in rows} == {
        hashlib.sha256(struct.pack("<qq", 3, 0)).hexdigest()
    }


def test_delayed_scores_pair_with_previous_token_only(decoder, monkeypatch, tmp_path):
    fit, calib = tmp_path / "fit.jsonl", tmp_path / "calib.jsonl"
    monkeypatch.setenv("ARP_FIT_TRACE", str(fit))
    monkeypatch.setenv("ARP_CALIB_TRACE", str(calib))
    decoder.draft_target_adapter.delayed = True
    runtime.KVCacheModel.scripts = {
        "draft": {2: support._one_hot(2), 3: support._one_hot(3)},
        "target": {2: support._one_hot(2)},
    }
    decoder.adaptive_tridecoding(torch.tensor([[0]]))
    main = _rows(calib)
    assert [(r["tok"], r["arp"], r["accepted"]) for r in main] == [
        (2, 0.21, 1),
        (3, 0.22, 0),
    ]
    features = [r for r in _rows(fit) if r["stage"] == "draft"]
    assert [r["arp"] for r in features] == [0.21, 0.22, None]
    assert [r["accepted"] for r in features] == [1, 0, None]


def test_fit_skipped_inner_verification_has_no_label(decoder, monkeypatch, tmp_path):
    path = tmp_path / "fit.jsonl"
    monkeypatch.setenv("ARP_FIT_TRACE", str(path))
    monkeypatch.setattr(
        runtime.KVCacheModel, "logits_history", property(lambda c: c.prob_history.log())
    )
    monkeypatch.setattr(
        "src.baselines.cee.CUHLM.calculate_uncertainty", lambda *a, **kw: 0.0
    )
    decoder.cee_sd_opportunistic(torch.tensor([[0]]))
    little, *draft = _rows(path)
    assert little["stage"] == "little"
    assert little["accepted"] is None and not little["reached"]
    assert [row["accepted"] for row in draft] == [1, 1, 1]
    assert [row["candidate_offset"] for row in draft] == [1, 1, 1]


def test_fitted_stopping_changes_rounds_not_verified_greedy_tokens(
    decoder, monkeypatch, tmp_path
):
    # Feed raw finite logits to the real adapter. The unused neural head is on
    # meta to satisfy the non-CPU placement guard; a call to it would fail.
    monkeypatch.setattr(
        runtime.KVCacheModel, "logits_history", property(lambda c: 3 * c.prob_history)
    )
    runtime.KVCacheModel.scripts = {
        "draft": {1: support._one_hot(2)},
        "target": {1: support._one_hot(3), 6: support._one_hot(2)},
    }
    decoder.args.max_tokens = 13
    decoder.args.gamma2 = 3
    expected = [[0, 1, 3, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1]]
    prompt = torch.tensor([[0]])
    rounds = []
    for bias in (-10, 10):
        trace = tmp_path / f"{bias}.jsonl"
        monkeypatch.setenv("ARP_FIT_TRACE", str(trace))
        for name in ("small_draft_adapter", "draft_target_adapter"):
            adapter = DecodingAdapter(
                torch.nn.Linear(1, 2, device="meta"),
                0.5,
                predictor=GreedyPredictor(bias, 1, -1),
            )
            setattr(decoder, name, adapter)
        output, metrics = decoder.adaptive_tridecoding(prompt, transfer_top_k=0)
        assert output.tolist() == expected
        rows = _rows(trace)
        assert all(r["margin"] == 3 and r["entropy"] > 0 for r in rows)
        # For short blocks the mismatches are in the forwarded window, not
        # at either head's own positions. Long blocks reach both rejections.
        rejected = {r["stage"] for r in rows if r["accepted"] == 0}
        assert rejected == ({"little", "draft"} if bias > 0 else set())
        rounds.append(metrics["target_forward_times"])
    assert rounds[0] > rounds[1]


def test_fit_and_calibration_cannot_share_a_file(decoder, monkeypatch, tmp_path):
    path = tmp_path / "combined.jsonl"
    monkeypatch.setenv("ARP_CALIB_TRACE", str(path))
    monkeypatch.setenv("ARP_FIT_TRACE", str(path))
    with pytest.raises(ValueError, match="separate files"):
        decoder.adaptive_tridecoding(torch.tensor([[0]]))
    assert not path.exists()


def test_fit_refuses_sampling_before_decoding(decoder, monkeypatch, tmp_path):
    path = tmp_path / "fit.jsonl"
    monkeypatch.setenv("ARP_FIT_TRACE", str(path))
    decoder.args.temp = 0.7
    with pytest.raises(ValueError, match="ARP_FIT_TRACE.*greedy"):
        decoder.adaptive_tridecoding(torch.tensor([[0]]))
    assert not path.exists()
    assert not runtime.KVCacheModel.instances
