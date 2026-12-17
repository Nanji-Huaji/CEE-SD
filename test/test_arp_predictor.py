"""CPU tests of fitted acceptance, independent of real model artifacts."""

import hashlib
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import src.adapter as adapter_module
from src.adapter import DecodingAdapter, policy_probabilities, predict_from_cache
from src.arp_predictor import FORMAT, GreedyPredictor, token_features
from src.baselines import runtime
from src.baselines.adaptive import AdaptiveDecodingMixin
from src.baselines.operations import SharedOperations
from src.model_gpu import KVCacheModel


@pytest.fixture(autouse=True)
def no_calibration(monkeypatch):
    monkeypatch.delenv("ARP_FIT_TRACE", raising=False)
    monkeypatch.setattr(adapter_module, "_CALIB_MAP_PATH", None)
    monkeypatch.setattr(adapter_module, "_CALIB_GRID", None)


def head():
    layer = torch.nn.Linear(1, 2)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor([0.0, math.log(3)]))
    return layer


class Cache:
    hidden_states = (torch.ones(1, 2, 1),)
    logits_history = torch.tensor([[[20.0, 0.0, 0.0], [2.0, 2.0, 1.0]]])
    prob_history = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])

    def forward_context(self, x):
        return self.prob_history[:, -1]


def test_entropy_reuses_final_real_row_not_prefill_average():
    cache = object.__new__(KVCacheModel)
    cache._current_seq_len = 2
    cache._logits_buffer = torch.cat((Cache.logits_history, torch.zeros(1, 2, 3)), 1)
    mean = cache._compute_entropy_tensor(cache.logits_history)
    gap, entropy = token_features(cache.logits_history)
    assert gap == 0 and entropy > 1 and mean < entropy
    assert token_features(cache.logits_history, cache.last_token_entropy_t) == (
        gap,
        entropy,
    )
    cache._past_key_values = None
    cache.rollback(1)
    assert cache.last_token_entropy_t is None


def test_prefill_entropy_bounds_workspace_and_keeps_both_statistics(monkeypatch):
    # Last block is shorter: averaging the block means would bias the RL feature.
    x = torch.randn(1, 137, 257, generator=torch.Generator().manual_seed(1234))
    x = x.to(torch.bfloat16)
    x[:, -1, 0] = 40
    logp = torch.log_softmax(x.float(), dim=-1)
    expected = -(logp.exp() * logp).sum(-1)
    original = torch.log_softmax
    sizes = []

    def checked(logits, dim):
        sizes.append(logits.shape[1])
        return original(logits, dim=dim)

    monkeypatch.setattr(torch, "log_softmax", checked)
    cache = object.__new__(KVCacheModel)
    mean = cache._compute_entropy_tensor(x)
    assert max(sizes) <= 64
    torch.testing.assert_close(mean, expected.mean(), rtol=0, atol=0)
    torch.testing.assert_close(
        cache.last_token_entropy_t, expected[0, -1], rtol=0, atol=0
    )


def test_frozen_policy_reads_head_once_but_stops_on_fitted_scores():
    original = head()
    called = Mock(return_value=None)
    original.register_forward_hook(called)
    a = DecodingAdapter(
        original, 0.5, predictor=GreedyPredictor(0, 1, 0), keep_head_feature=True
    )
    assert not predict_from_cache(a, Cache())  # 1-p == threshold
    assert predict_from_cache(a, Cache())  # 1-p^2 > threshold
    called.assert_not_called()
    assert a.step_acc_probs == [0.5, 0.5]
    assert policy_probabilities(a) == pytest.approx([0.75])
    called.assert_called_once()
    a.reset_step()
    assert policy_probabilities(a) == [] and not predict_from_cache(a, Cache())


def test_fit_trace_without_changing_head_decision(monkeypatch):
    monkeypatch.setenv("ARP_FIT_TRACE", "training.jsonl")
    a = DecodingAdapter(head(), 0.3)
    assert not predict_from_cache(a, Cache())
    assert a.step_features == [token_features(Cache.logits_history)]
    assert a.step_acc_probs == pytest.approx([0.75])
    a.reset_step()
    assert not a.step_features


def test_delayed_skips_prompt_in_each_block_but_keeps_policy_feature():
    a = DecodingAdapter(head(), 0.1, delayed=True, keep_head_feature=True)
    for _ in range(2):
        a.reset_step()
        assert not predict_from_cache(a, Cache())
        assert a.step_acc_probs == []
        assert policy_probabilities(a) == pytest.approx([0.75])
        assert predict_from_cache(a, Cache())
        assert a.step_acc_probs == pytest.approx([0.75])


def test_both_generation_loops_use_raw_logits_not_greedy_one_hot():
    adapter = DecodingAdapter(head(), 0.3, predictor=GreedyPredictor(0, 20, -1))
    prefix = torch.tensor([[0, 1]])
    x, *_ = SharedOperations()._generate_with_optional_rebuilt_proposal(
        Cache(), prefix, 3, None, adapter
    )
    assert x.tolist() == [[0, 1, 0]]
    assert adapter.step_acc_probs[0] < 0.3
    dual = AdaptiveDecodingMixin()
    dual.adapter = adapter
    dual.rl_adapter = None
    proposal, _ = dual._adaptive_decoding_propose(
        prefix=prefix,
        prefix_len=2,
        current_gamma=3,
        current_proposal_top_k=None,
        transfer_top_k=None,
        topk_cap=0,
        approx_model_cache=Cache(),
        comm_simulator=None,
        draft_device=torch.device("cpu"),
    )
    assert proposal.gamma == 1
    assert policy_probabilities(adapter) == adapter.step_acc_probs


def test_numerical_and_incompatible_inputs_fail_explicitly(monkeypatch):
    pred = GreedyPredictor(0, 1, -1)
    assert pred.probability(0, 5000) < 1e-100
    with pytest.raises(ValueError, match="Invalid ARP features"):
        token_features(torch.tensor([[[0, float("nan")]]]))
    with pytest.raises(ValueError, match="raw proposal logits"):
        DecodingAdapter(head(), 0.5, predictor=pred).predict(Cache.hidden_states)
    monkeypatch.setattr(adapter_module, "_CALIB_GRID", [0.0, 1.0])
    with pytest.raises(ValueError, match="ARP_CALIB_MAP"):
        DecodingAdapter(head(), 0.5, predictor=pred)


@pytest.fixture
def params(tmp_path, monkeypatch):
    path = tmp_path / "predictor.json"
    stages = {
        k: dict(proposer=p, verifier=v, bias=b, margin=1, entropy=-0.5)
        for k, p, v, b in [("little", "l", "d", 1), ("draft", "d", "t", -1)]
    }
    path.write_text(json.dumps(dict(format=FORMAT, temperature=0, stages=stages)))
    monkeypatch.setattr(runtime, "_load_acc_head", lambda *args: head())
    return SimpleNamespace(
        eval_mode="cee_sd",
        temp=0,
        arp_predictor=str(path),
        use_rl_adapter=True,
        disable_rl_update=True,
        small_draft_threshold=0.1,
        draft_target_threshold=0.2,
        little_model="l",
        draft_model="d",
        target_model="/local/weights",
        _model_provenance={"target": {"alias": "t"}},
        small_draft_acc_head_path="ld",
        draft_target_acc_head_path="dt",
        acc_head_path="dt",
    )


def test_runtime_stage_selection_and_provenance(params):
    resources = runtime._build_acc_head_resources(params)
    assert resources["small_draft_adapter"].predictor.bias == 1
    assert resources["draft_target_adapter"].predictor.bias == -1
    assert resources["draft_target_adapter"].keep_head_feature
    with open(params.arp_predictor, "rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    assert params._checkpoint_provenance["arp_predictor"]["sha256"] == digest
    params.eval_mode = "adaptive_decoding"
    params.rl_arp_summary = True
    a = runtime._build_acc_head_resources(params)["adapter"]
    assert a.predictor.bias == -1 and not a.keep_head_feature


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("draft_model", "different", "mismatched"),
        ("temp", 0.7, "temp 0"),
        ("eval_mode", "cee_dsd", "adaptive ARP"),
        ("disable_rl_update", False, "rl_output_dir"),
    ],
)
def test_incompatible_settings(params, key, value, message):
    setattr(params, key, value)
    with pytest.raises(ValueError, match=message):
        runtime._build_acc_head_resources(params)


def test_trace_cannot_train_the_policy_on_instrumented_timings(params, monkeypatch):
    params.arp_predictor = "head"
    params.disable_rl_update = False
    params.rl_output_dir = "dedicated"
    monkeypatch.setenv("ARP_FIT_TRACE", "training.jsonl")
    with pytest.raises(ValueError, match="disable_rl_update"):
        runtime._build_rl_adapters(params)
    params.disable_rl_update = True
    params.eval_mode = "adaptive_decoding"
    with pytest.raises(ValueError, match="two-stage"):
        runtime._build_rl_adapters(params)


def test_bad_weights_and_summary_without_fitted_model(params):
    with open(params.arp_predictor) as stream:
        spec = json.load(stream)
    spec["stages"]["draft"]["margin"] = float("nan")
    with pytest.raises(ValueError, match="coefficients"):
        GreedyPredictor.for_stage(spec, params, "draft")
    params.arp_predictor = "head"
    params.rl_arp_summary = True
    with pytest.raises(ValueError, match="rl_arp_summary"):
        runtime._build_rl_adapters(params)
