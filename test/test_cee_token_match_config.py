"""Opt-in protocol, reproducible sampler metadata and graph-cache isolation."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from eval.utils import ExpPrint
from src import utils
from src.baselines import runtime
from src.metrics import get_empty_metrics


@pytest.fixture
def parse(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils, "model_zoo", lambda args: None)
    monkeypatch.delenv("ARP_FIT_TRACE", raising=False)

    def run(*options, mode="cee_sd"):
        argv = [
            "prog", "--eval_mode", mode, "--exp_name", "match",
            "--little_model", "Qwen/Qwen1.5-0.5B-Chat",
            "--draft_model", "Qwen/Qwen1.5-1.8B-Chat",
            "--target_model", "Qwen/Qwen1.5-7B-Chat",
            "--protocol", "honest", *options,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        return utils.parse_arguments()

    return run


def test_rejection_stays_default(parse):
    args = parse("--temp", "0.7")
    result = ExpPrint(args).get_save_dict(get_empty_metrics())
    assert result["cee_verification"] == "rejection"
    assert result["comm_accounting"] == "honest"
    assert result["charge_residual_payload"] is True


@pytest.mark.parametrize("mode", ["cee_sd", "adaptive_tridecoding", "tridecoding", "cee_sd_no_arp"])
def test_sampling_metadata_does_not_claim_probability_billing(parse, mode, capsys):
    args = parse(
        "--cee_verification", "token_match", "--temp", "0.7", "--top_p", "0.95",
        "--top_k", "3", "--transfer_top_k", "1", "--arp_predictor", "head", mode=mode,
    )
    runtime._validate_arp_options(args)
    assert "token_match" in capsys.readouterr().out
    result = ExpPrint(args).get_save_dict(get_empty_metrics())
    assert result["cee_verification"] == result["comm_accounting"] == "token_match"
    assert result["comm_round_trip_mode"] == "per_round"
    assert result["charge_residual_payload"] is False
    assert (result["temp"], result["top_k"], result["top_p"]) == (0.7, 3, 0.95)


def test_switching_verifier_does_not_overwrite_existing_agents(parse):
    args = parse("--cee_verification", "token_match", "--use_rl_adapter", "--temp", "0.7")
    with pytest.raises(ValueError, match="disable_rl_update"):
        runtime._validate_arp_options(args)
    args.disable_rl_update = True
    runtime._validate_arp_options(args)


def test_greedy_fit_cannot_be_applied_to_stochastic_matches(parse):
    args = parse(
        "--cee_verification", "token_match", "--temp", "0.7",
        "--arp_predictor", str(Path(__file__).resolve().parents[1] / "configs/arp/qwen15-greedy-v2.json"),
    )
    with pytest.raises(ValueError, match="temp 0"):
        runtime._validate_arp_options(args)


@pytest.mark.parametrize("options", [
    ("--temp", "-1"), ("--temp", "nan"), ("--temp", "inf"),
    ("--top_k", "-1"), ("--top_p", "1.1"), ("--prob_payload_bits", "8"),
    ("--force_full_vocab_transfer",), ("--transfer_top_k_cap", "1"),
    ("--rl_force_topk", "1"), ("--eval_mode", "cee_sd_opportunistic"),
    ("--eval_mode", "target_only"),
])
def test_incompatible_options_fail_before_model_load(parse, options):
    with pytest.raises(SystemExit) as exc:
        parse("--cee_verification", "token_match", *options, mode="adaptive_tridecoding")
    assert exc.value.code == 2


def test_target_filters_participate_in_graph_cache_identity(monkeypatch):
    class Cache:
        def __init__(self, model, temperature, top_k, top_p, **kwargs):
            self.filters = (top_k, top_p)

        def reset_for_new_sample(self):
            pass

    monkeypatch.setattr(runtime, "KVCacheModel", Cache)
    holder = SimpleNamespace(
        args=SimpleNamespace(temp=0.7, top_p=0.95), vocab_size=8,
        little_model=torch.nn.Linear(8, 8), draft_model=torch.nn.Linear(8, 8),
        target_model=torch.nn.Linear(8, 8),
    )

    def acquire(*options):
        return runtime._acquire_three_layer_caches(
            holder, "_three", {"use_cuda_graph": True}, 3, target_sampling=options,
        )

    old = acquire(0, 0)
    assert old["target"].filters == (0, 0)
    new = acquire(3, 0.95)
    assert old is not new and new is acquire(3, 0.95)
    assert all(cache.filters == (3, 0.95) for cache in new.values())
    assert new is not acquire(3, 0.9)
