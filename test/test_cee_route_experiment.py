"""Guard the single-device, fixed-policy GPU measurement harness on CPU."""

from types import SimpleNamespace

import pytest
import torch

from tools import cee_route_experiment as runner


def test_static_settings(tmp_path):
    args, _ = runner.arguments(tmp_path)
    assert args.eval_mode == "tridecoding" and not args.use_rl_adapter
    assert not args.disable_eos_stop and args.disable_rl_update
    assert args.temp == 0 and args.transfer_top_k == 32
    assert args.gamma1 == args.gamma2 == 5
    assert args.max_tokens == 128 and args.probe_cache_max_length == 608
    assert args.model_dtype == "bf16" and args.use_cuda_graph
    assert args.edge_cloud_bandwidth == args.cloud_end_bandwidth == 20
    assert args.comm_round_trip_mode == "per_round" and args.use_stochastic_comm
    assert args.ntt_ms_edge_cloud == 50 and args.batch_delay == 0.05


def test_first_commit_timer_and_verifier_are_not_end_of_request(monkeypatch):
    events = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            events.append(self)

        def elapsed_time(self, end):
            return 20 * (events.index(end) - events.index(self))

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    x = torch.tensor([[5, 2, 7]])
    output = torch.tensor([[5, 2, 7, 4, 2]])
    caches = {
        k: SimpleNamespace(current_length=0) for k in ("target", "little", "draft")
    }

    def acquire(attr, graph, k, *, cache_kwargs):
        assert graph["verify_graph_sizes"] == [4, 8, 16] and k == 32
        assert cache_kwargs["max_length"] == 608
        return caches

    def generate(decoder, x, caches, route, *, window, on_first):
        assert window == 5 and route == "end_cloud"
        on_first()
        caches["target"].current_length = 4
        caches["target"].logits_history = torch.eye(8)[torch.tensor([[7, 7, 4, 2]])]
        return output, [{"committed": 1}] * 2

    monkeypatch.setattr(runner, "decode_route", generate)
    decoder = SimpleNamespace(
        args=SimpleNamespace(use_cuda_graph=True, max_tokens=128),
        _acquire_three_layer_caches=acquire,
    )
    r = runner.measure(decoder, x, "end_cloud")
    assert r["gen_ids"] == r["argmax"] == [4, 2]
    assert r["computation_time"] == 0.04 and r["first_compute_s"] == 0.02
    with pytest.raises(RuntimeError, match="Nonempty"):
        runner.measure(decoder, x, "end_cloud")
    caches["target"].current_length = 0
    output[0, -1] = 3
    with pytest.raises(RuntimeError, match="verifier"):
        runner.measure(decoder, x, "end_cloud")


def test_native_warmup_checks_both_verdict_counts_and_ids():
    x = torch.tensor([[1, 2]])
    seq = torch.tensor([[1, 2, 3, 4]])
    metrics = dict(
        target_forward_times=1,
        little_generated_tokens=5,
        little_accepted_tokens=3,
        draft_generated_tokens=9,
        draft_accepted_tokens=1,
        edge_cloud_data_bytes=350,
        edge_end_data_bytes=300,
    )
    decoder = SimpleNamespace(tridecoding=lambda *a, **kw: (seq, metrics))
    row = dict(
        gen_ids=[3, 4],
        rounds=[
            dict(inner=5, inner_accepted=3, outer=9, outer_accepted=1, committed=2)
        ],
    )
    assert runner.check_native(decoder, x, row)["native_edge_cloud_bytes"] == 350
    metrics["draft_accepted_tokens"] = 2
    with pytest.raises(RuntimeError, match="counts"):
        runner.check_native(decoder, x, row)
    seq[0, -1] = 1
    with pytest.raises(RuntimeError, match="diverged"):
        runner.check_native(decoder, x, row)
