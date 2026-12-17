"""Exact fixed-k and joint-action training debits with the real WAN simulator."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import test_adaptive_tridecoding_policies as support
import torch

from eval.runner import EvaluationRun
from src.baselines import runtime
from src.communication import CommunicationSimulator
from src.rl_adapter import RLNetworkAdapter
from tools.arp_rl_experiment import FixedTransfer, arguments, audit_actions
from tools.cee_credit import RoundCredit

both_grids = pytest.mark.parametrize(
    "train_args,joint",
    [({}, False), ({"legacy_joint": True}, True)],
    indirect=["train_args"],
    ids=["fixed_k", "legacy_joint"],
)


@pytest.fixture
def train_args(tmp_path, monkeypatch, request):
    monkeypatch.setattr(
        runtime, "RLNetworkAdapter", partial(RLNetworkAdapter, device="cpu")
    )
    args, _ = arguments("train", tmp_path / "train", **getattr(request, "param", {}))
    return args


@pytest.fixture
def agents(train_args):
    train_args.rl_byte_price = 1.25
    return runtime._build_rl_adapters(train_args)


def network():
    sim = CommunicationSimulator(
        20,
        563,
        20,
        ntt_ms_edge_cloud=50,
        ntt_ms_edge_end=0.317,
        min_bandwidth_mbps=2,
        use_stochastic=True,
        bw_model="fluid",
    )
    sim.coalesce_rounds = True
    sim.trace_data = [2, 8, 20]
    sim.simulate_transfer(80, "edge_end")
    return sim


def send(sim, i, base, reply, little):
    sim.set_round(i)
    sim.simulate_transfer(little - 12, "edge_end")
    sim.simulate_transfer(base - 12, "edge_cloud")
    sim.simulate_transfer(12 + reply, "edge_cloud")
    sim.simulate_transfer(12, "edge_end")


def cpu_decoder(train_args, monkeypatch, script):
    class Cache(support._RecordingPolicyCache):
        instances = []
        scripts = script

    monkeypatch.setattr(runtime, "KVCacheModel", Cache)
    monkeypatch.setattr(torch.cuda, "Event", support.rounds._FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    d = object.__new__(support.rounds._TestBaselines)
    d.args = train_args
    d.args.use_cuda_graph = False
    d.args.gamma1 = d.args.gamma2 = 2
    d.tokenizer = SimpleNamespace(eos_token_id=2)
    d.vocab_size = support.rounds.VOCAB_SIZE
    d.accelerator = SimpleNamespace(is_main_process=True, device=torch.device("cpu"))
    for role in ("little", "draft", "target"):
        setattr(
            d, f"{role}_model", SimpleNamespace(kind=role, device=torch.device("cpu"))
        )
    d.small_draft_adapter = support._RecordingARPHead("little", 0.6)
    d.draft_target_adapter = support._RecordingARPHead("draft", 0.7)
    d.rl_adapter, d.little_rl_adapter = runtime._build_rl_adapters(d.args)
    return d


@both_grids
@pytest.mark.parametrize(
    "stop,expected_little", [("budget", 3), ("eos", 3), ("correction", 2)]
)
def test_training_decoder_settles_only_retained_output(
    train_args, monkeypatch, stop, expected_little, joint
):
    # First round delivers 2 Little + 1 Draft bonus + 2 Draft + 1 Target.
    # Second round retains only one token, but pays for both full windows.
    roles = ("little", "draft", "target")
    emit_eos = {"budget": (), "eos": roles, "correction": ("target",)}[stop]
    script = {role: {6: (0, 0, 1, 0)} for role in emit_eos}
    d = cpu_decoder(train_args, monkeypatch, script)
    d.args.max_tokens = 7 if stop == "budget" else 32
    agents = d.rl_adapter, d.little_rl_adapter
    credit = RoundCredit(*agents)
    run = EvaluationRun(d, None, None)
    output, metrics, _ = run.generate(torch.tensor([[0]]), _round_credit=credit)
    assert output.tolist() == [[0] + [1] * 6 + [2 if emit_eos else 1]]
    assert credit.totals["committed_tokens"] == metrics["generated_tokens"] == 7
    assert credit.totals["little_committed_tokens"] == expected_little
    assert credit.totals["main_compute_s"] == pytest.approx(2 * 0.0529478842)
    assert credit.totals["main_comm_s"] == pytest.approx(metrics["communication_time"])
    assert (credit.totals["reply_k_bytes"] > 0) == (stop == "correction")
    assert [len(p.agent.memory) for p in agents] == [2 if joint else 1, 1]
    if not joint:
        for p in agents:
            assert p.agent.memory[0][2] == p.last_reward_components["reward"]


@pytest.mark.parametrize(
    "train_args,override",
    [({}, None), *[({"legacy_joint": True}, k) for k in (1, 32, 128)]],
    indirect=["train_args"],
)
def test_frozen_k_bills_first_and_last_rejection(train_args, monkeypatch, override):
    # A vocabulary larger than the entire joint grid avoids the full-row branch.
    monkeypatch.setattr(support.rounds, "VOCAB_SIZE", 2048)
    reject = support.rounds._one_hot(3)
    d = cpu_decoder(train_args, monkeypatch, {"target": {0: reject, 1: reject}})
    d.args.max_tokens = 2
    d.args.disable_rl_update = True
    d.rl_adapter.frozen = d.little_rl_adapter.frozen = True
    if override is not None:
        d.args.transfer_top_k = override
        d.rl_adapter = FixedTransfer(d.rl_adapter, override)
    k = override or 1
    run = EvaluationRun(d, None, None)
    for start in (0, 2):  # warmup and another request, both starting with k
        output, metrics, _ = run.generate(torch.tensor([[0]]), record=start > 0)
        assert output.tolist() == [[0, 3, 3]]
        assert metrics["target_forward_times"] == 2
        # FP32 scripted rows: 1 prompt, 3 forwarded and 5 verified per round;
        # WAN rejections carry 4*k indices + 4 tail + 6 metadata + 4*k values.
        base = 8 + 2 * (3 * 8 + 5 * 12 + 12)
        assert metrics["edge_cloud_data_bytes"] == base + 2 * (8 * k + 10)
        assert audit_actions(d.rl_adapter, "main", start, 2)["topk"] == [k, k]


@both_grids
@torch.no_grad()
def test_only_delivered_tokens_pay_but_every_forward_and_reply_costs(agents, joint):
    main, little = agents
    credit = RoundCredit(*agents)
    sim = network()
    tail_bytes = 64 if joint else 4
    # R2 rejects the first forwarded token, yet the Target correction advances
    # output by one. R3 accepts six proposals but only two fit before EOS/limit.
    for i, (accepted, committed, reply) in enumerate(
        [(6, 7, 0), (0, 1, tail_bytes), (6, 2, 0)], 1
    ):
        for p in agents:
            p.select_config(20, 50, [0.7], i, "gsm8k")
        send(sim, i, 256, reply, 200)
        credit.settle(sim, 3, 3, 2, accepted, reply, 0.05, committed=committed)
    credit.learn()
    # 3 Orin steps, one 4090 verify, two 4090 steps and one A800 verify.
    assert credit.totals["main_compute_s"] == pytest.approx(3 * 0.0634385033)
    assert credit.totals["little_compute_s"] == pytest.approx(3 * 0.0377397595)
    assert credit.totals["committed_tokens"] == 10
    assert credit.totals["little_committed_tokens"] == 5
    assert credit.totals["reply_k_bytes"] == tail_bytes
    assert credit.totals["reply_k_tx_s"] == pytest.approx(tail_bytes / 250000)
    # R2's reply is part of R1's threshold reward unless R2 chose its k.
    lan = 0.000317 + 200 * 8 / 563e6 + 1.25 * 200 / 1e6
    base = 33 * (0.0634385033 + lan + 0.1 + 256 / 250000 + 1.25 * 256 / 1e6)
    tail = 33 * tail_bytes * (1 / 250000 + 1.25 / 1e6)
    local = 33 * (0.0377397595 + lan)
    expected = [1 - base, 2 - base - tail, 0] if joint else [1 - base - tail, 2 - base]
    assert [t[2] for t in main.agent.memory] == pytest.approx(expected)
    assert [t[2] for t in little.agent.memory] == pytest.approx([-local, 2 - local])


@pytest.mark.parametrize("train_args", [{"credit": "full_mixed"}], indirect=True)
@pytest.mark.parametrize("last_reply", [0, 512])
@torch.no_grad()
def test_reply_belongs_to_current_k_and_next_proposal_to_previous_k(agents, last_reply):
    main, little = agents
    credit = RoundCredit(*agents, mode="full_mixed")
    sim, original = network(), network()
    # The first 1 KiB reply straddles the 200 ms trace boundary. It drains
    # 500 B at 2 Mbps then 524 B at 8 Mbps. The remaining rounds use 8 Mbps.
    replies = [1024, 0, last_reply]
    tails = [500 / 250000 + 524 / 1000000, 0, last_reply / 1000000]
    main_rewards, little_rewards, main_actions, little_actions = [], [], [], []
    for i, (base, reply, local, tail) in enumerate(
        zip([49500, 512, 311], replies, [100, 211, 190], tails, strict=True), 1
    ):
        for p, actions in ((main, main_actions), (little, little_actions)):
            p.select_config(20, 50, [0.7], i, "gsm8k")
            actions.append(p.last_action)
        for s in (sim, original):
            send(s, i, base, reply, local)
        credit.settle(sim, 2, 1, 3, i, reply, 0.05)
        # compute/queue counts are unchanged. The local objective has no WAN,
        # no Target queue and no price for the unused Little k action.
        lan_bytes = local + 80 * (i == 1)
        lan_s = lan_bytes * 8 / 563e6 + 0.000317 * (1 + (i == 1))
        base_s = base / (250000 if i == 1 else 1000000)
        little_rewards.append(1 - 33 * (2 * 0.0055 + lan_s + 1.25 * lan_bytes / 1e6))
        main_rewards.append(
            i
            - 33
            * (
                2 * 0.0055
                + 3 * 0.0061
                + 0.0296
                + 0.05
                + 0.05
                + base_s
                + tail
                + lan_s
                + 1.25 * (lan_bytes + base + reply) / 1e6
            )
        )
        assert credit.outer[-1].reward == pytest.approx(main_rewards[-1])
        assert credit.inner[-1].reward == pytest.approx(little_rewards[-1])
    original.flush_round()
    assert original.stats == sim.stats
    assert original._trace_time_s == sim._trace_time_s
    assert credit.totals == pytest.approx(
        dict(
            main_bytes=sim.edge_end_data + sim.edge_cloud_data,
            main_comm_s=sim.edge_end_comm_time + sim.edge_cloud_comm_time,
            little_bytes=sim.edge_end_data,
            little_comm_s=sim.edge_end_comm_time,
            reply_k_bytes=sum(replies),
            reply_k_tx_s=sum(tails),
        )
    )
    assert not main.agent.memory and not little.agent.memory
    credit.learn()
    for p in (main, little):
        p.save()
        assert p.last_state_seq is p.last_action is p.last_reward is None
    costs = [33 * (t + 1.25 * q / 1e6) for t, q in zip(tails, replies, strict=True)]
    mem = main.agent.memory
    assert [m[1] for m in mem] == main_actions
    assert [m[2] for m in mem] == pytest.approx(
        [main_rewards[1] - costs[0], main_rewards[2] + costs[2], -costs[2]]
    )
    assert [m[4] for m in mem] == [False, False, True]
    assert np.array_equal(mem[1][3], mem[2][0])
    assert np.array_equal(mem[-1][3], mem[-1][0])
    assert sum(m[2] for m in mem) + main_rewards[0] + costs[0] == pytest.approx(
        sum(main_rewards)
    )
    assert [m[1] for m in little.agent.memory] == little_actions[:-1]
    assert [m[2] for m in little.agent.memory] == pytest.approx(little_rewards[1:])
    assert [m[4] for m in little.agent.memory] == [False, True]
    with pytest.raises(RuntimeError, match="episode"):
        credit.learn()


@both_grids
@torch.no_grad()
def test_single_round_trains_only_a_joint_k_action(agents, joint):
    for reply in (0, 64 if joint else 4):
        credit = RoundCredit(*agents)
        for p in agents:
            p.select_config(20, 50, [0.8], 1.0, "gsm8k")
        sim = network()
        send(sim, 1, 256, reply, 200)
        credit.settle(sim, 1, 0, 1, 0, reply, 0.05, committed=1)
        credit.learn()
        for p in agents:
            p.save()
            assert p.last_state_seq is p.last_action is p.last_reward is None
    assert not agents[1].agent.memory
    mem = agents[0].agent.memory
    expected = [0, -33 * 64 * (1 / 250000 + 1.25 / 1e6)] if joint else []
    assert [m[2] for m in mem] == pytest.approx(expected)
    assert all(m[4] for m in mem)


@both_grids
@torch.no_grad()
def test_cross_batch_boundary_and_save_once(agents, joint):
    main, little = agents
    reply = 64 if joint else 4
    for total in (22, 30):
        credit = RoundCredit(main, little)
        sim = network()
        for i in range(1, total + 1):
            for p in agents:
                p.select_config(20, 50, [0.6], 1.0, "gsm8k", training=True)
            send(sim, i, 256, reply, 200)
            credit.settle(sim, 2, 1, 2, 1, reply, 0.05, committed=2)
        assert all(p.agent.update_count == 0 for p in agents)
        credit.learn()
        for p in agents:
            p.save()
    assert [p.agent.update_count for p in agents] == [21 if joint else 19, 19]
    assert [len(p.agent.memory) for p in agents] == [52 if joint else 50, 50]
    main_terminals = [22, 52] if joint else [21, 50]
    for p, terminals in ((main, main_terminals), (little, [21, 50])):
        assert [i for i, row in enumerate(p.agent.memory, 1) if row[4]] == terminals
        saved = torch.load(p.model_path, map_location="cpu", weights_only=True)
        assert saved["update_count"] == p.agent.update_count


def test_rejects_invalid_policy_or_transfer_mode(agents):
    sim = network()
    sim.coalesce_rounds = False
    with pytest.raises(ValueError, match="pending"):
        RoundCredit(*agents).settle(sim, 1, 0, 1, 0, 0, 0.05, committed=1)
    agents[0].frozen = True
    with pytest.raises(ValueError, match="trainable"):
        RoundCredit(*agents)
