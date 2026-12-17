"""Finite CPU law at the public CEE-SD and target-only entries, with real KV."""

from collections import Counter
from itertools import chain, product, repeat
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import test_adaptive_tridecoding_rounds as support


@torch.no_grad()
def _model(rows):
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=4,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            output_hidden_states=True,
        )
    ).eval()
    # Fit just the readout on three uncached contexts: [0], [0,1], [0,2].
    # Attention and all incremental/rollback paths remain real.
    h = model.model(torch.tensor([[0, 1], [0, 2]]), use_cache=False).last_hidden_state
    contexts = torch.stack((h[0, 0], h[0, 1], h[1, 1]))
    logits = 0.5 * torch.tensor(rows).log()
    model.lm_head.weight.copy_((torch.linalg.pinv(contexts) @ logits).T)
    return model


@pytest.fixture
def decoder(monkeypatch):
    for name in ("CACHE_CHECK_TRACE", "ARP_CALIB_TRACE", "TOPK_TRACE", "COMM_TRACE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "Event", support._FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runtime = object.__new__(support._TestBaselines)
    runtime.args = SimpleNamespace(
        cee_verification="token_match",
        max_tokens=2,
        gamma1=1,
        gamma2=1,
        temp=0.5,
        top_k=3,
        top_p=0.8,
        transfer_top_k=1,
        disable_eos_stop=True,
        edge_cloud_bandwidth=10,
        edge_end_bandwidth=10,
        cloud_end_bandwidth=10,
        batch_delay=0.0,
        disable_rl_update=True,
        use_cuda_graph=False,
    )
    runtime.rl_adapter = runtime.little_rl_adapter = None
    runtime.vocab_size = 4
    # At T=.5, k=3 leaves weights 6:3:2. Nucleus .8 retains 6:3 since
    # 9/11 > .8; without k, 9/12 < .8. Wire k=1 would make every row greedy.
    a, b, c = (1, 6, 3, 2), (1, 3, 6, 2), (6, 1, 2, 3)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(831)
        runtime.little_model = _model([a, c, c])
        runtime.draft_model = _model([b, b, b])
        runtime.target_model = _model([a, b, a])
        yield runtime


def test_zero_temperature_matches_target_argmax_after_rollback(decoder):
    decoder.args.temp = 0.0
    prompt = torch.tensor([[0]])
    reference, _ = decoder.target_only(prompt)
    output, metrics = decoder.tridecoding(prompt, transfer_top_k=1)
    assert output.tolist() == reference.tolist() == [[0, 1, 2]]
    assert metrics["little_accepted_tokens"] == 0
    assert metrics["target_forward_times"] == 2  # Little 1 → Draft 2 → Target 1


def test_native_sampling_can_disagree_even_with_identical_models(decoder):
    # The grid below supplies independent randomness; this checks the real CPU
    # sampler does not replay the proposer's draw at either verifier.
    decoder.little_model = decoder.draft_model = decoder.target_model
    prompt = torch.tensor([[0]])
    runs = [decoder.tridecoding(prompt, transfer_top_k=1) for _ in range(32)]
    assert len({tuple(output[0, 1:].tolist()) for output, _ in runs}) > 1
    assert any(
        m["little_accepted_tokens"] < m["little_generated_tokens"] for _, m in runs
    )
    assert any(m["target_forward_times"] == 2 for _, m in runs)


def _grid(n):
    # Every relevant sorted CDF has one cut at 2/3. Probe closely on either
    # side, weighting the two intervals 2:1 (32 runs instead of 243).
    for cell in product((0.666, 0.667), repeat=n):
        yield cell, 2 ** cell.count(0.666)


def test_filtered_joint_law_and_independent_matches(decoder, monkeypatch):
    little = decoder.little_model
    draft = decoder.draft_model
    target = decoder.target_model
    active = None

    def mark(model, inputs):
        nonlocal active
        active = model

    def categorical(weights, num_samples=1, **kwargs):
        assert num_samples == 1
        u = weights.new_tensor([next(tape[active]) for _ in weights]).unsqueeze(1)
        probs, ids = weights.sort(dim=-1, descending=True)
        return ids.gather(-1, (probs.cumsum(-1) < u).sum(-1, keepdim=True))

    for model in (little, draft, target):
        model.register_forward_pre_hook(mark)
    monkeypatch.setattr(torch, "multinomial", categorical)
    prompt = torch.tensor([[0]])
    reference = Counter()
    for cell, mass in _grid(2):
        tape = {target: iter(cell)}
        output, _ = decoder.target_only(prompt)
        reference[tuple(output[0, 1:].tolist())] += mass
    assert reference == {(1, 1): 2, (1, 2): 4, (2, 1): 2, (2, 2): 1}

    sequences, matches, both = Counter(), Counter(), Counter()
    for (l1, d1, d2, t1, t2), mass in _grid(5):
        # A discarded speculative row and its replacement can share coordinate
        # 2: only one can influence the first two tokens. Allow batched draws.
        tape = {
            little: repeat(l1),
            draft: chain([d1], repeat(d2)),
            target: chain([t1], repeat(t2)),
        }
        output, metrics = decoder.tridecoding(prompt, transfer_top_k=1)
        pair = tuple(output[0, 1:].tolist())
        sequences[pair] += mass
        # A second round iff D1 != T1. Little cannot match on that round
        # (support {0,3} vs {1,2}), so its total counts only L1 == D1.
        inner = metrics["little_accepted_tokens"]
        outer = metrics["target_forward_times"] == 1
        matches[inner, outer] += mass
        if outer and metrics["draft_accepted_tokens"] >= 2:
            both[pair[0], inner] += mass

    assert sequences == {pair: 27 * count for pair, count in reference.items()}
    # Independent L1,D1,T1 have P(id=1) = 2/3, 1/3, 2/3 respectively.
    assert matches == {(0, False): 81, (0, True): 54, (1, False): 54, (1, True): 54}
    # D2 is a fresh extension on inner mismatch, a bonus on match. Given
    # D1=T1=1 (or 2), D2 matches T2 with probability 5/9 (or 4/9).
    assert both == {(1, 0): 10, (1, 1): 20, (2, 0): 16, (2, 1): 8}
