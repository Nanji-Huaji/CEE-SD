"""Race sampler marginals, absolute positions, and the public CEE rollback path."""

import pytest
import torch

from src.baselines.cee import _TokenMatch
from src.shared_match import SharedRace
from test_cee_token_match_law import decoder  # noqa: F401


def test_race_is_regenerable_independent_of_lookahead_and_page_eviction():
    rows = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).repeat(16384, 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(847367)
        race = SharedRace(117)
        ids = race.sample(rows, 117).squeeze(1)
        assert len(next(iter(race.pages.values()))) <= 2
        assert torch.equal(ids[23:87], race.sample(rows[23:87], 140).flatten())
        assert torch.equal(ids[:5], race.sample(rows[:5], 117).flatten())
        assert torch.allclose(ids.bincount() / len(ids), rows[0], atol=0.015)
        assert not torch.equal(ids[:32], ids[32:64])
        assert not torch.equal(ids[:32], SharedRace(117).sample(rows[:32], 117).flatten())
        with pytest.raises(ValueError):
            race.sample(rows, 116)
        assert race.sample(rows[:1] * 0, 117).item() == 0


def test_greedy_does_not_draw_or_send_seed():
    before = torch.random.get_rng_state()
    m = _TokenMatch(0.0, shared=True, prompt_length=25)
    assert m.draw(torch.tensor([[0.1, 0.9]]), 25).item() == 1
    assert torch.equal(before, torch.random.get_rng_state())
    assert m.seed_bytes == 0


def test_identical_models_share_corrections_and_bonus(decoder):
    decoder.args.cee_verification = 'shared_match'
    decoder.little_model = decoder.draft_model = decoder.target_model
    decoder.args.max_tokens = 11
    prompt = torch.tensor([[0]])
    out, metrics = decoder.tridecoding(prompt)
    assert out.shape == (1, 12)
    assert metrics['target_forward_times'] == 3
    for stage in ('little', 'draft'):
        assert metrics[stage + '_accepted_tokens'] == metrics[stage + '_generated_tokens']
    assert metrics['edge_cloud_data_bytes'] == 8 + 8 + 3 * (3 * 8 + 12)
    assert metrics['edge_end_data_bytes'] == 8 + 8 + 3 * (2 * 8 + 24)


def test_shared_match_is_target_only_for_same_position_noise(decoder):
    # Compute the target oracle directly on each committed prefix, with the
    # same request seed. The other two models disagree often enough to roll back.
    from src.sampling import norm_logits

    decoder.args.cee_verification = 'shared_match'
    decoder.args.max_tokens = 13
    seen = set()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for seed in range(10):
            prompt = torch.tensor([[0]])
            torch.manual_seed(seed)
            noise = SharedRace(1)._page(torch.zeros((1, 4)), 0)
            ref = prompt
            for i in range(decoder.args.max_tokens):
                logits = decoder.target_model(ref).logits[:, -1, :]
                probs = norm_logits(logits, 0.5, 3, 0.8)
                token = (probs / noise[i]).argmax(-1, keepdim=True)
                ref = torch.cat((ref, token), dim=1)
            for g1, g2 in [(0, 0), (1, 1), (3, 2)]:
                decoder.args.gamma1, decoder.args.gamma2 = g1, g2
                torch.manual_seed(seed)
                actual, metrics = decoder.tridecoding(prompt)
                assert torch.equal(actual, ref)
                seen.add(metrics['target_forward_times'])
    assert len(seen) > 1
