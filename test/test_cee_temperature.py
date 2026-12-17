"""Experiment invariants that do not need GPU, model weights, or dataset."""

import json
import random
from types import SimpleNamespace

import pytest
import torch

from src.shared_match import SharedRace
from tools.cee_temperature import audit_target

from src.adapter import _sample_features
from tools.cee_temperature import CalibrationTrace, TEMPS, old, seed_for, split_indices


def test_disjoint_prompts_and_seeds():
    ids = split_indices()
    assert ids == split_indices()
    assert {k: len(v) for k, v in ids.items()} == dict(
        warmup=1, pilot=12, fit=160, valid=40, train=400, test=24
    )
    test = set(ids.pop('test'))
    prior = old.split_indices()
    train = [i for part in ids.values() for i in part]
    assert len(train) == len(set(train))
    assert not set(train).intersection(prior['train'] + prior['warmup'])
    assert not set(train).intersection(random.Random(20261213).sample(range(7473), 161))
    assert not test.intersection(prior['test']) and min(test) >= 400
    assert len({seed_for(i, t) for i in train for t in TEMPS}) == len(train) * len(TEMPS)


@pytest.mark.parametrize('temp', [0, .8])
def test_target_audit_replays_all_positions_after_page_eviction(temp):
    seed = 48721
    prompt = 18
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(132)
        rows = torch.randn(1, 145, 50)
        cache = SimpleNamespace(logits_history=rows, prob_history=rows.softmax(-1))
        torch.manual_seed(seed)
        race = SharedRace(prompt)
        ids = []
        for i in range(prompt, prompt + 128):
            scores = rows[:, i-1, :]
            sample = race.sample(cache.prob_history[:, i-1, :], i) if temp else scores.argmax(1)
            ids.append(sample.item())
        assert audit_target(cache, prompt, ids, seed, temp)['verified'] == 128
        ids[36] = (ids[36] + 1) % 50
        with pytest.raises(RuntimeError, match='replay'):
            audit_target(cache, prompt, ids, seed, temp)


def test_local_features_and_censored_trace(tmp_path):
    cache = SimpleNamespace(logits_history=torch.tensor([[[8., 0., 1.], [0., 2., 1.]]]))
    prob = torch.tensor([[0., .6, .4]])
    token = torch.tensor([[2]])
    features = _sample_features(cache, prob, token, .5)
    margin, entropy, h, q, t = features
    assert 0 < h < entropy and q == prob[0, 2].item() and t == .5 and margin == 1
    assert _sample_features(cache, prob, token, 0) == (margin, entropy, 0., 1., 0)
    path = tmp_path / 't.jsonl'
    trace = CalibrationTrace(path, SimpleNamespace(
        top_k=0, top_p=0, cee_verification='shared_match',
        little_model='a', draft_model='b', target_model='c'), 'fit', 'id')
    adapter = SimpleNamespace(step_acc_probs=[.6] * 3, step_samples=[features] * 3)
    for accepted in (1, 3):
        trace('draft', adapter, 3, 2, SimpleNamespace(skipped=False, accepted_count=accepted))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row['accepted'] for row in rows] == [None, None, None, 1, 0, None]
    assert all(row['temperature'] == .5 and row['selected_q'] == q for row in rows)
