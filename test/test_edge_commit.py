"""Synthetic paths only; no trace files or model dependencies."""
from dataclasses import replace
import json
import math

import pytest

from simulator.edge_commit import fit, label, predict
from simulator.windows import EOS, LIMIT, Paths


def path(n=LIMIT, *, q=.95, miss=None, temp=0.):
    target = tuple(range(500, 500 + n))
    if n < LIMIT:
        target = (*target[:-1], EOS)
    rows = []
    for t in range(n):
        row = [(token, q) for token in target[t:t+10]]
        row.extend([(999, q)] * (10 - len(row)))
        if miss is not None:
            row[miss] = (888, q)
        rows.append(tuple(row))
    return Paths(1, 73, temp, target, (), tuple(rows))


@pytest.mark.parametrize('n', [2, 4, 27, LIMIT])
@pytest.mark.parametrize('miss', [None, 0, 1, 4, 9])
def test_label_requires_matching_through_extension_and_room_for_bonus(n, miss):
    p = path(n, miss=miss)
    for t in range(1, n):
        proposed = tuple(token for token, _ in p.draft[t])
        tail = p.target[t:]
        for m in range(1, min(10, LIMIT - t - 1)):
            expected = m + 1 < len(tail) and proposed[:m+1] == tail[:m+1]
            y = label(p, t, m)
            assert type(y) is int and y == int(expected)


def test_label_boundaries_and_terminal_clipping():
    p = path()
    assert label(p, LIMIT - 3, 1) == 1
    for t, m in [(0, 1), (1, 0), (1, 10), (LIMIT - 3, 2), (LIMIT - 2, 1)]:
        with pytest.raises(ValueError):
            label(p, t, m)
    short = path(4)
    assert label(short, 1, 1) == 1
    assert label(short, 1, 2) == 0  # The extension itself matches EOS.
    assert label(short, 3, 1) == 0
    with pytest.raises(ValueError):
        label(short, 4, 1)


def test_all_points_counted_without_prefill_or_pending_draw_features():
    full, short = path(miss=1), path(4)
    model = fit([full, short])
    # t=1..117: nine decisions each. Then eight down to one. Early EOS
    # limits the number of starts, but not the observable remaining budget.
    assert model['samples'] == 117 * 9 + sum(range(1, 9)) + 3 * 9
    rows = list(full.draft)
    rows[0] = ()  # Neither labels nor features should access the prefill row.
    # Only m=1 is legal here. Draw 2 still misses; changing its category
    # and confidence must not change the features or the trained model.
    rows[LIMIT - 3] = (rows[LIMIT - 3][0], (15, 0.))
    assert fit([replace(full, draft=tuple(rows)), short]) == model
    with pytest.raises(ValueError):
        fit([path(1)])


def test_fit_direction_determinism_and_json_replay():
    paths = [path(q=1.), path(q=0., miss=0), path(q=1., miss=0, temp=.8)]
    model = fit(paths)
    assert json.loads(json.dumps(model, allow_nan=False)) == fit(iter(paths)) == model
    assert all(math.isfinite(x) for x in model['weights'])
    for m in range(1, 10):
        high, low = ((500, 1.),) * m, ((500, 0.),) * m
        a = predict(model, high, 100, 0.)
        b = predict(model, low, 100, 0.)
        c = predict(model, high, 100, .8)
        assert 0 <= b < .5 < a <= 1
        assert 0 <= c < .5
        assert predict(model, ((9400, 1.),) * m, 100, 0.) == a


def test_eos_anywhere_is_a_structural_zero_and_cap_has_no_extra_draw():
    model = fit([path()])
    token = (500, .99)
    for prefix in [((EOS, 1.),), (token, (EOS, .3)), ((EOS, .3), token)]:
        assert predict(model, prefix, 100, .8) == 0.
    assert predict(model, (token,) * 10, 100, 0.) == 0.
    assert predict(model, (token,), 2, 0.) == 0.
    eos_only = fit([path(2)])
    assert eos_only['samples'] == 9
    assert predict(eos_only, ((EOS, .5),), 127, 0.) == 0.
