import json
import math

import pytest

from simulator.drift_value import _labels, fit, gain
from simulator.windows import EOS, LIMIT, Paths


def synthetic(n, mode="mixed"):
    target = (*range(n - 1), EOS)
    # Poison t=0; neither training nor continuation needs the prompt round.
    rows = [None]
    for t in range(1, n):
        row = []
        for j in range(10):
            i = t + j
            if mode == "miss" or (mode == "mixed" and i % 13 == 4):
                token = 500
            else:
                token = target[i] if i < n else 501
            q = (0.98, 0.91, 0.74, 0.62)[i % 4] if mode == "mixed" else 1.0
            row.append((token, q))
        rows.append(tuple(row))
    return Paths(1, 30, 0.8, target, (), tuple(rows))


def replay(path, t, size, threshold):
    """Independently bill a forced first width and then pure F until done."""
    rounds = calls = 0
    n = len(path.target)
    while t < n:
        row = path.draft[t]
        if rounds:
            risk = 0.0
            size = 0
            while size < min(10, max(1, LIMIT - t - 1)) and risk < threshold:
                risk += 1 - row[size][1]
                size += 1
        rounds += 1
        calls += size
        for token, _ in row[:size]:
            if t == n or token != path.target[t]:
                break
            t += 1
        t = min(n, t + 1)  # correction / bonus
    return rounds, calls


@pytest.mark.parametrize("n", [1, 2, 17, LIMIT])
def test_every_label_matches_two_independent_replays(n):
    path = synthetic(n)
    seen = set()
    for t, m, saved in _labels(path):
        assert (t, m) not in seen
        seen.add((t, m))
        for (dr, de), threshold in zip(saved, (0.15, 0.7, 1.25), strict=True):
            r0, e0 = replay(path, t, m, threshold)
            r1, e1 = replay(path, t, m + 1, threshold)
            assert (dr, de - 1) == (r0 - r1, e0 - e1)
    assert seen == {
        (t, m) for t in range(1, n) for m in range(1, 10) if t + m + 1 < LIMIT
    }


def test_signed_gain_and_json_roundtrip():
    prefix = ((1, 1.0),)
    match = fit([synthetic(LIMIT, "match")])
    miss = fit([synthetic(LIMIT, "miss")])
    assert json.loads(json.dumps(match, allow_nan=False)) == match
    # Identical local confidence, but in the miss fit every successor is equal.
    assert gain(miss, prefix, 127, 0.8, 3, 120) == -3
    assert gain(match, prefix, 127, 0.8, 3, 120) > 0
    assert gain(match, prefix, 127, 0.8, 3, 1) < 0
    assert gain(match, prefix + ((EOS, 1.0),), 127, 0.8, 3, 120) == -3


def test_inference_needs_only_paid_draws_and_public_limit():
    # No Paths object or pending proposal survives this serialization boundary.
    model = json.loads(json.dumps(fit([synthetic(17)])))
    for m in range(1, 10):
        prefix = tuple((j, 0.84) for j in range(m))
        value = gain(model, prefix, m + 2, 0.0, 5.0, 30.0)
        assert math.isfinite(value)
        with pytest.raises(ValueError):
            gain(model, prefix, m + 1, 0.0, 5.0, 30.0)


def test_interpolate_counts_but_bill_at_actual_prices():
    model = fit([synthetic(2)])
    for anchor, (r, e) in zip(model["anchors"], [(1, 0), (0, 3), (1, 2)], strict=True):
        # All labels for n=2 are zero; inject only the known intercepts.
        anchor["rounds"][0] = r
        anchor["calls"][0] = e
    args = (model, ((3, 0.9),), 127, 0.8)
    assert gain(*args, 2, 2) == 0  # ratio 1: clamp rule, not price
    assert gain(*args, 2, 10) == (10 + 3 * 2) / 2 - 2
    assert gain(*args, 2, 16) == 3 * 2 - 2
    assert gain(*args, 2, 28) == (3 * 2 + 28 + 2 * 2) / 2 - 2
    assert gain(*args, 2, 60) == 60 + 2 * 2 - 2
    assert gain(*args, 0, 60) == 60
