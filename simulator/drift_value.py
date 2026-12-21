"""Price one more Edge proposal against sending the already paid prefix.

Only calibration labels see Target. Both actions send after this decision,
then use the same pure F rule; prices are held fixed over that continuation.
"""

import math
from operator import mul

from .send_shortcut import width
from .send_value import committed, ridge
from .windows import EOS, LIMIT

_CAP = 10
# (round_ms / edge_ms, cumulative F risk threshold)
_ANCHORS = ((2.0, 0.15), (8.0, 0.7), (20.0, 1.25))


def _labels(path):
    """Yield t, m and future (rounds, Draft calls) saved at each anchor.

    Current round charges cancel except for one extra Draft call, which is
    subtracted exactly at inference. Include off-policy widths and starts,
    but not prompt prefill (t=0). Only the public limit bounds legal actions.
    """
    n = len(path.target)
    tails = [[(0, 0)] * (n + 1) for _ in _ANCHORS]
    for t in range(n - 1, 0, -1):
        remaining = LIMIT - t
        for costs, (_, threshold) in zip(tails, _ANCHORS, strict=True):
            size = width(path.draft[t], remaining, _CAP, threshold)
            rounds, calls = costs[t + committed(path, t, size)]
            costs[t] = (1 + rounds, size + calls)

        stop = t + committed(path, t, 1)
        for m in range(1, min(_CAP, remaining - 1)):
            more = t + committed(path, t, m + 1)
            yield t, m, tuple(
                (costs[stop][0] - costs[more][0], costs[stop][1] - costs[more][1])
                for costs in tails
            )
            stop = more


def _features(prefix, remaining, temp):
    survival = minimum = 1.0
    risk = 0.0
    eos = False
    for token, q in prefix:
        survival *= q
        risk += 1 - q
        if q < minimum:
            minimum = q
        if token == EOS:
            eos = True
    span = len(prefix) / _CAP
    near_limit = max(0.0, 1 - (remaining - len(prefix) - 2) / _CAP)
    return (
        1.0, survival, survival * survival, minimum, q, risk, span, temp, near_limit,
        survival * span, survival * temp, survival * q, survival * near_limit, eos,
    )


def fit(paths):
    """Fit only on the supplied calibration Paths. Return plain JSON data."""
    rows = [
        (_features(path.draft[t][:m], LIMIT - t, path.temp), saved)
        for path in paths
        for t, m, saved in _labels(path)
    ]
    anchors = []
    for i, (ratio, threshold) in enumerate(_ANCHORS):
        anchor = {"ratio": ratio, "threshold": threshold}
        for j, name in enumerate(("rounds", "calls")):
            weights, _ = ridge((x, saved[i][j]) for x, saved in rows)
            anchor[name] = list(weights)
        anchors.append(anchor)
    return {"samples": len(rows), "anchors": anchors}


def _saving(anchor, x, edge_ms, round_ms):
    rounds = sum(map(mul, anchor["rounds"], x))
    calls = sum(map(mul, anchor["calls"], x))
    return rounds * round_ms + calls * edge_ms


def gain(model, prefix, remaining, temp, edge_ms, round_ms):
    """Predicted ms saved by continuing once; positive favors another draw.

    Interpolate the two predicted counts, not the prices. Outside the anchor
    range keep the nearest F rule but still bill at the supplied prices.
    """
    if not 1 <= len(prefix) < min(_CAP, remaining - 1):
        raise ValueError("Need a paid prefix with room for another proposal")
    if not (0 <= edge_ms < math.inf and 0 <= round_ms < math.inf):
        raise ValueError("Expected finite nonnegative prices")
    x = _features(prefix, remaining, temp)
    if x[-1]:  # EOS either terminates the answer or is rejected; no extra progress.
        return -edge_ms
    ratio = round_ms / edge_ms if edge_ms else math.inf
    low, middle, high = model["anchors"]
    if ratio <= low["ratio"]:
        future = _saving(low, x, edge_ms, round_ms)
    elif ratio >= high["ratio"]:
        future = _saving(high, x, edge_ms, round_ms)
    else:
        if ratio <= middle["ratio"]:
            high = middle
        else:
            low = middle
        weight = (ratio - low["ratio"]) / (high["ratio"] - low["ratio"])
        left = _saving(low, x, edge_ms, round_ms)
        right = _saving(high, x, edge_ms, round_ms)
        future = left + weight * (right - left)
    return future - edge_ms
