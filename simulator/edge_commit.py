"""Probability that one more Draft draw earns one more committed token.

Only the offline label sees Target or the proposed extension. The budget at
inference is the generation cap minus t, never the distance to the true EOS.
"""
import math
from collections import defaultdict
from collections.abc import Iterable
from operator import mul

from .send_value import committed
from .windows import EOS, LIMIT, Paths


_DIM = 15
# Qwen1.5 common punctuation, newlines and separators (as in send_components).
_DELIMITERS = frozenset((11, 13, 25, 198, 271, 284, 400))


def label(path: Paths, t: int, m: int) -> int:
    """Compare both legal sends, including Target's clipped correction/bonus."""
    if not 1 <= t < len(path.target) or not 1 <= m < min(10, LIMIT - t - 1):
        raise ValueError('Expected a noninitial round with a legal extra draw')
    return committed(path, t, m + 1) - committed(path, t, m)


def _log_odds(q):
    # Smoothed and scaled for finite features even at exactly zero or one.
    return math.log((q + .001) / (1.001 - q)) / 4


def _features(prefix, remaining, temp):
    survival = minimum = 1.
    risk = 0.
    for token, q in prefix:
        if token == EOS:
            return None
        survival *= q
        risk += 1 - q
        if q < minimum:
            minimum = q
    width = len(prefix) / 10
    near = max(0., 1 - (remaining - len(prefix) - 1) / 10)
    risk = math.log1p(risk)
    return (1., survival, survival * survival, _log_odds(minimum), _log_odds(q),
            risk, width, near, temp, temp * survival, temp * risk, temp * width,
            float(15 <= token <= 24), float(token == 220), float(token in _DELIMITERS))


def _probability(weights, x):
    z = sum(map(mul, weights, x))
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def predict(model, prefix, remaining, temp) -> float:
    """Score just the m visible (token, confidence) pairs, before draw m+1."""
    if not prefix:
        raise ValueError('Expected a nonempty draft prefix')
    if len(prefix) >= min(10, remaining - 1):
        return 0.
    x = _features(prefix, remaining, temp)
    return 0. if x is None else _probability(model['weights'], x)


def _solve(a, b):
    """Cholesky solve in place; the ridge makes the Hessian positive definite."""
    for i, row in enumerate(a):
        for j in range(i + 1):
            v = row[j] - sum(row[k] * a[j][k] for k in range(j))
            row[j] = math.sqrt(v) if i == j else v / a[j][j]
        b[i] = (b[i] - sum(row[k] * b[k] for k in range(i))) / row[i]
    for i in reversed(range(len(b))):
        b[i] = (b[i] - sum(a[k][i] * b[k] for k in range(i + 1, len(b)))) / a[i][i]
    return b


def _logistic(counts):
    """Full-batch Newton steps on binomial log likelihood with an L2 penalty."""
    # A small intercept penalty also keeps one-class training sets finite.
    n = sum(total for total, hits in counts.values())
    penalty = [.5] + [max(.5, .0005 * n)] * (_DIM - 1)
    weights = [0.] * _DIM
    for _ in range(12):
        grad = [-w * r for w, r in zip(weights, penalty)]
        hessian = [[0.] * _DIM for _ in weights]
        for i, r in enumerate(penalty):
            hessian[i][i] = r
        for x, (total, hits) in counts.items():
            p = _probability(weights, x)
            residual, curvature = hits - total * p, total * p * (1 - p)
            for i, v in enumerate(x):
                if v:
                    grad[i] += residual * v
                    row = hessian[i]
                    scale = curvature * v
                    for j in range(i + 1):
                        row[j] += scale * x[j]
        step = _solve(hessian, grad)
        weights = [w + d for w, d in zip(weights, step)]
        if max(map(abs, step)) < 1e-6:
            break
    return weights


def fit(paths: Iterable[Paths]) -> dict:
    """Fit all legal (t, m), pooling identical feature vectors, not token IDs."""
    counts = defaultdict(lambda: [0, 0])
    samples = 0
    for path in paths:
        for t in range(1, len(path.target)):
            remaining = LIMIT - t
            for m in range(1, min(10, remaining - 1)):
                samples += 1
                x = _features(path.draft[t][:m], remaining, path.temp)
                # Observed EOS means rejection or termination: this point has
                # probability zero by construction and contributes no gradient.
                if x is not None:
                    group = counts[x]
                    group[0] += 1
                    group[1] += label(path, t, m)
    if not samples:
        raise ValueError('No legal training points')
    return {'samples': samples, 'weights': _logistic(counts)}
