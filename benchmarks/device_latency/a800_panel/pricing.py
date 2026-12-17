"""CPU-only A800 forward prices and independent whole-request validation.

A calibration row is one shape mean. A trial row is one measured step, never
an input to fitting. Shapes may coincide; measurement provenance belongs to
the caller. Times are in ms. Relative errors are absolute differences divided
by observed time (0.05 means 5%); coverage fractions count step occurrences.
"""

import math
from bisect import bisect_left
from collections import defaultdict
from statistics import fmean

_SHAPE = ("family", "cap", "kv", "q", "K")
_CLOCKS = ("wall_ms", "stream_ms")
_TRIAL = ("name", "request", "repeat", "step")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _label(value):
    return isinstance(value, str) and value.strip()


def _index(value):
    return type(value) is int and value >= 0


def _point(family, cap, kv, q, K):
    """Disjoint curve keys: prefill varies q=K, decode varies only kv."""
    _require(
        _label(family)
        and all(_index(v) for v in (cap, kv, q, K))
        and 0 < q <= K
        and (cap == 0 or kv + K <= cap)
        and (q == K or (cap > 0 and kv > 0)),
        f"invalid shape: {(family, cap, kv, q, K)}",
    )
    if kv == 0:
        return (family, cap), q
    return (family, cap, q, K), kv


def _validate(row, trial):
    _require(isinstance(row, dict), "expected a dict row")
    fields = _SHAPE + _CLOCKS + (_TRIAL if trial else ())
    for field in fields:
        _require(field in row, f"missing {field}")
    for clock in _CLOCKS:
        ms = row[clock]
        _require(
            type(ms) in (int, float) and math.isfinite(ms) and ms > 0,
            f"invalid {clock}",
        )
    return tuple(row[k] for k in _SHAPE)


class PriceBook:
    """Unique calibration means; no extrapolation or cross-mode fallback."""

    def __init__(self, rows):
        _require(isinstance(rows, list) and rows, "empty or invalid calibration")
        curves = defaultdict(dict)
        for row in rows:
            shape = _validate(row, trial=False)
            _require(not all(k in row for k in _TRIAL), "trial in calibration")
            key, x = _point(*shape)
            _require(x not in curves[key], f"duplicate calibration: {shape}")
            curves[key][x] = {clock: float(row[clock]) for clock in _CLOCKS}
        self._curves = {key: (sorted(points), points) for key, points in curves.items()}

    def exact(self, family, cap, kv, q, K) -> bool:
        """True for an observed shape, False for an unobserved valid shape."""
        key, x = _point(family, cap, kv, q, K)
        return key in self._curves and x in self._curves[key][1]

    def price(self, family, cap, kv, q, K, clock="wall_ms") -> float:
        _require(clock in _CLOCKS, f"unknown clock: {clock}")
        key, x = _point(family, cap, kv, q, K)
        if key not in self._curves:
            raise ValueError(f"unpriced curve: {key}")
        xs, points = self._curves[key]
        if x in points:
            return points[x][clock]
        i = bisect_left(xs, x)
        if not 0 < i < len(xs):
            raise ValueError(
                f"outside calibration range: {key}, {x} not in [{xs[0]}, {xs[-1]}]"
            )
        lo, hi = xs[i - 1], xs[i]
        t = (x - lo) / (hi - lo)
        return (1 - t) * points[lo][clock] + t * points[hi][clock]


def _ordered(mapping, field):
    _require(set(mapping) == set(range(len(mapping))), f"noncontiguous {field}")
    return [mapping[i] for i in range(len(mapping))]


def _error(observed, predicted):
    absolute = abs(predicted - observed)
    relative = absolute / observed
    _require(math.isfinite(relative), "nonfinite relative error")
    return dict(
        observed_ms=observed,
        predicted_ms=predicted,
        abs_error_ms=absolute,
        rel_error=relative,
    )


def _coverage(steps, exact):
    return dict(
        steps=steps,
        exact_steps=exact,
        interpolated_steps=steps - exact,
        exact_fraction=exact / steps,
        interpolated_fraction=(steps - exact) / steps,
    )


def _request(book, request, by_repeat):
    traces = [_ordered(trace, "step") for trace in _ordered(by_repeat, "repeat")]
    shapes = [shape for shape, _ in traces[0]]
    for trace in traces[1:]:
        _require(
            [s for s, _ in trace] == shapes, f"repeat shape mismatch: request {request}"
        )
    cap = shapes[0][1]
    end = 0
    for i, (_, capacity, kv, q, _) in enumerate(shapes):
        # Rollback is allowed. Padded K never advances the logical KV endpoint.
        _require(
            capacity == cap and (kv == 0 if i == 0 else 0 < kv <= end),
            f"invalid KV sequence: request {request}, step {i}",
        )
        end = kv + q
    exact = sum(book.exact(*shape) for shape in shapes)
    result = dict(request=request, **_coverage(len(shapes), exact))
    for clock in _CLOCKS:
        observed = fmean(math.fsum(row[clock] for _, row in trace) for trace in traces)
        predicted = math.fsum(book.price(*shape, clock=clock) for shape in shapes)
        result[clock] = _error(observed, predicted)
    return result


def evaluate(book, trials) -> list[dict]:
    """Average independent repeat totals per request, then sum requests.

    Each (family, name) has zero-based contiguous request IDs and a common
    repeat count. Step sequences may vary across requests but not repeats.
    The gate is the absolute relative error of the group's wall total only.
    Coverage counts step occurrences once per request, not unique shapes.
    """
    _require(isinstance(trials, list) and trials, "empty or invalid trials")
    groups = {}
    for row in trials:
        shape = _validate(row, trial=True)
        _point(*shape)
        name, request, repeat, step = (row[k] for k in _TRIAL)
        _require(
            _label(name) and all(_index(v) for v in (request, repeat, step)),
            "invalid trial ID",
        )
        requests = groups.setdefault((row["family"], name), {})
        trace = requests.setdefault(request, {}).setdefault(repeat, {})
        _require(
            step not in trace,
            f"duplicate trial: {(shape[0], name, request, repeat, step)}",
        )
        trace[step] = shape, row

    reports = []
    for (family, name), requests in sorted(groups.items()):
        ordered = _ordered(requests, "request")
        repeats = len(ordered[0])
        _require(all(len(r) == repeats for r in ordered), "inconsistent repeat count")
        per_request = [_request(book, i, r) for i, r in enumerate(ordered)]
        steps = sum(r["steps"] for r in per_request)
        exact = sum(r["exact_steps"] for r in per_request)
        report = dict(
            family=family,
            name=name,
            requests=len(ordered),
            repeats=repeats,
            trials=steps * repeats,
            **_coverage(steps, exact),
            per_request=per_request,
        )
        for clock in _CLOCKS:
            observed = math.fsum(r[clock]["observed_ms"] for r in per_request)
            predicted = math.fsum(r[clock]["predicted_ms"] for r in per_request)
            report[clock] = _error(observed, predicted)
        report["passed"] = report["wall_ms"]["rel_error"] <= 0.05
        reports.append(report)
    return reports
