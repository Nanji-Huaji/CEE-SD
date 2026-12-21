"""Forward-only costs in milliseconds. Waiting is owned by the simulator."""

import json
import math
from bisect import bisect_left
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean, median

from tools.ce_arch_cost import AR_S, COST

from .protocol import Forward


class SinglePrices:
    """Previous static B=1 prices, including its first-call approximation."""

    max_batch = 1

    def __init__(self, path: Path = COST):
        cost = json.loads(path.read_bytes())
        self.end_ms = cost["little"] * 1000
        self.prices = {
            ("edge", "decode"): cost["draft"] * 1000,
            ("edge", "verify"): cost["draft_verify"] * 1000,
            ("cloud", "decode"): AR_S * 1000,
            ("cloud", "verify"): cost["target"] * 1000,
        }
        if not all(0 < x < math.inf for x in [self.end_ms, *self.prices.values()]):
            raise ValueError("Invalid B=1 cost")

    def width(self, op: Forward) -> int:
        return op.q

    def latency(self, first: Forward, batch: int, kv: int, q: int) -> float:
        if batch != 1:
            raise ValueError("The static B=1 table cannot price batches")
        return self.prices[first.device, first.kind]


def _bracket(axis, value):
    """One exact node or two linear interpolation weights. No extrapolation."""
    i = bisect_left(axis, value)
    if i < len(axis) and axis[i] == value:
        return ((value, 1.0),)
    if not 0 < i < len(axis):
        raise ValueError(f"Outside measured axis: {value} not in {axis}")
    lo, hi = axis[i - 1], axis[i]
    ratio = (value - lo) / (hi - lo)
    return ((lo, 1 - ratio), (hi, ratio))


class MeasuredPrices(SinglePrices):
    """Replace *both* shared devices with independently provisioned profiled GPUs.

    Keep only the private end's previous price. Feed the maximum physical KV
    length and maximum width within a padded batch, not means across requests.
    No holdout observations are used to construct the surface.
    """

    def __init__(self, lut: Path, path: Path = COST):
        super().__init__(path)
        table = json.loads(lut.read_bytes())
        self.metadata = table["metadata"]
        self.points = {}
        for name in ("rows", "prefill_verify"):
            for row in table[name]:
                device, b, kv, q, ms = self._parse(row)
                part = "verify" if name == "prefill_verify" else "decode"
                if kv:
                    part = "cached"
                expected = q if kv else (16 if part == "verify" else 1)
                if (row["logits_to_keep"] != expected or (not kv and b != 1)
                        or (kv and name != "rows")):
                    raise ValueError("Invalid logit width or prefill layout")
                key = (device, part, b, kv, q)
                if key in self.points:
                    raise ValueError("Duplicate measurement")
                self.points[key] = ms
        self.axes = {}
        for role, part in product(("edge", "cloud"), ("decode", "verify", "cached")):
            keys = [k[2:] for k in self.points if k[:2] == (role, part)]
            axes = tuple(
                tuple(sorted(set(values))) for values in zip(*keys, strict=True)
            )
            if not keys or len(keys) != math.prod(map(len, axes)) or axes[0][0] != 1:
                raise ValueError(f"Incomplete grid: {role}/{part}")
            self.axes[role, part] = axes
        self.max_batch = min(self.axes[r, "cached"][0][-1] for r in ("edge", "cloud"))
        # Scope the cache to this specific measurement, not all experiment runs.
        self.lookup = lru_cache(maxsize=65536)(self._lookup)
        self.holdout = [self._parse(r) for r in table["holdout"]]
        if any((d, "cached", b, kv, q) in self.points for d, b, kv, q, _ in self.holdout):
            raise ValueError("Holdout also occurs in table")

    @staticmethod
    def _parse(row):
        device, b, kv, q = (row[k] for k in ("device", "batch", "kv", "q"))
        samples = row["samples_ms"]
        if (device not in ("edge", "cloud") or not samples
                or any(type(i) is not int for i in (b, kv, q)) or min(b, q) < 1 or kv < 0
                or not all(0 < x < math.inf for x in samples)
                or median(samples) != row["ms"]):
            raise ValueError("Invalid sample or median")
        return device, b, kv, q, row["ms"]

    def _lookup(self, device, part, batch, kv, q):
        axes = self.axes[device, part]
        weights = [_bracket(ax, v) for ax, v in zip(axes, (batch, kv, q), strict=True)]
        return sum(self.points[device, part, b, k, w] * x * y * z
                   for (b, x), (k, y), (w, z) in product(*weights))

    def latency(self, first, batch, kv, q):
        return self.lookup(first.device, "cached" if kv else first.kind, batch, kv, q)

    def validate(self):
        result = {}
        for role in ("edge", "cloud"):
            errors = [abs(self.lookup(d, "cached", b, kv, q) / ms - 1)
                      for d, b, kv, q, ms in self.holdout if d == role]
            if errors:
                result[role] = dict(
                    n=len(errors), mape=fmean(errors), worst=max(errors)
                )
        return result
