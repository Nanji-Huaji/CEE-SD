"""Advisory CEE routing at the edge. No access to a decoder or future trace."""

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np

HISTORY = 4
ROUTES = ("full", "end_cloud", "edge_cloud")


@dataclass(frozen=True)
class RouteProfile:
    """Next-round estimates made before drafting; None means unpriced re-entry."""

    compute_ms: float
    tokens: float  # expected committed tokens, not the number of proposals
    lan_bytes: float
    wan_bytes: float
    switch_ms: float | None = None  # includes control, missing IDs and KV catch-up

    def __post_init__(self):
        costs = [self.compute_ms, self.lan_bytes, self.wan_bytes]
        if self.switch_ms is not None:
            costs.append(self.switch_ms)
        if not all(isfinite(x) and x >= 0 for x in costs) or not (
            isfinite(self.tokens) and self.tokens > 0
        ):
            raise ValueError("Invalid route costs or expected commit count")


@dataclass(frozen=True)
class Advice:
    route: str
    reason: str
    ms_per_token: dict[str, float]
    tx_ms_per_kb: tuple[float, float] | None = None  # LAN, WAN; decimal kB


class LinkMLP:
    """One tiny shared predictor for both links. Fit on independent rate runs."""

    def __init__(self, runs_mbps):
        from sklearn.neural_network import MLPRegressor

        samples = []
        for run in runs_mbps:
            # Learn relative changes, never join two runs. Approximate 1..4
            # observations per 200 ms sample. Scale cancels in log differences.
            rates = np.asarray(run, dtype=float)
            if rates.ndim != 1 or not (np.isfinite(rates) & (rates > 0)).all():
                raise ValueError("Expected finite positive link rates")
            if len(rates) <= HISTORY:
                continue
            for n in range(1, 5):
                d = np.diff(-np.log(np.repeat(rates, n)))
                samples.append(np.lib.stride_tricks.sliding_window_view(d, HISTORY))
        if not samples:
            raise ValueError("No complete histories to fit")
        xy = np.concatenate(samples)
        model = MLPRegressor(
            hidden_layer_sizes=(8,),
            activation="tanh",
            solver="lbfgs",
            alpha=0.1,
            random_state=1234,
            max_iter=500,
        ).fit(xy[:, :-1], xy[:, -1])
        # Keep only the CPU matrices. Subtracting f(0) fixes a constant link
        # exactly and cancels the output bias.
        self.w, self.v = model.coefs_
        self.bias = model.intercepts_[0]
        self.flat = np.tanh(self.bias)

    def __call__(self, history: np.ndarray) -> np.ndarray:
        x = np.diff(np.log(history), axis=1)
        delta = (np.tanh(x @ self.w + self.bias) - self.flat) @ self.v
        return history[:, -1] * np.exp(np.clip(delta[:, 0], -np.log(2), np.log(2)))


def _link(record):
    size, tx, total = (
        record[k] for k in ("data_size_bytes", "tx_time", "transfer_time")
    )
    if not (0 < tx <= total and size > 0 and isfinite(total)):
        raise ValueError("Missing or invalid settled transfer")
    unit = tx * 1e6 / size
    if not 0 < unit < float("inf"):
        raise ValueError("Invalid transmission cost")
    return unit, total - tx


class GlobalRouter:
    """One instance per serial request. No forecast means last-value prediction.

    Feed a settled LAN/WAN pair after commit. Query only for the next Plan;
    callers supply the actual current route, not the last recommendation.
    """

    def __init__(self, forecast: Callable | None = None, *, margin: float = 0.03):
        if not 0 <= margin < 1:
            raise ValueError("Expected a relative margin in [0, 1)")
        self._forecast = forecast
        self._margin = margin
        self._history = deque(maxlen=HISTORY)
        self._last = 0
        self._wait_ms = 0.0

    def observe(self, lan: Mapping, wan: Mapping, queue_s: float) -> bool:
        """Accept copies of coalesced TransferUnit records, not pending traffic."""
        try:
            i, j = lan["round_idx"], wan["round_idx"]
            if type(i) is not int or type(j) is not int or i <= 0 or i != j:
                raise ValueError("Unpaired records")
            if i <= self._last:
                return False
            local, local_ntt = _link(lan)
            remote, remote_ntt = _link(wan)
            wait = (local_ntt + remote_ntt + queue_s) * 1000
            if queue_s < 0 or not isfinite(wait):
                raise ValueError("Invalid wait")
        except (KeyError, TypeError, ValueError, ArithmeticError):
            self._history.clear()
            return False
        if i != self._last + 1:
            self._history.clear()
        self._history.append((local, remote))
        self._last, self._wait_ms = i, wait
        return True

    def suggest(
        self, next_round: int, current: str, profiles: Mapping[str, RouteProfile]
    ) -> Advice:
        """Minimize estimated ms per commit; never switch on unpriced work."""
        if current not in ROUTES or current not in profiles or profiles.keys() - ROUTES:
            raise ValueError("Unknown or missing current route")
        if type(next_round) is not int or next_round != self._last + 1:
            return Advice(current, "stale", {})
        if len(self._history) < HISTORY:
            return Advice(current, "cold", {})
        if self._forecast is None:
            lan, wan = self._history[-1]
        else:
            try:
                # Input is a detached (link, oldest..newest) copy, in ms/kB.
                values = np.asarray(self._forecast(np.array(self._history).T), float)
                if (
                    values.shape != (2,)
                    or not (np.isfinite(values) & (values > 0)).all()
                ):
                    raise ValueError("Invalid link forecast")
                lan, wan = map(float, values)
            except (TypeError, ValueError, ArithmeticError, RuntimeError):
                return Advice(current, "invalid_forecast", {})

        costs = {}
        for route, p in profiles.items():
            switch = 0 if route == current else p.switch_ms
            if switch is None:
                continue
            tx = (lan * p.lan_bytes + wan * p.wan_bytes) / 1000
            costs[route] = (p.compute_ms + self._wait_ms + tx + switch) / p.tokens
        if not all(map(isfinite, costs.values())):
            return Advice(current, "invalid_cost", {})
        best = min(costs, key=costs.get)
        if costs[best] < costs[current] and costs[best] <= costs[current] * (
            1 - self._margin
        ):
            return Advice(best, "switch", costs, (lan, wan))
        return Advice(current, "keep", costs, (lan, wan))
