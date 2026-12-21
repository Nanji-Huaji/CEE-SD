"""Deterministic scheduling inputs for checkouts without the replay archives."""

from types import SimpleNamespace

from simulator.drift import LINKS
from simulator.window_rl import Policy
from tools.window_sweep import OVERHEAD, USERS


class SyntheticPrices:
    max_batch = 16
    base_end = end_ms = 10.0

    @staticmethod
    def width(op):
        return op.q

    @staticmethod
    def lookup(device, part, batch, kv, q):
        base = {"edge": 8.0, "cloud": 15.0}[device]
        return base + 0.1 * batch + 0.001 * kv + 0.01 * q

    def latency(self, op, batch, kv, q):
        part = "cached" if kv else op.kind
        extra = OVERHEAD if op.device == "edge" else 0.0
        return self.lookup(op.device, part, batch, kv, q) + extra


prices = SyntheticPrices


def settings():
    rule = SimpleNamespace(
        policy=Policy(3, (0.6, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0), False),
        threshold=0.7,
        route={0.75: "E", 1.0: "E", 1.25: "FF"},
        values={0.8: (0.0, 8.0, 15.0, 21.0)},
    )
    return {(net, users): rule for net in LINKS for users in USERS}
