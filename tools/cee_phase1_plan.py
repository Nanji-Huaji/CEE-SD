"""The serial, greedy phase-one design. No inference imports or I/O."""

from dataclasses import dataclass
from itertools import permutations

ROUTES = ("full", "end_cloud", "edge_cloud")


@dataclass(frozen=True)
class Plan:
    name: str
    routes: tuple[str, ...]  # one per committed round; repeat the last until done
    window: int


def dimensions(suite: str) -> tuple[int, int]:
    """Number of test questions and repetitions, excluding the warmup."""
    if suite == "smoke":
        return 1, 1
    if suite == "full":
        return 32, 2
    raise ValueError(f"Unknown phase-one suite: {suite}")


def plans(suite: str) -> tuple[Plan, ...]:
    dimensions(suite)
    # Smoke exercises the longest short-route graphs plus all six changes.
    windows = (11,) if suite == "smoke" else range(5, 12)
    fixed = [Plan("full-5", ("full",), 5)]
    fixed.extend(Plan(f"{r}-{w}", (r,), w) for w in windows for r in ROUTES[1:])
    switches = [Plan(f"{a}-to-{b}", (a, b), 5) for a, b in permutations(ROUTES, 2)]
    return tuple(fixed + switches)
