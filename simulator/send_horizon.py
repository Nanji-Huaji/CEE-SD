"""Fitted optimal stopping within one Draft round, with prompt-held-out targets.

All T(m) use the same fixed rule in subsequent rounds. Only the trainer sees
both m and m+1 before a decision. Scores are in isolated-service milliseconds,
not a prediction of queueing gains or of the best realized future length.
"""
from dataclasses import dataclass

from .send_value import ValuePolicy, dot, features, labels, ridge
from .windows import LIMIT, Rule, decide


def bound(i, remaining):
    return min(i + 10, remaining - 1)


@dataclass(frozen=True, slots=True)
class Sample:
    x: tuple
    gain: float
    left: int  # legal extra draws, including the one under consideration
    next_x: tuple | None

    def target(self, previous):
        if not previous or self.left == 1:
            return self.gain
        # At most left-1 actions after this one. Stop has zero value. Never
        # substitute the next realized gain for its conditional expectation.
        w = previous[min(len(previous), self.left - 1) - 1]
        return self.gain + max(0., dot(w, self.next_x))


def samples(path, rule, prices, bw, rtt):
    """A training prompt, in precisely the order of the one-step regression."""
    for p in labels(path, rule, prices, bw, rtt, visited=False):
        remaining = LIMIT - p.t
        draft = path.draft[p.t]
        left = bound(p.i, remaining) - p.m
        x = features(p.l, p.i, p.m, remaining, draft)
        next_x = features(p.l, p.i, p.m + 1, remaining, draft) if left > 1 else None
        yield Sample(x, p.gain, left, next_x)


def fit(prompts, folds=4, depth=9):
    """Fit Q1..Qdepth; each prompt is a complete sequence of training samples.

    Train a separate *entire* chain on each complement. In particular a held
    prompt cannot influence its own continuation label indirectly via Q(h-2).
    The final regressions use all prompts and the out-of-fold continuations.
    """
    if not 2 <= folds <= len(prompts) or not 1 <= depth <= 9:
        raise ValueError('Invalid prompt folds or horizon')
    rows = [(j % folds, s) for j, prompt in enumerate(prompts) for s in prompt]
    teachers = [[] for _ in range(folds)]
    weights = []
    for h in range(1, depth + 1):
        w, n = ridge((s.x, s.target(teachers[f])) for f, s in rows)
        weights.append(w)
        if h < depth:
            for excluded, chain in enumerate(teachers):
                w, _ = ridge((s.x, s.target(chain)) for f, s in rows if f != excluded)
                chain.append(w)
    return tuple(weights), n


@dataclass(frozen=True, slots=True)
class HorizonPolicy:
    cap: int
    weights: tuple  # coefficients in ascending depth, beginning with Q1

    def __post_init__(self):
        if not 1 <= len(self.weights) <= 9:
            raise ValueError('Invalid horizon')
        for w in self.weights:
            ValuePolicy(self.cap, w, 1.)  # same inputs and coefficient contract

    def estimate(self, l, i, m, remaining, draft, *, depth=None):
        h = len(self.weights) if depth is None else depth
        h = min(h, bound(i, remaining) - m)
        if not 1 <= h <= len(self.weights):
            raise ValueError('No legal action or missing horizon')
        return dot(self.weights[h - 1], features(l, i, m, remaining, draft))

    def act(self, remaining, little, draft, feedback):
        """Recede the horizon: reconsider the full lookahead after each draw."""
        l, i, m = decide(Rule(self.cap, 0), remaining, little, draft)
        while m < bound(i, remaining) and self.estimate(l, i, m, remaining, draft) > 0:
            m += 1
        return l, i, m

    def option_end(self, l, i, m, remaining, draft):
        """Diagnostic only: force one draw, then spend the remaining H-1 budget.

        Each subsequent stop sees only the tokens already drawn on this branch.
        The evaluator computes T(m)-T(end) *after* the stopping length is fixed.
        """
        if m >= bound(i, remaining):
            raise ValueError('Cannot force a draw here')
        end = m + 1
        for h in range(len(self.weights) - 1, 0, -1):
            if end >= bound(i, remaining) or self.estimate(l, i, end, remaining, draft, depth=h) <= 0:
                break
            end += 1
        return end
