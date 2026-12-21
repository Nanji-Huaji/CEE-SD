"""Predict extra progress before predicting how much time it could save."""
import math
from dataclasses import dataclass

from .send_value import dot, features, ridge
from .windows import LIMIT


def inputs(l, i, m, remaining, draft, lexical):
    x = features(l, i, m, remaining, draft)
    if not lexical:
        return x
    # Token classes in Qwen1.5, never the id/logit of the yet-unwritten draw.
    last = draft[m-1][0]
    digit = 15 <= last <= 24
    space = last == 220
    number = sum(15 <= draft[j][0] <= 24 for j in range(m)) / m
    delimiter = last in (11, 13, 25, 198, 271, 284, 400)
    return x + (float(digit), float(space), number, float(delimiter),
                x[1]*digit, x[1]*space, x[1]*number, x[1]*delimiter)


@dataclass(frozen=True, slots=True)
class Parts:
    cap: int
    rtt: float
    lexical: bool
    progress: tuple
    fewer: tuple
    rest: tuple
    no_progress: tuple
    current: tuple
    cost_scale: float = 1.

    def __post_init__(self):
        if not 1 <= self.cap <= 5 or self.cost_scale <= 0 or self.rtt < 0:
            raise ValueError('Invalid setting')
        for w in (self.progress, self.fewer, self.rest, self.no_progress, self.current):
            if len(w) != (25 if self.lexical else 17) or not all(map(math.isfinite, w)):
                raise ValueError('Invalid model')

    def predict(self, l, i, m, remaining, draft):
        x = inputs(l, i, m, remaining, draft, self.lexical)
        p = min(1., max(0., dot(self.progress, x)))
        fewer = p * min(1., max(0., dot(self.fewer, x)))
        saved = p*dot(self.rest, x) + (1-p)*dot(self.no_progress, x)
        cost = dot(self.current, x)
        return p, fewer, self.rtt*fewer + saved - self.cost_scale*cost

    def act(self, remaining, little, draft, feedback):
        l = min(self.cap, max(1, remaining-2))
        i = 0
        while i < l and little[i][0] == draft[i][0]:
            i += 1
        m = i+1
        while m < min(i+10, remaining-1) and self.predict(l,i,m,remaining,draft)[2] > 0:
            m += 1
        return l, i, m


def fit(samples, cap, rtt, lexical):
    data = [(inputs(pt.l,pt.i,pt.m,LIMIT-pt.t,draft,lexical),pt) for pt,draft in samples]
    for _,pt in data:
        if not 0 <= pt.rounds_saved <= pt.extra <= 1:
            raise ValueError('Conditional model requires nested events on training data')
    good = [(x,p) for x,p in data if p.extra]
    bad = [(x,p) for x,p in data if not p.extra]
    def model(rows, fn):
        return ridge((x,fn(p)) for x,p in rows)[0]
    return Parts(cap, rtt, lexical, model(data, lambda p:p.extra),
                 model(good, lambda p:p.rounds_saved),
                 model(good, lambda p:p.future_saved-rtt*p.rounds_saved),
                 model(bad, lambda p:p.future_saved), model(data, lambda p:p.round_cost))
