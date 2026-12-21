"""Compact sequential policies and Gaussian parameter-space policy gradients (PGPE)."""
import math
import random
from dataclasses import dataclass

from .headroom import pack
from .windows import LIMIT


@dataclass(frozen=True, slots=True)
class Policy:
    little: int
    weights: tuple[float, ...]
    dynamic_end: bool

    def __post_init__(self):
        if (not 1 <= self.little <= 5 or len(self.weights) != 9
                or not all(math.isfinite(w) for w in self.weights)):
            raise ValueError('Bad policy')

    def act(self, remaining, little, draft, feedback):
        """Stop at the first nonpositive score, keeping the triggering token.

        Each block only needs its *own* probabilities. Feedback is the past
        cloud acceptance EMA at the edge; no extra message to the end.
        """
        w = self.weights
        cap = min(5 if self.dynamic_end else self.little, max(1,remaining-2))
        risk = 0.
        for l in range(1,cap+1):
            if self.dynamic_end:
                surprise = 1-little[l-1][1]
                risk += surprise
                if w[5] - risk + w[6]*surprise + w[7]*(l-1)/3 + w[8]*(surprise<.02) <= 0:
                    break
        i = 0
        while i < l and little[i][0]==draft[i][0]:
            i += 1
        m = i+1
        bound = min(m+9,remaining-1)
        risk = sum(1-draft[j][1] for j in range(m))
        while m < bound:
            score = (w[0] - risk + w[1]*(1-draft[m-1][1]) + w[2]*(i < l)
                     + w[3]*(m-2)/6 + w[4]*(feedback-.6))
            if score <= 0:
                break
            risk += 1-draft[m][1]
            m += 1
        return l,i,m


def rollout(path, policy):
    t, feedback = 0,.6
    actions = []
    while t < len(path.target):
        l,i,m = policy.act(LIMIT-t,path.little[t],path.draft[t],feedback)
        actions.append((l,i,m))
        a = 0
        while a < m and t+a < len(path.target) and path.draft[t][a][0]==path.target[t+a]:
            a += 1
        feedback = .7*feedback + .3*(a/m)
        t += min(a+1,len(path.target)-t)
    return pack(path, actions, 'pgpe')


def pgpe(initial, joint, reward, seed, steps=8, pairs=5, *, extra_end=()):
    """Antithetic Gaussian PGPE; common request order for both signs and arms.

    reward(policy parameters, episode seed) is a complete episode's return.
    The estimator averages (R+ - R-) * epsilon/(2*sigma) and normalizes the
    update length. No differentiability of the stopping rule or DES needed.
    """
    if (len(initial)<9 or steps < 1 or pairs < 1
            or any(not 9 <= j < len(initial) for j in extra_end)):
        raise ValueError('Invalid optimizer configuration')
    rng = random.Random(seed)
    # Preserve the original nine noise coordinates when adding features.
    extra_rng = random.Random(1010000 + seed)
    mu = list(initial)
    checkpoints,history = [],[]
    for step in range(1,steps+1):
        sigma = .17 - .08*(step-1)/max(1,steps-1)
        gradient = [0.]*len(mu)
        for j in range(pairs):
            noise = [rng.gauss(0.,1.) for _ in range(9)]
            noise.extend(extra_rng.gauss(0.,1.) for _ in range(len(mu)-9))
            if not joint:
                noise[5:9] = [0.]*4
                for index in extra_end:
                    noise[index] = 0.
            order = 10_000_000 + seed*1000 + step*100 + j
            plus,minus = (reward(tuple(v+sign*sigma*z for v,z in zip(mu,noise)),order)
                          for sign in (1,-1))
            if not math.isfinite(plus-minus):
                raise ValueError('Invalid reward')
            history.append(dict(step=step,pair=j,order=order,plus=plus,minus=minus))
            for k,z in enumerate(noise):
                gradient[k] += (plus-minus)*z/(2*sigma*pairs)
        scale = (.24 - .13*(step-1)/max(1,steps-1)) / max(math.hypot(*gradient),1e-9)
        mu = [min(3.,max(-2.,v+scale*g)) for v,g in zip(mu,gradient)]
        checkpoints.append(tuple(mu))
    return checkpoints,history
