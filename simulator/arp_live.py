"""Causal E-window replay on the shared-serving event engine."""
from dataclasses import dataclass
from functools import lru_cache

from .engine import Config, Engine, Result
from .pricing import SinglePrices
from .protocol import Forward, Packet, Program
from .windows import LIMIT, Paths


@dataclass(slots=True)
class _State:
    path: Paths
    end_kv: int = 0
    edge_kv: int = 0
    feedback: float = .6
    edge_wait: float = 0.
    cloud_wait: float = 0.
    rounds: int = 0
    little: int = 0
    tail: int = 0
    sent: int = 0
    immediate: int = 0
    inner: int = 0


@lru_cache(maxsize=8192)
def _steps(prefix, end_kv, edge_kv, cloud_kv, l, i, m, k, final, prompt, feedback_bytes):
    """One E round of protocol.compile_trace; cache only immutable operations."""
    steps = []
    for j in range(l):
        steps.append(Forward('end', 'decode', end_kv, prefix + j - end_kv))
        end_kv = prefix + j
    steps.append(Packet('lan_up', 8 * l))
    steps.append(Forward('edge', 'verify', edge_kv, prefix + l - edge_kv))
    # Verification cached i matches, not the correction; each tail step adds one.
    for j in range(i, m - 1):
        steps.append(Forward('edge', 'decode', prefix + j, 1))
    steps.append(Packet('wan_up', prompt + 8 * m))
    steps.append(Forward('cloud', 'verify', cloud_kv, prefix + m - cloud_kv, final))
    steps.append(Packet('wan_down', 12 + feedback_bytes))
    steps.append(Packet('lan_down', 4 + 8 * k, deliver=k))
    return tuple(steps)


class _Live(Engine):
    def __init__(self, data, cfg, prices, act, feedback_bytes):
        # Let Engine draw Paths from its usual shuffled deck. Turn a draw into
        # a private program on arrival, even if the same path is already live.
        super().__init__(data, cfg, prices)
        self.act = act
        self.feedback_bytes = feedback_bytes
        self.states = {}

    def advance(self, req):
        if not req.pos:
            path = req.plan
            self.states[req.rid] = _State(path)
            prompt = 8 * path.prompt_len + (8 if path.temp else 0)
            req.plan = Program('E', path.index, path.temp, 'pgpe', len(path.target),
                               path.prompt_len + LIMIT + 16, (Packet('lan_up', prompt, 1),), False)
        elif req.pos == len(req.plan.steps):
            # Setup arrived, or the previous round's LAN delivery was credited.
            self.begin_round(req)
        super().advance(req)

    def confirmed(self, req, n):
        # Our steps end at the *current* LAN delivery. Engine's length-based
        # release is correct only if this is also the last round of the request.
        if req.delivered + req.plan.steps[-1].deliver == req.plan.tokens:
            super().confirmed(req, n)
        else:
            self.received(req, n)

    def begin_round(self, req):
        state = self.states[req.rid]
        path, plan, t = state.path, req.plan, req.delivered
        little, draft = path.little[t], path.draft[t]
        # Device waits already include admission. Snapshot once per round,
        # after all of the previous round's forwards and both return links.
        l, i, m = self.act(LIMIT - t, little, draft, state.feedback,
                           req.edge_wait - state.edge_wait, req.cloud_wait - state.cloud_wait)
        state.edge_wait, state.cloud_wait = req.edge_wait, req.cloud_wait
        if not (1 <= l <= len(little) and 0 <= i <= l and i < m <= min(15, len(draft))):
            raise ValueError('Inconsistent adaptive window')
        a = 0
        while a < m and t + a < plan.tokens and draft[a][0] == path.target[t + a]:
            a += 1
        k = min(a + 1, plan.tokens - t)
        state.feedback = .7 * state.feedback + .3 * (a / m)
        prefix = path.prompt_len + t
        steps = _steps(prefix, state.end_kv, state.edge_kv, prefix - 1 if t else 0,
                       l, i, m, k, t + k == plan.tokens, 0 if t else plan.steps[0].size,
                       self.feedback_bytes)
        req.plan = Program(plan.arm, plan.index, plan.temp, plan.window, plan.tokens,
                           plan.reserve, plan.steps + steps, False)
        # After both rollbacks, no proposer may retain the final committed ID.
        state.end_kv = prefix + min(l - 1, i, k - 1)
        state.edge_kv = prefix + min(m - 1, k - 1)
        state.rounds += 1
        state.little += l
        state.inner += i
        state.tail += m - i - 1
        state.sent += m
        state.immediate += m == i + 1


def simulate(data: list[Paths], cfg: Config, prices: SinglePrices, act, *,
             feedback_bytes=0) -> tuple[Result, dict[str, int]]:
    """Replay an online policy; count full trajectories of measured completions.

    act(remaining, little, draft, feedback, edge_wait_ms, cloud_wait_ms) returns
    (little length, inner matches, sent length). Only the edge can use the EMA
    and waits. Extra bytes travel in each WAN reply, never on the LAN.
    """
    if type(feedback_bytes) is not int or feedback_bytes < 0:
        raise ValueError('feedback_bytes must be a nonnegative integer')
    engine = _Live(data, cfg, prices, act, feedback_bytes)
    result = engine.run()
    cohort = [engine.states[r.rid] for r in result.completed]
    stats = {key: sum(getattr(s, key) for s in cohort)
             for key in ('rounds', 'little', 'tail', 'sent', 'immediate', 'inner')}
    return result, stats
