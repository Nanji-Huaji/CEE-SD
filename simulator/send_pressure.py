"""First-round send override with a single edge's local reservation ledger."""
from dataclasses import dataclass

from .engine import Engine
from .protocol import Forward, Packet
from .window_rl import Policy, rollout
from .windows import LIMIT, Replay, Rule, decide


@dataclass(frozen=True, slots=True)
class Load:
    # Counts in KV tokens except for 'others', a count of requests. Queued
    # packets are already ahead of a new send, even before serialization.
    flying: int
    queued: int
    own: int
    others: int
    other_tokens: int
    capacity: int

    def trigger(self, mode):
        ahead = self.flying + self.queued + self.own
        contested = self.others > 0 and ahead + self.other_tokens > self.capacity
        if mode == 'off':
            return False
        if mode == 'fixed0':
            return True
        if mode == 'full':
            return ahead > self.capacity
        if mode == 'contest':
            return contested
        if mode == 'slot':
            return contested and ahead <= self.capacity
        raise ValueError('Unknown pressure mode')


@dataclass(frozen=True, slots=True)
class _SendFirst:
    policy: Policy

    def act(self, remaining, little, draft, feedback):
        if remaining == LIMIT:
            return decide(Rule(self.policy.little, 0), remaining, little, draft)
        return self.policy.act(remaining, little, draft, feedback)


@dataclass(frozen=True, slots=True)
class Fork:
    normal: Replay
    early: Replay
    cut: int
    original_tail: int


def prepare(path, policy):
    """Compile both entire trajectories, including independent feedback and KV rollback."""
    if policy.dynamic_end:
        raise ValueError('Expected frozen rl_send')
    normal = rollout(path, policy)
    early = rollout(path, _SendFirst(policy))
    # Setup, little end calls, LAN upload, then the first edge verification.
    cut = policy.little + 3
    a, b = normal.plan, early.plan
    first_upload = next(j for j, op in enumerate(a.steps)
                        if isinstance(op, Packet) and op.link == 'wan_up')
    d = first_upload - cut
    if not (a.reserve == b.reserve == path.prompt_len + LIMIT + 16
            and a.tokens == b.tokens == len(path.target)
            and a.steps[:cut] == b.steps[:cut]
            and b.steps[cut-1] == Forward('edge', 'verify', 0, path.prompt_len + policy.little)
            and isinstance(b.steps[cut], Packet) and b.steps[cut].link == 'wan_up'
            and 0 <= d <= 9 and a.steps[first_upload].size == b.steps[cut].size + 8*d
            and (d or normal == early)):
        raise ValueError('Different common prefix, reservation or first send')
    return Fork(normal, early, cut, d)


@dataclass(slots=True)
class Event:
    load: Load
    trigger: bool
    decision_ms: float
    original_tail: int  # counterfactual, used for post-run accounting only
    enqueue_ms: float | None = None
    start_ms: float | None = None
    ack_ms: float | None = None


class PressureEngine(Engine):
    """Only the edge observes the LAN setup, its own WAN sends and their replies."""

    def __init__(self, forks, cfg, prices, mode):
        if cfg.edges != 1:
            raise ValueError('Reservation estimator assumes a single edge')
        super().__init__([p.normal.plan for p in forks], cfg, prices)
        self.mode = mode
        self.forks = {id(p.normal.plan): p for p in forks}
        self.replays = {id(r.plan): r for p in forks for r in (p.normal, p.early)}
        self.log = {}
        self.pending = {}
        self.pending_tokens = self.queued = self.flying = 0

    def received(self, req, n):
        if req.pos == 1:  # prompt arrived over LAN, not when the end user started
            self.pending[req.rid] = req.plan.reserve
            self.pending_tokens += req.plan.reserve
        super().received(req, n)

    def gpu_done(self, name, batch):
        if name == 'edge0' and not batch[0].op.kv:  # isolated first verification
            req, = batch
            own = self.pending[req.rid]
            load = Load(self.flying, self.queued, own, len(self.pending)-1,
                        self.pending_tokens-own, self.cfg.cloud_kv)
            trigger = load.trigger(self.mode)
            # No plan, completion marker or output length is exposed to trigger().
            fork = self.forks[id(req.plan)]
            if req.pos != fork.cut or req.delivered or req.rid in self.log:
                raise ValueError('Expected the first verify completion')
            self.log[req.rid] = Event(load, trigger, self.now, fork.original_tail)
            if trigger:
                req.plan = fork.early.plan
        super().gpu_done(name, batch)

    def send(self, req, packet, callback):
        if packet.link == 'wan_up' and not req.delivered:
            slots = self.pending.pop(req.rid)
            self.pending_tokens -= slots
            self.queued += slots
            self.log[req.rid].enqueue_ms = self.now
            begin = max(self.now, self.lanes.get((req.edge, packet.link), 0.))
            if begin == self.now:
                self._start(req.rid, slots)
            else:
                self.schedule(begin, self._start, req.rid, slots)
        super().send(req, packet, callback)

    def _start(self, rid, slots):
        self.queued -= slots
        self.flying += slots
        self.log[rid].start_ms = self.now

    def confirmed(self, req, n):
        # Same terminal-reply test as Engine.confirmed, *only* on delivery to
        # the edge. Cloud GPU completion and cloud admission are never observed.
        if req.pos + 1 == len(req.plan.steps):
            self.flying -= req.plan.reserve
            self.log[req.rid].ack_ms = self.now
        super().confirmed(req, n)
