"""One-round Little lookahead. Only touched by the greedy service replay.

The sender exposes m paid Edge IDs over a real LAN packet. Before the cloud
reply every off-path call has the same charge as an on-path call. The trace
need not have an ID for a wrong branch: such a branch is discarded wholesale.
"""
from collections import Counter
from dataclasses import dataclass
from math import inf

from .protocol import Packet
from .slots import Slots, ahead
from .windows import LIMIT


@dataclass(frozen=True, slots=True)
class Look:
    depth: int = 0           # how many candidates AFTER the guessed bonus
    rule: str = 'always'
    limit: float = inf       # total terminal busy ms per request, not wall time
    reuse: bool = True

    def __post_init__(self):
        if not 0 <= self.depth <= 5 or self.limit < 0 or self.rule not in (
                'always', 'short', 'safe', 'early'):
            raise ValueError('Unsupported cross-round policy')

    def quota(self, t, m, risk, blocks):
        # Only local, already computed Edge quantities. No future EOS or queue time.
        if ((self.rule == 'short' and m > 3) or (self.rule == 'safe' and risk > .45)
                or (self.rule == 'early' and blocks >= 1)):
            return 0
        future = t + m + 1
        return min(self.depth, max(1, LIMIT - future - 2)) if future < LIMIT - 1 else 0


@dataclass(slots=True)
class Flight:
    old: object
    m: int
    depth: int
    issued: int = 0           # counts the root too
    done: int = 0
    received: int = 0
    confirmed: bool = False   # at Edge
    committed: bool = False   # at terminal
    aligned: bool = False
    nxt: object = None
    ready: int = 0            # pre-positioned candidates at the WAN reply
    attached: bool = False    # terminal has attached the branch to the next offer


class CrossRound(Slots):
    def __init__(self, paths, prices, settings, shock, rule, *, look=Look(), **kwargs):
        if rule.end != 'five' or rule.edge != 'batch' or any(p.temp for p in paths):
            raise ValueError('Requires a greedy batch5 workload')
        super().__init__(paths, prices, settings, shock, rule, **kwargs)
        self.look = look
        self.flights = {}    # (request, starting prefix) -> outgoing prediction
        self.incoming = {}   # same key -> incoming prediction
        self.stats = [Counter() for _ in paths]
        self.events_log = [] if kwargs.get('record') else None

    def log(self, r, action, t, n=0):
        if self.events_log is not None:
            self.events_log.append((self.now, r.rid, action, t, n))

    def hint(self, r):
        # Send the hint only after all Edge proposals exist. It follows any
        # cancellation for this offer on the same downlink FIFO.
        t = r.slot.t
        blocks = ahead(self.devices['edge0'].queue, self.cfg.batch) if self.look.rule == 'early' else 0
        h = self.look.quota(t, r.m, self.states[r.rid].risk, blocks)
        if h:
            f = Flight(r.slot, r.m, h)
            self.flights[r.rid, t] = f
            stats = self.stats[r.rid]
            stats['hints'] += 1
            stats['hint_bytes'] += 4 + 8 * f.m
            self.log(r, 'hint', t, h)
            # Use a separate callback, not Slots.tagged (reserved for commits).
            super().send(r, Packet('lan_down', 4 + 8 * f.m), lambda req, _: self.predict(req, f))

    def duration(self, r, extra):
        ms = self.prices.base_end * self.shock.scale(self.now, r.user)
        return ms * (1 + self.fee / ms * extra)

    def charge(self, r, t, extra, proactive):
        assert self.now >= self.private_until[r.user]
        ms = self.duration(r, extra)
        stats = self.stats[r.rid]
        if r.end_ms + ms > self.look.limit:
            stats['denied'] += 1
            return False
        r.end_ms += ms
        r.calls += 1
        r.extra_kv += extra
        self.private_until[r.user] = self.now + ms
        stats['pre_ms' if proactive else 'normal_ms'] += ms
        stats['pre' if proactive else 'normal'] += 1
        self.log(r, 'pre' if proactive else 'normal', t, ms)
        return True

    def little(self, r, s):
        """Same post-commit rule as Slots, with a non-preemptive spending limit."""
        if s.cancelled or not s.cap or s.started >= s.cap:
            return
        if self.now < self.private_until[r.user]:
            self.schedule(self.private_until[r.user], self.little, r, s)
            return
        p = r.plan.path
        base = p.prompt_len + s.t
        extra = 0 if s.started else max(0, base - max(p.prompt_len, r.end_kv) - 1)
        if self.charge(r, s.t, extra, False):
            if not s.started:
                r.end_kv = base
            s.started += 1
            self.schedule(self.private_until[r.user], self.little_done, r, s)

    @staticmethod
    def retained(r, s, tokens):
        """KV after rolling an old Little stream back onto an observed suffix."""
        if not s.started:
            return r.end_kv
        p = r.plan.path
        i = 0
        while i < min(len(tokens), s.started - 1) and p.little[s.t][i][0] == tokens[i]:
            i += 1
        return p.prompt_len + s.t + i

    def predict(self, r, f):
        if f.committed:
            return
        if self.now < self.private_until[r.user]:
            self.schedule(self.private_until[r.user], self.predict, r, f)
            return
        assert f.old.cancelled or f.old.started == f.old.cap
        t = f.old.t
        extra = 0
        if not f.issued:
            p = r.plan.path
            ids = [token for token, _ in p.draft[t][:f.m]]
            kv = self.retained(r, f.old, ids)
            extra = max(0, p.prompt_len + t + f.m - max(p.prompt_len, kv) - 1)
        if self.charge(r, t, extra, True):
            f.issued += 1
            if f.issued == 1:
                self.stats[r.rid]['roots'] += 1
            self.schedule(self.private_until[r.user], self.predict_done, r, f)

    def predict_done(self, r, f):
        f.done += 1
        if f.committed:
            # An outstanding aligned candidate now belongs to the live offer.
            # On a miss its entire call was still billed, but it cannot upload.
            if f.attached:
                assert f.done > 1
                self.little_done(r, f.nxt)
            return
        if f.done == 1:
            self.stats[r.rid]['root_packets'] += 1
        else:
            r.uploads += 1
        self.log(r, 'upload', f.old.t, f.done)
        super().send(r, Packet('lan_up', 12), lambda req, _: self.receive(req, f))
        if f.issued < 1 + f.depth:
            self.predict(r, f)

    def receive(self, r, f):
        # LAN packets are FIFO; the root is always packet 1. Never attach to
        # another round, including a retry with coincidentally equal IDs.
        f.received += 1
        if f.confirmed and f.received == 1:
            self.resolve(r, f)
        if f.confirmed and f.aligned and f.received > 1 and self.look.reuse:
            self.proposal(r, f.nxt)

    @staticmethod
    def resolve(r, f):
        # No comparison until BOTH the reply and this observer's root exist.
        if f.nxt is not None and f.nxt.t == f.old.t + f.m + 1:
            p = r.plan.path
            u = f.nxt.t - 1
            f.aligned = p.little[u][0][0] == p.target[u]

    def confirmed(self, r, n):
        t = r.slot.t
        f = self.flights.get((r.rid, t))
        super().confirmed(r, n)
        if not f:
            return
        f.confirmed = True
        f.nxt = r.slot
        self.log(r, 'reply', t, r.k)
        if f.nxt is None:
            return
        self.incoming[r.rid, f.nxt.t] = f
        # Resolve equality only on the now-confirmed full Edge prefix. The
        # decision to launch/upload did not need this fact. No root packet,
        # no visible suffix: received=0/1 always exposes zero candidates.
        if r.a == f.m and r.k == f.m + 1:
            self.stats[r.rid]['full'] += 1
            if f.received:
                self.resolve(r, f)
        if f.aligned and self.look.reuse:
            f.ready = max(0, f.received - 1)
            assert f.ready <= f.nxt.cap
            f.nxt.arrived = f.ready
            if f.ready:
                f.nxt.latest = self.now
                self.stats[r.rid]['hits'] += 1
                self.stats[r.rid]['ready'] += f.ready

    def pick(self, r, length):
        f = self.incoming.get((r.rid, r.slot.t))
        if f and f.ready:
            assert f.aligned and f.received > 1 and f.nxt is r.slot and length >= f.ready
            stats = self.stats[r.rid]
            stats['taken'] += f.ready
            # Count matched early candidates after the Edge forward in advance().
        self.log(r, 'pick', r.slot.t, length)
        super().pick(r, length)

    def advance(self, r):
        rounds, before = r.rounds, r.matched
        super().advance(r)
        if r.matched > before:
            f = self.incoming.get((r.rid, r.slot.t))
            if f and f.ready:
                self.stats[r.rid]['early_match'] += min(f.ready, r.matched - before)
        if r.rounds > rounds and self.look.depth:
            self.hint(r)

    def commit(self, r, payload):
        old, nxt, k = payload
        f = self.flights.get((r.rid, old.t))
        if not f:
            return super().commit(r, payload)
        assert f.confirmed and f.nxt is nxt and old.t == r.delivered
        f.committed = True
        self.log(r, 'commit', old.t, k)
        if r.first is None:
            r.first = self.now
        r.delivered += k
        self.tokens += k
        if not nxt:
            assert r.delivered == r.plan.tokens
            self.complete(r)
            return
        p = r.plan.path
        if not f.issued:
            r.end_kv = self.retained(r, old, p.target[old.t:old.t + k])
        else:
            # A running root consumes the entire sent prefix. Its valid KV can
            # only be read after private_until. The correction is not in it.
            r.end_kv = p.prompt_len + nxt.t - 1
        if f.done and not f.received:
            self.resolve(r, f)
        if f.aligned and f.done >= 1 and self.look.reuse:
            f.attached = True
            nxt.started = f.issued - 1
            assert nxt.started <= nxt.cap
            if nxt.started:
                r.end_kv = p.prompt_len + nxt.t
            if f.done < f.issued:
                return  # predict_done() will finish or cancel this call
        self.little(r, nxt)

    def audit(self, rows):
        assert all(f.committed and f.done == f.issued and f.received <= f.done for f in self.flights.values())
        for r, st in zip(rows, self.stats, strict=True):
            assert r.calls == st['normal'] + st['pre'] and r.end_ms <= self.look.limit
            assert abs(r.end_ms - st['pre_ms'] - st['normal_ms']) < 1e-8
            assert st['early_match'] <= st['taken'] == st['ready'] <= st['pre'] - st['roots']
            assert st['hits'] <= st['root_packets'] <= st['roots'] <= st['hints'] <= r.rounds
            expected = (r.plan.prompt + 8 * r.delivered + 4 * (r.rounds + r.stops)
                        + 12 * (r.uploads + st['root_packets']) + st['hint_bytes'])
            assert r.lan_bytes == expected and not r.waits
            assert r.wan_bytes == r.plan.prompt + 8 * r.sent + 12 * r.rounds
            assert 0 <= r.matched <= r.used <= r.offered <= r.uploads <= r.calls
            assert r.used <= 5 * (r.rounds - 1) and r.delivered == r.plan.tokens
        edge = sum(n * b for n, b in self.devices['edge0'].histogram.items())
        cloud = sum(n * b for n, b in self.devices['cloud'].histogram.items())
        assert edge == sum(r.sent - r.matched for r in rows)
        assert cloud == sum(r.rounds for r in rows)
        assert edge == cloud + sum(self.tally['more' + str(i)] for i in range(3))
        assert self.tokens == sum(r.delivered for r in rows)
