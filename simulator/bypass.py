"""Paid handoff between greedy SpecEdge-L and verify-first on one event clock."""
from collections import Counter
from dataclasses import dataclass, field

from .drift import LINKS
from .little_race import Live, Plan, LittleRace
from .protocol import Forward, Packet
from .slots import ahead
from .verify_first import VerifyFirst, Gate
from .windows import LIMIT


@dataclass(frozen=True, slots=True)
class Route:
    mode: str
    capacity: int = 64
    cut: int = 0
    dwell: int = 2
    width: int = 4

    def __post_init__(self):
        if (self.mode not in ('direct', 'edge', 'request', 'split', 'round', 'exit', 'cold')
                or not 1 <= self.capacity <= 64 or self.dwell < 1 or self.width not in (3, 4, 5)):
            raise ValueError('Invalid route')


@dataclass(slots=True)
class Session:
    # Membership, not a second request. The original Live owns all KV quotas.
    on_edge: bool = False
    resident: bool = False
    saved_t: int = 0
    stay: int = 0
    edge_yield: float = 3.25
    direct_yield: float = 3.25
    returning: bool = False
    carry: int = 0
    steps: int = 0
    pending: int = 0
    counts: Counter = field(default_factory=Counter)


def preference(step_ms, rtt, edge_yield, direct_yield):
    return 2.5 * (step_ms - 10.4906191) + .18 * (rtt - 50) + 10 * (edge_yield - direct_yield)


class Bypass(VerifyFirst):
    """Use the shared integrated Link mixin before this class for the WAN.

    Route decisions read only local history and delayed telemetry. End asks for
    admission; only Spark sees its own FIFO. The cloud has one persistent KV
    reservation per request, independent of how many times the sender changes.
    """
    def __init__(self, *args, route, **kwargs):
        super().__init__(*args, gate=Gate('price', 1.2), **kwargs)
        self.route = route
        self.sessions = [Session() for _ in self.plans]
        self.leases = set()
        self.peak_leases = 0
        self.moves = [] if self.actions is not None else None
        if self.cfg.batch_tokens < self.cfg.batch * 16:
            raise ValueError('Cached handoffs require capacity for queries up to 16')

    def signal(self, r):
        h = self.sessions[r.rid]
        net, _, scale = self.observe(r)
        return preference(self.prices.base_end * scale, LINKS[net][1], h.edge_yield, h.direct_yield)

    def enter(self, r, initial):
        p = self.route
        if initial:
            return p.mode == 'split' or (p.mode != 'direct' and self.signal(r) >= p.cut)
        h = self.sessions[r.rid]
        if (p.mode not in ('round', 'cold') or h.stay < p.dwell
                or h.carry or LIMIT - r.delivered < 12):
            return False
        warm = h.resident and r.plan.path.prompt_len + r.delivered - r.edge_kv <= 11
        return self.signal(r) >= p.cut + (2 if warm else 6)

    def leave(self, r):
        if self.route.mode not in ('round', 'cold', 'exit'):
            return False
        h = self.sessions[r.rid]
        queue = self.devices['edge0'].queue
        return h.stay >= self.route.dwell and (
            self.signal(r) < self.route.cut - 5 or ahead(queue, self.cfg.batch) >= 2)

    def arrive(self, user):
        r = Live(self.sent, user, 0, Plan(self.deck.pop()), self.now)
        self.sent += 1
        if self.route.mode == 'edge':
            self.leases.add(r.rid)
            self.peak_leases = max(self.peak_leases, len(self.leases))
            self.start_edge(r)
        elif self.enter(r, True):
            self.ask(r)
        else:
            self.direct(r)

    def control(self, r, link, size, cb):
        self.sessions[r.rid].counts['control_bytes'] += size
        self.send(r, Packet(link, size), cb)

    def ask(self, r):
        self.sessions[r.rid].counts['asks'] += 1
        self.control(r, 'lan_up', 12, self.admission)

    def admission(self, r, _):
        assert r.rid not in self.leases
        room = len(self.leases) < self.route.capacity
        if self.route.mode == 'split':
            # Arrival order is the request ID, even when an early request ends.
            room = r.rid < self.route.capacity
        else:
            dev = self.devices['edge0']
            # With no queued work, dispatch has not yet parked an occupied GPU.
            # Admit using only the local busy flag, never its remaining duration.
            reserved = not dev.busy and self.shock.blocked(self.now, 'edge0') > 1e-7
            # The request carries its current prefix length. A new prefill
            # cannot join even a partially filled tail of cached rows.
            warm = self.sessions[r.rid].resident and r.plan.path.prompt_len + r.delivered - r.edge_kv <= 11
            blocked = ahead(dev.queue, self.cfg.batch) if warm else bool(dev.queue)
            room = room and not reserved and 'edge0' not in self.park and not blocked
        if room:
            self.leases.add(r.rid)
            self.peak_leases = max(self.peak_leases, len(self.leases))
        else:
            self.sessions[r.rid].counts['denied'] += 1
        self.control(r, 'lan_down', 4, lambda req, _: self.start_edge(req) if room else self.direct(req))

    def release_edge(self, r):
        h = self.sessions[r.rid]
        assert h.resident
        d = self.devices['edge0']
        d.release(r)
        d.admit(self.now)
        self.dirty.add('edge0')
        h.resident = False
        r.edge_kv = 0

    def start_edge(self, r):
        h = self.sessions[r.rid]
        assert not h.on_edge and r.rid in self.leases and not h.pending
        h.on_edge, h.stay = True, 0
        t = r.delivered
        r.slot = self.new_slot(t)
        if not t:
            h.counts['started_edge'] += 1
            # Initial prompt exchange uses one full LAN RTT, as in LittleRace.
            h.counts['control_bytes'] += r.plan.prompt
            self.send(r, Packet('lan_up', r.plan.prompt, 1), self.setup)
            return
        # Only entered on a direct miss, never consume an unobserved branch.
        assert not h.carry and self.now >= self.private_until[r.user]
        h.counts['to_edge'] += 1
        h.returning = True
        base = r.plan.path.prompt_len + t
        # Even the no-KV control retains the last confirmed token IDs.
        ids = t - h.saved_t if h.saved_t else base
        assert ids > 0
        h.counts['sync_ids'] += ids
        if h.resident and base - r.edge_kv > 11:
            self.release_edge(r)
            h.counts['long_gap'] += 1
        if h.resident:
            gap = base - r.edge_kv
            assert 1 <= gap <= 11
            h.counts['warm'] += 1
            h.counts['warm_gap'] += gap
        else:
            h.counts['rebuild'] += 1
            h.counts['rebuild_ids'] += base
        # Spark already has the resident prefix IDs even on a long-gap rebuild.
        r.slot.cap = self.cap(r.slot, 5)
        self.control(r, 'lan_up', 4 + 8 * ids, self.setup)
        self.little(r, r.slot)

    def setup(self, r, n):
        h = self.sessions[r.rid]
        assert h.on_edge and (h.resident == bool(r.edge_kv))
        h.resident = True
        super().setup(r, n)

    def pick(self, r, length):
        h = self.sessions[r.rid]
        if not h.returning:
            return super().pick(r, length)
        # Override the old <=7 invariant only for the first row after re-entry.
        # LittleRace computes the actual width including every missing KV token.
        h.returning = False
        LittleRace.pick(self, r, length)
        assert length <= 5 and 1 <= r.op.q <= (16 if r.op.kv else 576)
        self.log(r, 'sync_pick', r.slot.t, r.op.q)

    def enqueue(self, r, op):
        # LittleRace.confirmed normally enqueues the next E row before commit
        # reaches End. A handoff is instead launched by the LAN commit callback.
        if op is None and not self.sessions[r.rid].on_edge:
            return
        super().enqueue(r, op)

    def tagged(self, r, link, size, callback, tag):
        if link == 'lan_down' and size > 4:
            old, nxt, k = tag
            h = self.sessions[r.rid]
            assert h.on_edge and h.resident and old.t + k <= LIMIT
            h.counts['e_rounds'] += 1
            h.counts['e_sent'] += r.m
            h.counts['e_tokens'] += k
            h.stay += 1
            h.edge_yield = .65 * h.edge_yield + .35 * k
            if self.moves is not None:
                self.moves.append((r.rid, old.t, 'E', r.m, k, self.now))
            if nxt is None:
                self.leases.remove(r.rid)
                h.resident = False  # released by LittleRace.confirmed
            elif self.leave(r):
                self.leases.remove(r.rid)
                h.on_edge, h.stay, h.saved_t = False, 0, nxt.t
                h.counts['to_direct'] += 1
                self.active -= 1
                if self.route.mode == 'cold':
                    self.release_edge(r)
        super().tagged(r, link, size, callback, tag)

    def commit(self, r, payload):
        h = self.sessions[r.rid]
        if h.on_edge:
            return super().commit(r, payload)
        old, nxt, k = payload
        assert nxt is r.slot and old.t == r.delivered and nxt
        f = self.flights.get((r.rid, old.t))
        if f:
            assert f.confirmed and not f.attached
            f.committed = True
            if f.done and not f.received:
                self.resolve(r, f)
        # Only finished proposals can carry. An in-flight call remains billed
        # and blocks the next private launch even if its output is discarded.
        p = r.plan.path
        h.carry = 0
        if f and f.issued:
            if f.aligned and f.done:
                h.carry = min(self.route.width, LIMIT - nxt.t - 1, f.done - 1)
            r.end_kv = p.prompt_len + nxt.t + h.carry - 1
        else:
            r.end_kv = self.retained(r, old, p.target[old.t:nxt.t])
        h.counts['handoff_carry'] += h.carry
        h.counts['carry_ready'] += f.ready if f else 0
        if r.first is None:
            r.first = self.now
        r.delivered += k
        self.tokens += k
        r.slot = None
        self.direct(r)

    def direct(self, r):
        h = self.sessions[r.rid]
        assert not h.on_edge and not h.pending and r.rid not in self.leases
        if self.now < self.private_until[r.user]:
            self.schedule(self.private_until[r.user], self.direct, r)
            return
        t = r.delivered
        r.m = min(self.route.width, LIMIT - t - 1)
        ahead_n = min(self.route.width, max(0, LIMIT - t - r.m - 2))
        h.steps = 1 + ahead_n if ahead_n else 0
        fresh = r.m - h.carry
        assert fresh >= 0 and (not h.carry or r.end_kv == r.plan.path.prompt_len + t + h.carry - 1)
        self.draft(r, fresh, r.plan.path.prompt_len + t + h.carry, self.submit)

    def draft(self, r, count, prefix, callback):
        if not count:
            callback(r)
            return
        h = self.sessions[r.rid]
        extra = max(0, prefix - max(r.end_kv, r.plan.path.prompt_len) - 1)
        end = self.now
        for i in range(count):
            # Like the SpecEdge reference, the whole block is non-preemptive.
            # The private clock is not exposed to any admission decision.
            ms = self.prices.base_end * self.shock.scale(end, r.user)
            if not i:
                ms += self.fee * extra
            end += ms
            r.end_ms += ms
            h.counts['d_ms'] += ms
        r.calls += count
        h.counts['d_calls'] += count
        r.end_kv = prefix + count - 1
        self.private_until[r.user] = end
        self.schedule(end, callback, r)

    def submit(self, r):
        h = self.sessions[r.rid]
        t = r.delivered
        r.rounds += 1
        r.sent += r.m
        h.pending = 1 + int(bool(h.steps))
        h.counts['d_rounds'] += 1
        h.counts['d_sent'] += r.m
        self.send(r, Packet('wan_up', 8*r.m + (0 if t else r.plan.prompt)), self.check_direct)
        if h.steps:
            self.draft(r, h.steps, r.plan.path.prompt_len + t + r.m, self.join)

    def check_direct(self, r, _):
        p, t = r.plan.path, r.delivered
        a = 0
        while a < r.m and t+a < len(p.target) and p.little[t+a][0][0] == p.target[t+a]:
            a += 1
        r.a, r.k = a, min(a+1, len(p.target)-t)
        base = p.prompt_len + t
        kv = base-1 if t else 0
        self.enqueue(r, Forward('cloud', 'verify', kv, base+r.m-kv, t+r.k == len(p.target)))

    def advance(self, r):
        if self.sessions[r.rid].on_edge:
            return super().advance(r)
        assert r.op.device == 'cloud'
        self.send(r, Packet('wan_down', 8*(r.a+1)), self.join)

    def join(self, r, _=None):
        h = self.sessions[r.rid]
        h.pending -= 1
        if h.pending:
            assert h.pending == 1
            return
        p, t = r.plan.path, r.delivered
        h.counts['d_down'] += 8*(r.a+1)
        h.counts['d_tokens'] += r.k
        h.stay += 1
        h.direct_yield = .65 * h.direct_yield + .35 * r.k
        if self.moves is not None:
            self.moves.append((r.rid, t, 'D', r.m, r.k, self.now))
        if r.first is None:
            r.first = self.now
        r.delivered += r.k
        self.tokens += r.k
        if r.delivered == r.plan.tokens:
            if h.saved_t:
                self.control(r, 'lan_up', 4, self.close_edge)
            else:
                self.complete(r)
            return
        aligned = h.steps and r.a == r.m and p.little[t+r.m][0][0] == p.target[t+r.m]
        h.carry = h.steps-1 if aligned else 0
        if not aligned:
            r.end_kv = min(r.end_kv, p.prompt_len+t+r.a)
        if self.enter(r, False):
            self.ask(r)
        else:
            self.direct(r)

    def close_edge(self, r, _):
        if self.sessions[r.rid].resident:
            self.release_edge(r)
        self.sessions[r.rid].counts['close'] += 1
        self.control(r, 'lan_down', 4, lambda req, _: self.complete(req))

    def audit(self, rows):
        assert not self.leases and not self.pending and not self.deferred
        assert self.route.mode == 'edge' or self.peak_leases <= self.route.capacity
        assert all(f.committed and f.done == f.issued and f.received <= f.done for f in self.flights.values())
        erounds = ecalls = 0
        for r, h, st in zip(rows, self.sessions, self.stats, strict=True):
            c = h.counts
            assert not (h.resident or h.pending or h.returning or r.waits)
            assert c['started_edge'] + c['to_edge'] - c['to_direct'] == int(h.on_edge)
            assert c['warm'] + c['rebuild'] == c['to_edge']
            assert c['e_tokens'] + c['d_tokens'] == r.delivered == r.plan.tokens
            assert c['e_rounds'] + c['d_rounds'] == r.rounds
            assert c['e_sent'] + c['d_sent'] == r.sent
            assert r.wan_bytes == r.plan.prompt + 8*r.sent + 12*c['e_rounds'] + c['d_down']
            assert c['control_bytes'] == (16*c['asks'] + c['started_edge']*r.plan.prompt + 8*c['close']
                                          + 4*c['to_edge'] + 8*c['sync_ids'])
            assert r.lan_bytes == (c['control_bytes'] + 8*c['e_tokens'] + 4*(c['e_rounds']+r.stops)
                                    + 12*(r.uploads+st['root_packets']) + st['hint_bytes'])
            assert r.calls == c['d_calls'] + st['normal'] + st['pre']
            assert abs(r.end_ms - c['d_ms'] - st['normal_ms'] - st['pre_ms']) < 1e-7
            assert 0 <= r.matched <= r.used <= r.offered <= r.uploads
            assert st['early_match'] <= st['taken'] == st['ready'] - c['carry_ready']
            assert st['hits'] <= st['root_packets'] <= st['roots'] <= st['hints'] <= c['e_rounds']
            erounds += c['e_rounds']
            ecalls += c['e_sent'] - r.matched
        assert self.tokens == sum(r.delivered for r in rows)
        assert ecalls == erounds + self.tally['paid'] == erounds + sum(self.tally[f'more{i}'] for i in range(3))
        assert ecalls == sum(b*n for b,n in self.devices['edge0'].histogram.items())
        assert sum(r.rounds for r in rows) == sum(b*n for b,n in self.devices['cloud'].histogram.items())
        if self.route.mode == 'edge':
            super().audit(rows)
