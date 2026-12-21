"""Controls for paid Edge extensions after the first batched verification.

The decision interface has no access to the next proposal or to target IDs.
Admission may be deferred before joining the FIFO; it never holds a GPU slot.
"""
from dataclasses import dataclass
from math import inf, isfinite

from .cross_round import CrossRound, Look
from .drift import LINKS
from .edge_commit import predict
from .slots import ahead


@dataclass(frozen=True, slots=True)
class Gate:
    mode: str = 'original'
    cut: float = 0.
    minimum: int = 0

    def __post_init__(self):
        if self.mode not in ('original', 'once', 'cap1', 'cap2', 'fixed', 'price'):
            raise ValueError('Unknown continuation gate')
        if not isfinite(self.cut) or self.cut < 0 or ((self.cut > 0) != (self.mode in ('fixed', 'price'))):
            raise ValueError('A positive threshold is required only for predicted gates')
        if type(self.minimum) is not int or not 0 <= self.minimum <= 5:
            raise ValueError('Only 0..5 Little proposals can be required')


def price_ratio(cached_ms, past_edge_ms, blocks, cloud_ms, network, length):
    """One extra launch relative to a nominal four-token renewal, in ms/ms."""
    bw, rtt = LINKS[network]
    edge = .8 * cached_ms * (1 + blocks) + .2 * past_edge_ms
    serial = (8 * (length + 1) + 12) * .008 / bw
    return 4 * edge / (3 * edge + rtt + cloud_ms + serial)


class VerifyFirst(CrossRound):
    def __init__(self, *args, gate=Gate(), score=None, look=Look(5), **kwargs):
        if gate.minimum and look.limit != inf:
            raise ValueError('Cannot require proposals under a finite Little budget')
        if gate.mode in ('fixed', 'price') and score is None:
            raise ValueError('Need a prefix-only estimator')
        super().__init__(*args, look=look, **kwargs)
        self.gate, self.score = gate, score
        self.deferred = {}
        if gate.mode == 'price':
            self.prior_cached = self.ecost = self.prices.lookup('edge', 'cached', 8, 384, 1)

    def enqueue(self, r, op):
        # Only a new, noninitial offer can wait. A paid extension never does.
        if op is None and r.slot.arrived < min(self.gate.minimum, r.slot.cap):
            assert r.slot.t and r.edge_kv and r.rid not in self.deferred
            self.deferred[r.rid] = (r.slot, self.now)
            return
        super().enqueue(r, op)

    def admit_ready(self, r):
        if r.rid not in self.deferred:
            return
        slot, start = self.deferred[r.rid]
        assert slot is r.slot and slot.picked < 0
        if slot.arrived >= min(self.gate.minimum, slot.cap):
            del self.deferred[r.rid]
            r.wait_ms += self.now - start
            self.tally['delayed'] += self.now > start
            super().enqueue(r, None)

    def proposal(self, r, slot):
        super().proposal(r, slot)
        if self.gate.minimum and slot is r.slot:
            self.admit_ready(r)

    def confirmed(self, r, n):
        # Observable on the return packet only. The initial forward generated
        # `inner + 1` proposals. Count *incremental* commitments, not matches.
        first = self.states[r.rid].inner + 1
        paid = r.m - first
        earned = max(0, r.k - first - 1)
        assert 0 <= earned <= paid
        self.tally['paid'] += paid
        self.tally['earned'] += earned
        self.tally['first_extra'] += paid > 0
        self.tally['first_earned'] += earned > 0
        super().confirmed(r, n)
        # CrossRound attaches an already arrived correct suffix after enqueue.
        if self.gate.minimum:
            self.admit_ready(r)

    def pick(self, r, length):
        assert length >= min(r.slot.cap, self.gate.minimum)
        self.tally['empty'] += bool(r.slot.t and not length)
        super().pick(r, length)

    def more(self, r, prefix, remaining):
        gate = self.gate
        if gate.mode == 'original':
            return super().more(r, prefix, remaining)
        m = len(prefix)
        if gate.mode == 'once' or not r.slot.t or m >= min(10, remaining - 1):
            return False
        if gate.mode in ('cap1', 'cap2'):
            paid = m - 1 - self.states[r.rid].inner
            assert 0 <= paid <= int(gate.mode[-1])
            return paid < int(gate.mode[-1]) and super().more(r, prefix, remaining)
        p = predict(self.score, prefix, remaining, 0.)
        blocks = ahead(self.devices['edge0'].queue, self.cfg.batch)
        threshold = gate.cut
        if gate.mode == 'price':
            threshold *= price_ratio(self.prior_cached, self.ecost, blocks, self.ccost, self.observe(r)[0], m)
        if p <= threshold:
            return False
        # Slots.gpu_done checks each predicted launch rank against the live FIFO.
        assert r.rid not in self.pending
        self.pending[r.rid] = (self.launches, blocks, self.now)
        self.tally['more' + str(min(2, blocks))] += 1
        return True

    def audit(self, rows):
        super().audit(rows)
        assert not self.deferred and not self.pending
        paid = sum(r.sent - r.matched - r.rounds for r in rows)
        assert self.tally['paid'] == paid and self.tally['earned'] <= paid
        assert 0 <= self.tally['first_earned'] <= self.tally['first_extra'] <= paid
        assert self.tally['earned'] - self.tally['first_earned'] <= paid - self.tally['first_extra']
        if self.gate.mode == 'once':
            assert not paid
        if not self.gate.minimum:
            assert not any(r.wait_ms for r in rows)
