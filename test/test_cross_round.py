"""Causality, wire and private-device checks for cross-round Little."""
from dataclasses import replace

import pytest

from simulator.cross_round import CrossRound, Look
from simulator.drift import Shock, shocks
from simulator.slots import Slots
from simulator.windows import Paths, LIMIT

study = pytest.importorskip('experiments.exp.cross_round_20261219.study')


@pytest.fixture(scope='module', autouse=True)
def setup_prices():
    study.init()


def example(n=128, wrong=()):
    ids = tuple(range(n))
    def seq(width, bad):
        return tuple(tuple((i + j + (1000 if i + j in bad else 0), .95) for j in range(width))
                     for i in ids)
    return Paths(101, 332, 0., ids, seq(5, wrong), seq(15, ()))


def run(paths, look, bandwidth='r150', speed=1.):
    clock = Shock('wan', (bandwidth,), (1.,), (0, 0, 0, 0))
    s = study.s
    prices = s.prices()
    prices.base_end *= speed
    e = study.Ahead(paths, prices, s.S, clock, s.ARMS['batch5'], look=look, record=True)
    rows = e.run()
    e.audit(rows)
    return e, rows


def test_default_is_exact_frozen_timeline():
    s = study.s
    paths, seq = next(s.groups(study.peer.PANEL, 64, 71977))
    args = paths, s.P, s.S, shocks('mix', seq), s.ARMS['batch5']
    baseline = study.peer.Current(*args, record=True)
    updated = study.Ahead(*args, record=True)
    a, b = baseline.run(), updated.run()
    updated.audit(b)
    s.audit(updated, b, paths)
    assert baseline.timeline == updated.timeline and baseline.actions == updated.actions
    for old, new in zip(a, b, strict=True):
        for k in ('finish', 'first', 'delivered', 'end_ms', 'extra_kv', 'calls', 'wan_bytes', 'lan_bytes'):
            assert getattr(old, k) == getattr(new, k)


def test_quota_matches_next_offer_not_hidden_eos():
    look = Look(5)
    for t in range(LIMIT):
        for m in range(1, min(11, LIMIT - t)):
            slot = type('Offer', (), {'t': t + m + 1})
            assert look.quota(t, m, .2, 0) == Slots.cap(slot, 5)
    with pytest.raises(ValueError):
        run([replace(example(), temp=.8)], look)
    for params in ({'depth': -1}, {'depth': 6}, {'limit': -5}, {'rule': 'clair'}):
        with pytest.raises(ValueError):
            Look(**params)


def test_no_future_lookup_or_bonus_reuse_on_miss():
    full = example()
    rejected = replace(full, target=(1000, *full.target[1:]))
    wrong = replace(full, target=(0, 1001, *full.target[2:]))
    def pre_events(engine):
        events = []
        for row in engine.events_log:
            if row[2] == 'reply':
                return events
            events.append(row)
    trials = [run([p], Look(5))[0] for p in (full, rejected, wrong, example(2))]
    assert all(pre_events(e) == pre_events(trials[0]) for e in trials[1:])
    f, miss, bonus, last = [e.flights[0, 0] for e in trials]
    assert f.ready == f.nxt.picked == 5 and f.nxt.t == 2 and f.attached
    assert miss.nxt.t == 1 and bonus.nxt.t == 2 and last.nxt is None
    for branch in (miss, bonus, last):
        assert branch.ready == 0 and not branch.attached and branch.received == branch.issued == 6
    assert not miss.nxt.picked and not bonus.nxt.picked
    # A late packet with a stale round handle cannot update another offer.
    before = f.nxt.arrived
    e = trials[0]
    e.proposal(e.finished[0], f.nxt)
    assert f.nxt.arrived == before


def test_no_reuse_control_pays_prediction_and_lan_even_on_last_round():
    p = example(2)
    e, (a,) = run([p], Look(5, reuse=False))
    _, (b,) = run([p], Look())
    assert a.rounds == b.rounds == 1 and a.calls == 6 and b.calls == 0
    assert a.end_ms == pytest.approx(6 * study.s.BASE_END)
    assert a.lan_bytes - b.lan_bytes == 4 + 8 + 6 * 12
    assert a.wan_bytes == b.wan_bytes and a.finish == b.finish
    assert not e.stats[0]['hits']
    d, _ = run([example()], Look(5, reuse=False))
    assert d.flights[0, 0].received == 6 and d.flights[0, 0].nxt.picked == 0


def test_late_root_never_delays_edge_and_charges_residual_busy():
    p = example(2)
    e, (a,) = run([p], Look(5), 'r10', 20.)
    _, (b,) = run([p], Look(), 'r10', 20.)
    assert a.finish == b.finish and a.calls == 1 and a.uploads == 0
    assert e.private_until[0] > a.finish and e.flights[0, 0].received == 0
    assert a.end_ms == pytest.approx(20 * study.s.BASE_END)
    e, _ = run([example()], Look(5), 'r10', 20.)
    assert e.flights[0, 0].nxt.picked == 0
    calls = [(at, ms) for at, _, act, _, ms in e.events_log if act in ('normal', 'pre')]
    assert all(t + ms <= t2 for (t, ms), (t2, _) in zip(calls, calls[1:]))


@pytest.mark.parametrize('limit', [0., 13., 600., 1200., float('inf')])
def test_spending_and_device_serialization(limit):
    e, rows = run(study.peer.PANEL, Look(5, limit=limit), 'r10')
    until = [0.] * len(rows)
    charged = [0.] * len(rows)
    for at, rid, action, _, amount in e.events_log:
        if action in ('pre', 'normal'):
            assert until[rid] <= at
            charged[rid] += amount
            until[rid] = at + amount
    for r in rows:
        assert charged[r.rid] == r.end_ms <= limit and not r.waits
    if not limit:
        assert not sum(r.used + r.calls for r in rows)
    if limit == float('inf'):
        assert sum(c['hits'] for c in e.stats) > 0
        assert any(f.done < f.depth + 1 and f.attached for f in e.flights.values())
