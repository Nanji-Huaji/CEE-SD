"""Ablations must pay for every launch, message and Little step."""
from dataclasses import replace

import pytest

from simulator.cross_round import Look
from simulator.drift import Shock, shocks
from simulator.verify_first import Gate, VerifyFirst, price_ratio
from simulator.windows import Paths

spark = pytest.importorskip('experiments.exp.spark_20261219.replay')
s, t = spark.s, spark.t


class Trial(t.peer.Link, VerifyFirst):
    pass


@pytest.fixture(scope='module', autouse=True)
def price_table():
    spark.init(spark.ROOT/'run/hybrid.json')
    yield
    t.init()


def run(paths, gate, *, network='r50', seed=None, look=Look(5)):
    env = shocks('mix', seed) if seed else Shock('wan', (network,), (1.,), (0, 0, 0, 0))
    e = Trial(paths, s.P, s.S, env, s.ARMS['batch5'], gate=gate, look=look,
              score=s.get(s.OLD/'model.json')['logit'], record=True)
    rows = e.run()
    e.audit(rows)
    return e, rows


def example(bad=(), n=128):
    ids = tuple(range(n))
    def seq(size, incorrect):
        return tuple(tuple((i + j + (1000 if i + j in incorrect else 0), .99)
                           for j in range(size)) for i in ids)
    return Paths(101, 332, 0., ids, seq(5, bad), seq(15, ()))


def test_unchanged_open():
    paths, seq = next(s.groups(t.VALID*6, 64, 2719))
    old = t.Ahead(paths, s.P, s.S, shocks('mix', seq), s.ARMS['batch5'], look=Look(5), record=True)
    expected = old.run()
    new, actual = run(paths, Gate(), seed=seq)
    assert old.timeline == new.timeline and old.actions == new.actions
    assert old.events_log == new.events_log
    for r, v in zip(expected, actual, strict=True):
        assert (r.finish, r.first, r.end_ms, r.rounds, r.sent) == (v.finish, v.first, v.end_ms, v.rounds, v.sent)


@pytest.mark.parametrize('mode,cap', [('once', 0), ('cap1', 1), ('cap2', 2)])
def test_per_round_cap_and_extension_credit(mode, cap):
    e, (r,) = run([example(bad=range(128))], Gate(mode), network='r150')
    counts = {}
    for rid, start, width, more, at in e.actions:
        counts[start] = counts.get(start, 0) + int(more)
    assert max(counts.values()) == cap and counts[0] == 0
    assert r.rounds == len(counts) and e.tally['earned'] == e.tally['paid'] == sum(counts.values())
    assert r.delivered == 128 and r.matched == 0


@pytest.mark.parametrize('n', range(1, 6))
@pytest.mark.parametrize('net', ['r10', 'r150'])
def test_wait_only_for_legal_candidates(n, net):
    a, b = example(), example(bad=range(128), n=127)
    e, rows = run([a, b], Gate('once', minimum=n), network=net)
    assert all(size >= min(n, cap) and size == arrived for _, _, _, cap, arrived, size, _ in e.receipts)
    assert rows[1].wait_ms > 0 and e.tally['delayed'] > 0
    # A full five-token carry at WAN confirmation must not wait for another upload.
    f = e.flights[0, 0]
    if net == 'r150':
        assert f.aligned and f.ready == 5 and f.nxt.picked == 5
    assert not e.flights[1, 0].aligned and not e.flights[1, 0].ready
    assert all(r.sent - r.matched == r.rounds for r in rows)
    assert len(e.actions) == sum(r.rounds for r in rows)


def test_no_future_branch_or_target_in_decision():
    path = example(bad=range(128))
    other = replace(path, target=(*path.target[:2], 12345, *path.target[3:]))
    first = []
    for p in (path, other):
        e, _ = run([p], Gate('price', .4, 2))
        first.append([a for a in e.actions if a[1] == 2])
    assert first[0] and first[0] == first[1] and first[0][0][3]
    # The proposed extension is invisible until its own forward has finished.
    draft = list(path.draft)
    draft[2] = (draft[2][0], (9999, .01), *draft[2][2:])
    e, _ = run([replace(path, draft=tuple(draft))], Gate('price', .4, 2))
    assert next(a for a in e.actions if a[1] == 2) == first[0][0]


def test_price_monotonicity_and_invalid_wait():
    def cost(blocks=0, cloud=20, net='r50'):
        return price_ratio(20., 26., blocks, cloud, net, 3)
    assert cost(2) > cost(1) > cost() > cost(cloud=100)
    assert cost(net='r10') > cost() > cost(net='r150')
    with pytest.raises(ValueError):
        run([example()], Gate(minimum=1), look=Look(5, limit=600.))
    for args in [('once', .1), ('price', 0), ('original', 0, 6), ('peek', 0)]:
        with pytest.raises(ValueError):
            Gate(*args)
