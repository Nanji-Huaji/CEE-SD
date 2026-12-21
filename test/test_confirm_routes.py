"""Controls for the fresh-panel confirmation and its paired analyses."""
from collections import Counter
from statistics import fmean

import pytest

from tools import confirm_routes as cr
from tools.confirm_analysis import aggregate, invest, pick, score


def point(tps=100.,ttft=100.,lat=500.):
    return dict(system_tps=tps,p95_ttft_ms=ttft,p95_latency_ms=lat)


def test_strict_guard_and_no_tail_exceptions():
    ref = [point(),point()]
    assert cr.guard(ref,[point(102,102,510),point(102)])
    for x in (point(101),point(102,102.01),point(102,99,511)):
        assert not cr.guard(ref,[point(110),x])
    with pytest.raises(ValueError):
        cr.guard(ref,[])


def test_paired_draws_keep_both_temperatures():
    assert cr.sample(0)!=cr.sample(1)
    for j in range(cr.DRAWS):
        ids = cr.sample(j)
        assert len(ids)==128 and min(ids)>=0 and max(ids)<128
        assert ids[64:]==[i+64 for i in ids[:64]]
        assert len(Counter(ids))<128


def test_locked_and_new_table_not_conflated():
    for c in cr.CELLS:
        for value in [False,True]:
            rule = dict(ff=value)
            assert pick('locked',c,rule)==('FF' if c in cr.ORIGINAL else 'E')
            assert pick('risk',c,rule)==('F' if c in cr.ORIGINAL else 'E')
            assert pick('table',c,rule)==('FF' if value else 'E')


def test_individual_hindsight_is_not_best_constant_or_a_mean_of_rates():
    data = [dict(tokens=1,E=50.,FF=100.,E_ttft=30.,FF_ttft=40.),
            dict(tokens=100,E=300.,FF=200.,E_ttft=20.,FF_ttft=10.)]
    got = score(data,['FF','E'])
    assert got['best']==got['FF']
    assert got['best']['system_tps']==pytest.approx(101000/300)
    assert got['oracle']==dict(system_tps=404.,p95_ttft_ms=30.,p95_latency_ms=200.)
    assert got['context']['system_tps']==pytest.approx(101000/400)
    with pytest.raises(ValueError):
        aggregate(data,['E'])


def test_margins_require_a_causal_signal_not_just_an_oracle():
    oracle = point(20,0,0)
    viable = dict(**point(1.,2.,2.),system_tps_lo=.001)
    assert invest(oracle,viable)
    for change in (dict(system_tps_lo=0),dict(system_tps=.99),dict(p95_ttft_ms=2.01),dict(p95_latency_ms=2.01)):
        assert not invest(oracle,viable|change)
    assert not invest(point(1.99),viable)


def test_option_gains_stop_on_the_original_risk_rule():
    from tools.confirm_option import labels, choose
    from types import SimpleNamespace
    node = SimpleNamespace(gains=(5.,-6.,2.,4.,-3.),risk=4)
    assert labels(node,1)==(5.,1.)
    assert labels(node,2)==(-6.,-4.)
    for i in range(3,6):
        assert labels(node,i)==(node.gains[i-1],)*2
    model = dict(bias=0.,trees=[[[2,.8,1,2],[-1.],[1.]]])
    assert choose([],0,0,model)==1
    assert choose([(11,.97),(12,.80)],1,0,model)==2
    assert choose([(11,.99)],125,.8,model)==2


@pytest.mark.skipif(not cr.PREV.is_file(), reason="Requires the archived marginal routes run")
def test_original_validation_and_no_private_cost_on_f():
    cr.init(cr.BASE,'valid',cr.parameters())
    cell = 'r10',1
    trial = cr.validate(cell)
    assert all(len(r['context'])==3 for r in trial)
    ff_fast = cr.simulate(cell,'FF',.75,range(24),55)
    ff_slow = cr.simulate(cell,'FF',1.25,range(24),55)
    assert ff_fast==ff_slow and ff_fast['mean_end_ms']==0.
    fast = cr.isolated(cell,.75)
    slow = cr.isolated(cell,1.25)
    for a,b,rep in zip(fast,slow,cr.decks(cell,'E'),strict=True):
        assert abs(a['FF']-b['FF'])<1e-6
        assert b['E']-a['E']==pytest.approx(rep.little*.5*cr.PRICES.base_end)
        assert b['E_ttft']-a['E_ttft']==pytest.approx(cr.PRICES.base_end*.5)
    assert fmean(r['FF_ttft'] for r in fast)==pytest.approx(fmean(r['FF_ttft'] for r in slow))
