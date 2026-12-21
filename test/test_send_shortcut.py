from dataclasses import replace

import pytest

from simulator.engine import Config,Engine
from simulator.protocol import Forward,Packet,compile_trace
from simulator.send_shortcut import single,width
from simulator.windows import Paths
from tools.send_mix import Split
from tools.send_shortcut import choose


def fixture(index=2):
    target = tuple(range(19))
    prop = tuple(tuple((t+j if j!=2 else 500,.9) for j in range(15)) for t in target)
    return Paths(index,30,.8,target,tuple(r[:5] for r in prop),prop)


@pytest.mark.parametrize('arm',('C','F'))
@pytest.mark.parametrize('m',(1,2,3,4,5,7,10))
def test_unclipped_packets_equal_static_protocol(arm,m):
    if arm=='C' and m>5:
        with pytest.raises(ValueError):
            single(fixture(),arm,m,None)
        return
    p = fixture()
    t,trace = 0,[]
    while t<19:
        a = min(2,m,19-t)
        k = min(a+1,19-t)
        trace.append((0,m,a,k,0,0))
        t += k
    baseline = compile_trace(dict(arm=arm,window=str(m),index=p.index,prompt_len=p.prompt_len,
                                  temp=p.temp,trace=trace,gen_ids=p.target))
    # Entire inactive trajectory may be absent. Neither controller can use it.
    p = replace(p,little=()) if arm=='F' else replace(p,draft=())
    assert single(p,arm,m,None).plan==baseline
    assert single(p,arm,m,.05).plan.steps==single(p,arm,1,None).plan.steps


def test_first_send_does_not_disable_subsequent_stopping():
    path = fixture()
    fast = single(path,'F',5,.28,send_first=True)
    widths = [x.size for x in fast.plan.steps if isinstance(x,Packet) and x.link=='wan_up']
    assert widths[:3]==[30*8+8+8,24,24]
    assert single(path,'F',5,.05,send_first=True)==single(path,'F',5,.05)


def test_causal_and_bounded_stopping():
    assert width([(1,.93),(2,.35)],127,10,.5)==2
    assert width([(1,.95)],2,10,.5)==1
    assert width([],4,10,None)==3
    assert width([],1,10,None)==1


def test_two_validation_orders_required_for_a_switch():
    anchor = dict(arm='E',scores=[100.,100.])
    contenders = [dict(arm=a,threshold=t,scores=[x,112.]) for a,x in [('C',101.),('F',100.9)] for t in (None,.8)]
    assert choose([anchor,*contenders])['route']==anchor
    contenders[-1]['scores'][0]=101.1
    choices = choose([anchor,*contenders])
    assert choices['route']['arm']=='F' and choices['route_static']==anchor


class Prices:
    max_batch = 16
    base_end = 2.
    end_ms = 2.
    @staticmethod
    def width(op):
        return op.q
    @staticmethod
    def latency(first,b,kv,q):
        return 1.+q*.1


def test_mixed_arrivals_preserve_deck_identity_and_forward_billing():
    data = [fixture(2),fixture(3),fixture(2)]
    groups = {a:[single(p,a,3,.21) for p in data] for a in ('C','F')}
    cfg = Config(users=4,requests=28,seed=55,batch=16)
    baseline = Engine([r.plan for r in groups['F']],cfg,Prices()).run()
    mixed = Split(groups,cfg,Prices(),'CFFF',.25).run()
    for r in mixed.completed:
        assert r.plan.arm=='CFFF'[r.rid%4]
        assert r.end_ms==2.25*sum(isinstance(x,Forward) and x.device=='end' for x in r.plan.steps)
        assert sum(x.deliver for x in r.plan.steps if isinstance(x,Packet))==19
    assert sorted((r.rid,r.plan.index) for r in mixed.completed if r.rid<24)==sorted((r.rid,r.plan.index) for r in baseline.completed if r.rid<24)
    groups['C'][1] = groups['C'][0]
    with pytest.raises(ValueError):
        Split(groups,cfg,Prices(),'FC',.25)
