from dataclasses import replace

import pytest

from simulator.engine import Engine,Config
from simulator.headroom import pack
from simulator.send_value import (ValuePolicy,features,committed,labels,replay_actions,ridge)
from simulator.windows import Paths,Rule,EOS,LIMIT,decide


class Prices:
    max_batch=16
    end_ms=10.4
    edge_extra=.05

    @staticmethod
    def width(op):
        return op.q

    @staticmethod
    def lookup(device,kind,batch,kv,q):
        return (8 if device=='edge' else 21)+batch+.01*kv+.17*q

    def latency(self,first,batch,kv,q):
        return self.lookup(first.device,first.kind,batch,kv,q)+self.edge_extra*(first.device=='edge')


def data(n):
    target=(*range(n-1),EOS)
    l,d=[],[]
    for t in range(n):
        row=[(target[t+j] if t+j<n else 500, .94 if (j+t)%4 else .32) for j in range(15)]
        little=row[:5]
        if t%3==1:
            little[0]=(600,.3)
        if t%5!=0:
            row[t%5-1]=(700,.25)
        l.append(tuple(little))
        d.append(tuple(row))
    return Paths(7,34,.8,target,tuple(l),tuple(d))


@pytest.mark.parametrize('n',[1,2,3,27,128])
@pytest.mark.parametrize('rule',[Rule(1,9,0.,.6),Rule(3,4,0.,.8),Rule(5,0,0.,.6)])
def test_every_observed_delta_matches_independent_event_replay(n,rule):
    path=data(n)
    prices=Prices()
    cfg=Config(users=1,requests=1,batch=16,wan_mbps=1,wan_rtt=50,cloud_kv=24576)
    def measure(t,m):
        acts=replay_actions(path,rule,(t,m))
        prog=pack(path,acts,'paired').plan
        return Engine([prog],cfg,prices).run().completed[0].latency,len(acts)
    seen=set()
    for p in labels(path,rule,prices,1,50):
        assert (p.t,p.m) not in seen
        seen.add((p.t,p.m))
        a,x=measure(p.t,p.m)
        b,y=measure(p.t,p.m+1)
        assert a-b==pytest.approx(p.gain,abs=1e-7)
        assert x-y==p.rounds_saved
        assert p.extra in (0,1) and p.extra==committed(path,p.t,p.m+1)-committed(path,p.t,p.m)
        assert p.decision in ('stop','continue')
        if not p.extra:
            assert p.rounds_saved==0
    expected=set()
    t=0
    while t<n:
        l,i,ref=decide(rule,LIMIT-t,path.little[t],path.draft[t])
        expected.update((t,m) for m in range(i+1,min(ref+1,i+10,LIMIT-t-1)))
        t+=committed(path,t,ref)
    assert seen==expected


def test_change_only_rtt_on_identical_states():
    p=data(74)
    a=labels(p,Rule(1,7,0.,.8),Prices(),20,10,visited=False)
    b=labels(p,Rule(1,7,0.,.8),Prices(),20,150,visited=False)
    assert any(pt.rounds_saved for pt in a)
    for x,y in zip(a,b,strict=True):
        assert (x.t,x.m)==(y.t,y.m)
        assert y.gain-x.gain==pytest.approx(140*x.rounds_saved,abs=1e-7)


def test_both_choices_commit_same_amount_after_rejection():
    path=data(20)
    path=replace(path,draft=(((900,.95),)+path.draft[0][1:],*path.draft[1:]))
    p=next(pt for pt in labels(path,Rule(1,9,0.,.4),Prices(),20,150) if pt.t==0)
    assert p.extra==p.future_saved==0 and p.round_cost>0 and p.gain<0


def test_predictor_has_no_access_to_pending_draw_or_target():
    values=(1.,)+(0.,)*16
    policy=ValuePolicy(3,values,5)
    draft=[(9,.42)]
    args=(128,[(6,.6)]*3,draft,.6)
    # One correction is already available. Negative value must stop here.
    assert replace(policy,coef=tuple(-w for w in values)).act(*args)==(3,0,1)
    assert policy.estimate(3,0,1,128,draft)==1
    assert len(features(3,0,1,128,draft))==17
    assert policy.act(128,args[1],draft*10,.6)==(3,0,10)
    assert policy.act(2,args[1],draft,.6)==(1,0,1)


def test_ridge_is_deterministic_with_redundant_inputs():
    w,n=ridge([((1.,k,k),3+2*k) for k in (-1.,1.)],penalty=2.)
    assert w==pytest.approx((3.,.5,.5)) and n==2
    with pytest.raises(ValueError):
        ridge([])
    with pytest.raises(ValueError):
        replay_actions(data(25),Rule(2,6,0.,.7),(0,13))
