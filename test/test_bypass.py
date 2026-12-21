"""Accounting and causality of request-local routing on shared queues."""
from dataclasses import fields, replace

import pytest

from simulator.bypass import Bypass, Route, preference
from simulator.windows import Paths

b = pytest.importorskip('experiments.exp.bypass_20261220.study')
s, t, v = b.s, b.t, b.v


@pytest.fixture(scope='module', autouse=True)
def initialize():
    v.init()
    yield
    t.init()


def path(n=128, little_wrong=(), edge_wrong=()):
    ids = tuple(range(n))
    def guesses(w, wrong):
        return tuple(tuple((j+1000 if j in wrong else j,.93) for j in range(i,i+w)) for i in ids)
    return Paths(56,335,0.,ids,guesses(5,little_wrong),guesses(15,edge_wrong))


@pytest.mark.parametrize('mode',['edge','direct'])
def test_identity_on_validation_wave(mode):
    paths,seq = next(s.groups(t.VALID*6,64,2541))
    e = b.service(paths,seq,Route(mode),record=True)
    rows = e.run()
    e.audit(rows)
    if mode=='edge':
        old = v.Service(paths,s.P,s.S,t.peer.shocks('mix',seq),s.ARMS['batch5'],score=v.SCORE,
                        gate=v.Gate('price',1.2),record=True)
        previous = old.run()
        assert old.timeline==e.timeline and old.actions==e.actions and old.events_log==e.events_log
        for x,y in zip(rows,previous,strict=True):
            assert x.plan.path is y.plan.path
            assert all(getattr(x,f.name)==getattr(y,f.name) for f in fields(x) if f.name!='plan')
    else:
        for r,p in zip(rows,paths,strict=True):
            turns = list(t.peer.windows(p,'L4x4'))
            assert [(m[1],m[3],m[4]) for m in e.moves if m[0]==r.rid] == [(x.t,x.m,x.give) for x in turns]
            assert sum(x.fresh+x.proactive for x in turns)==r.calls
            assert sum(x.up+x.down for x in turns)==r.wan_bytes and not r.lan_bytes


class Forced(t.peer.Link,Bypass):
    # A synthetic policy with one E->D->E handoff. No target lookup here.
    limit = 1

    def enter(self, r, initial):
        h = self.sessions[r.rid]
        return initial or (not h.carry and h.stay >= self.limit)

    def leave(self,r):
        return not self.sessions[r.rid].counts['to_direct']


def forced(p, limit=1, mode='round'):
    e = Forced([p],s.P,s.S,t.peer.shocks('still',99),s.ARMS['batch5'],route=Route(mode),score=v.SCORE,record=True)
    e.limit = limit
    (r,) = e.run()
    e.audit([r])
    return e,r,e.sessions[0].counts


@pytest.mark.parametrize('limit,mode,hot',[(1,'round',True),(14,'round',False),(1,'cold',False)])
def test_roundtrip_never_free(limit, mode, hot):
    p = path(little_wrong=range(128))
    e,r,x = forced(p,limit,mode)
    assert x['to_edge']==x['to_direct']==1 and x['warm']==hot and x['rebuild']==int(not hot)
    start = next(m for m in e.moves[1:] if m[2]=='E')[1]
    assert x['sync_ids']==limit  # Prefix IDs survive even in the no-KV control.
    prefill = [z for z in e.timeline if not z[4]]
    assert [z[2] for z in prefill]==['edge0','cloud']+([] if hot else ['edge0'])
    sync = next(log for log in e.events_log if log[2]=='sync_pick')
    assert sync[3]==start
    assert sync[4] >= (p.prompt_len+start if not hot else limit+2)
    assert r.delivered==128
    assert x['control_bytes']==32+p.prompt_len*8+4+8*limit
    assert not e.devices['edge0'].used and not e.devices['cloud'].used


@pytest.mark.parametrize('n',[1,2,3,6,17,71,127,128])
def test_eos_and_aligned_carry(n):
    e,r,c = forced(path(n),limit=999)
    assert r.delivered==n
    if n>2:
        assert c['close']==1 and c['to_edge']==0 and c['handoff_carry']>0
    if n==128:
        assert c['handoff_carry']==4
    assert e.tokens==n and not e.leases


def test_rejection_rollback_and_no_unconfirmed_future():
    e,r,c = forced(path(little_wrong=range(128),edge_wrong=(0,)))
    assert not c['handoff_carry'] and c['warm']==1
    assert e.moves[0][4]==1
    a = path(little_wrong=range(128))
    altered = replace(a, target=(*a.target[:9],4321,*a.target[10:]))
    runs = []
    for p in (a,altered):
        service = b.service([p],114,Route('round',4,-2,2),record=True)
        service.audit(service.run())
        runs.append([(t,leg,m) for _,t,leg,m,k,at in service.moves if t<=9])
    assert runs[0] and runs[0]==runs[1]


def test_shared_load_admission_and_control_cost():
    paths,seq = next(s.groups(t.VALID*6,64,2545))
    e = b.service(paths,seq,Route('split',4),record=True)
    rows = e.run()
    e.audit(rows)
    assert e.peak_leases==4
    assert [r.rid for r,h in zip(rows,e.sessions) if h.counts['e_rounds']]==[0,1,2,3]
    assert all(r.lan_bytes==16 for r in rows[4:])
    assert all(not h.counts['to_edge'] and not h.counts['to_direct'] for h in e.sessions)
    assert any(z[2]=='cloud' and min(z[3])<4<=max(z[3]) for z in e.timeline)


def test_split_never_reassigns_finished_slots():
    e = b.service([path(1)]*9,22,Route('split',4),kind='still')
    e.audit(e.run())
    assert [h.counts['started_edge'] for h in e.sessions]==[1]*4+[0]*5


def test_external_reservation_and_partial_tail_veto_cold_admission():
    from simulator.drift import Shock
    from simulator.little_race import Live, Plan
    p = path(1)
    e = b.service([p],1,Route('request',4,-100))
    e.shock = Shock('edge',('r50',),(1.,),(0,0,0,0))
    e.audit(e.run())
    assert e.sessions[0].counts['denied']==1 and e.devices['edge0'].scheduled==0
    f = b.service([p,p],1,Route('request',4),kind='still')
    queued = Live(1,1,0,Plan(p),0.,edge_kv=334)
    f.devices['edge0'].queue.append(queued)
    candidate = Live(0,0,0,Plan(p),0.)
    f.admission(candidate,0)
    assert not f.leases
    f.sessions[0].resident = True
    candidate.edge_kv = 334
    f.admission(candidate,0)
    assert f.leases=={0}


@pytest.mark.parametrize('arm',['d2','d3','d4','all3','r2','r3','r4','pin2'])
def test_device_window_and_fixed_slow_assignment(arm):
    from experiments.exp.bypass_20261220 import fleet
    e = fleet.instance(85900,16,2,arm,Route('round',4,20,2),record=True)
    rows = e.run()
    e.audit(rows)
    for r,h in zip(rows,e.sessions,strict=True):
        slow = r.user in e.shock.slow
        n = 3 if arm=='all3' else int(arm[-1]) if slow else 4
        for rid,start,leg,width,_,_ in e.moves:
            if rid==r.rid and leg=='D':
                assert width==min(n,127-start)
        if arm in fleet.DIRECT:
            w = tuple(t.peer.windows(r.plan.path,f'L{n}x{n}'))
            assert r.wan_bytes==sum(x.up+x.down for x in w)
            assert r.calls==sum(x.fresh+x.proactive for x in w)
        if arm.startswith('pin'):
            assert not h.counts['e_rounds'] or slow


def test_matched_one_plus_one_on_same_devices():
    from experiments.exp.bypass_20261220 import confirm
    from types import SimpleNamespace
    from dataclasses import asdict
    g = Route('round',4,20,2)
    direct = confirm.c.trial((87902,4,'L1x1',g))
    e = confirm.f.instance(87902,8,4,'d2',g,record=True)
    e.slow_route = SimpleNamespace(**{**asdict(e.route),'width':1})
    rows = e.run()
    e.audit(rows)
    assert direct['tps']==8101000/max(r.finish for r in rows)
    assert direct['wan_bytes']==sum(r.wan_bytes for r in rows)/64
    assert direct['end_ms']==pytest.approx(sum(r.end_ms for r in rows)/64)


def test_preference_and_guardrails():
    assert preference(13.,150,3.,3.) > preference(13.,50,3.,3.) > preference(8.,50,3.,3.)
    assert preference(13.,50,4.,2.) > preference(13.,50,2.,4.)
    for args in [('future',),('round',0),('request',65),('direct',4,2,0),('direct',4,2,2,6)]:
        with pytest.raises(ValueError):
            Route(*args)
