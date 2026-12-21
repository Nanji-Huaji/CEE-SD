import unittest
from dataclasses import replace

from simulator.drift import Drift, shocks, arrivals, ARMS, cell
from simulator.drift_value import fit
from simulator.little_race import LittleRace
from simulator.engine import Config
from simulator.windows import Paths, EOS, LIMIT
from tools.drift import DEFAULT_LUT, LOCK

if LOCK.is_file() and DEFAULT_LUT.is_file():
    from tools.drift import prices, settings
else:
    from drift_fixtures import prices, settings


def sample(n=49):
    target = tuple(range(n-1))+(EOS,)
    drafts = [tuple((target[t+j] if t+j<n and j<5 else 500,.82) for j in range(15)) for t in range(n)]
    return Paths(2,355,.8,target,tuple(x[:5] for x in drafts),tuple(drafts))


class DriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = settings()
        cls.p = prices()
        cls.model = fit([sample()])

    def make(self,arm,n=1,kind='mix',path=None,**kw):
        return Drift([path or sample()]*n,self.p,self.s,self.model,shocks(kind,359),arm,record=True,**kw)

    def test_every_arm_drains_fixed_arrivals_and_releases_cache(self):
        for arm in (*ARMS,'clair'):
            with self.subTest(arm=arm):
                e = self.make(arm,8)
                rows = e.run()
                self.assertEqual(tuple(r.arrival for r in rows),arrivals(8))
                self.assertEqual(e.tokens,49*8)
                self.assertEqual(e.active,0)
                self.assertTrue(all(not d.used for d in e.devices.values()))
                self.assertEqual(sum(r.sent for r in rows)-sum(r.matched for r in rows),
                                 sum(len(b) for a,z,dev,b,k,q in e.timeline if dev=='edge0'))
                self.assertTrue(all(m==1 and not again for _,t,m,again,_ in e.actions if t==0))

    def test_still_matches_previous_pure_edge_replay(self):
        e = self.make('risk',kind='still')
        r, = e.run()
        ref = LittleRace([sample()],Config(batch=16,requests=1),self.p,self.s['r50',1].policy,.7,'async',record=True)
        s, = ref.run().completed
        for key in ('rounds','sent','wan_bytes','lan_bytes','finish','first','edge_ms','cloud_ms'):
            self.assertEqual(getattr(r,key),getattr(s,key))
        self.assertEqual(e.timeline,ref.timeline)

    def test_table_uses_previous_sequential_score(self):
        e = self.make('nominal',32,kind='still')
        e.run()
        rule = self.s['r50',32].policy
        ends = [(t,m) for rid,t,m,again,_ in e.actions if not rid and not again]
        p = e.plans[0]
        feedback = .6
        for t,m in ends:
            if t and t<LIMIT-1:
                self.assertEqual(m,rule.act(LIMIT-t,p.little[t],p.draft[t],feedback)[2])
            feedback = .7*feedback+.3*min(m,5,len(p.target)-t)/m

    def test_gpu_reservations_and_nonpreemption(self):
        e = self.make('take',32)
        e.run()
        until = {'edge0':0.,'cloud':0.}
        for start,end,name,*_ in e.timeline:
            self.assertGreaterEqual(start,until[name])
            self.assertLessEqual(e.shock.blocked(start,name),1e-7)
            until[name] = end
        self.assertTrue(all(x>0 for x in e.vacation.values()))

    def test_no_target_peek_before_matching_reply(self):
        p = sample()
        # Negative control: poisoned labels *after* the first round.
        changed = replace(p,target=p.target[:2]+(999,)*46+(EOS,))
        for arm in ARMS:
            old,new = self.make(arm,path=p),self.make(arm,path=changed)
            old.run(); new.run()
            for attr in ('actions','decisions'):
                before,after = [[x for x in getattr(e,attr) if x[1]<=2] for e in (old,new)]
                self.assertEqual(before,after,arm)

    def test_fixed_replay_ignores_end_speed_and_refresh_sees_it(self):
        a = self.make('risk',8,'still'); b = self.make('risk',8,'end')
        a.run(); b.run()
        self.assertEqual(a.timeline,b.timeline)
        for arm in ('refresh','static'):
            e = self.make(arm,8,'end'); e.run()
            self.assertEqual(any(s.speed_changes for s in e.states),arm=='refresh')

    def test_last_position_and_kv_fee(self):
        p = sample(128)
        p = replace(p,target=(501,)*127+(EOS,))
        e = self.make('take',kind='still',path=p,fee=2.)
        r, = e.run()
        self.assertAlmostEqual(r.end_ms,r.calls*self.p.base_end+2*r.extra_kv)
        self.assertTrue(all(t+m<=128 for _,t,m,_,_ in e.actions))
        self.assertEqual(e.decisions[-1][-1],0)
        self.assertEqual(r.rounds,128)

    def test_lag_and_current_active_only(self):
        e = self.make('live',64,lag=400.)
        from types import SimpleNamespace
        e.now = 900.
        e.active = 7
        e.shock = replace(e.shock,offsets=(0,0,0,0))
        self.assertEqual(e.observe(SimpleNamespace(user=0)),cell(e.shock.network(500),e.shock.scale(500,0),7))
        self.assertNotEqual(e.shock.network(500),e.shock.network(900))


if __name__=='__main__':
    unittest.main()
