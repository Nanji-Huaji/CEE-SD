import unittest

from simulator.engine import Config, Engine
from simulator.little_race import LittleRace, select
from simulator.protocol import Packet
from simulator.send_shortcut import single
from simulator.window_rl import Policy
from simulator.windows import Paths, EOS


class Cost:
    max_batch = 16
    end_ms = 10.
    width = staticmethod(lambda op: op.q)

    def latency(self,op,b,kv,q):
        return (8 if op.device=='edge' else 15)+.01*q+.001*kv+.1*b


def data(index=0):
    target = tuple(range(10,38))+(EOS,)
    def branch(t):
        seq = target[t:] if t%5!=2 else (789,)
        return tuple((v,.84) for v in (seq+(99,)*15)[:15])
    draft = tuple(branch(i) for i in range(len(target)))
    return Paths(index,301,0.,target,draft,draft)


class Tests(unittest.TestCase):
    def sim(self,mode,users=1,requests=1,*,cfg=None,cost=None,**kw):
        cfg = cfg or Config(users=users,requests=requests,batch=4,wan_rtt=10)
        rule = Policy(3,(.6,)+(0.,)*8,False)
        engine = LittleRace([data(i) for i in range(3)],cfg,cost or Cost(),rule,.5,mode,record=True,**kw)
        return engine,engine.run()

    def test_decisions(self):
        self.assertEqual(select('cancel',2,3),0)
        self.assertEqual(select('cancel',3,3),3)
        self.assertEqual(select('take',2,3),2)
        self.assertEqual(select('value',0,3,[0,4,7,9],2,10),-1)
        self.assertEqual(select('value',0,3,[0,4,7,9],5,10),0)
        self.assertEqual(select('value',2,3,[0,4,3,9],6,10),1)
        self.assertEqual(select('value',3,3,[0,-1,-2,-3]),0)

    def test_async_matches_independent_static_program_at_zero_lan_delay(self):
        cfg = Config(requests=1,lan_rtt=0.,lan_mbps=1e18)
        sim,res = self.sim('async',cfg=cfg)
        r, = res.completed
        ref = single(r.plan.path,'F',10,.5,send_first=True)
        static = Engine([ref.plan],cfg,Cost(),record=True).run()
        self.assertEqual(r.sent,ref.sent)
        self.assertEqual(r.rounds,ref.rounds)
        self.assertEqual(res.timeline,static.timeline)
        self.assertEqual(r.wan_bytes,static.completed[0].wan_bytes)
        self.assertEqual(r.latency,static.completed[0].latency)

    def test_nonpreemptible_and_downlink_overlap(self):
        for mode in ('take','cancel'):
            sim,res = self.sim(mode)
            r, = res.completed
            self.assertEqual(r.used,0)
            self.assertEqual(r.calls,r.rounds)
            self.assertEqual(r.stops,r.rounds)
            self.assertEqual(r.cancelled_busy,r.rounds)
            self.assertEqual(r.end_ms,r.rounds*10.)
            self.assertEqual(r.uploads,0)
            _,async_res = self.sim('async')
            self.assertEqual(res.timeline,async_res.timeline)
            self.assertEqual(r.latency,async_res.completed[0].latency)
            self.assertEqual(len(sim.decisions),r.rounds)

    def test_wait_yields_and_counts_bytes(self):
        sim,res = self.sim('value',values={0.:[0.,15.,16.,17.]})
        r, = res.completed
        self.assertGreater(r.wait_ms,0.)
        self.assertEqual(r.waits,r.rounds-1)
        self.assertEqual(r.used,r.rounds-1)
        self.assertEqual(r.uploads,r.used)
        self.assertEqual(r.calls,2*r.used+1)
        self.assertEqual(r.lan_bytes,8*301+8*29+4*(r.stops+r.rounds)+12*r.uploads)
        self.assertEqual(r.wan_bytes,8*301+8*r.sent+12*r.rounds)
        self.assertTrue(all(l<=n for _,_,_,n,l in sim.decisions))

    def test_wait_always_to_cap_matches_full_one_user(self):
        _,a = self.sim('value',values={0.:[0.,19.,37.,56.]})
        _,b = self.sim('full')
        self.assertEqual(a.timeline,b.timeline)
        for r in (a.completed[0],b.completed[0]):
            self.assertEqual(r.used,3*(r.rounds-1))
            self.assertEqual(r.stops,1)
            self.assertEqual(r.delivered,29)

    def test_queued_first_packet_is_billed_but_excluded_from_eligible_rounds(self):
        sim,res = self.sim('full',users=16,requests=30)
        self.assertTrue(any(n>0 and not t for _,t,_,n,_ in sim.decisions))
        self.assertTrue(any(r.uploads>r.offered for r in res.completed))
        self.assertTrue(all(r.available==r.rounds-1 and r.used==r.offered for r in res.completed))

    def test_fixed_outer_replays_identical_wan_and_target(self):
        for mode in ('cancel','take','value','full'):
            sim,res = self.sim(mode,users=18,requests=42,values={0.:[0.,6.,12.,15.]},fixed=True)
            for r in res.completed:
                ref = single(r.plan.path,'F',10,.5,send_first=True)
                self.assertEqual(r.wan_bytes,sum(s.size for s in ref.plan.steps if isinstance(s,Packet) and s.link.startswith('wan')))
                self.assertEqual(r.rounds,ref.rounds)
                self.assertEqual(r.delivered,29)
            for rid,t,now,n,l in sim.decisions:
                self.assertLessEqual(l,n)
                if mode=='cancel':
                    self.assertIn(l,(0,3))
            if mode=='take':
                self.assertGreater(sum(r.partial for r in res.completed),0)

    def test_skip_flag_does_not_claim_future_slots(self):
        from tools.little_piggyback import Piggyback
        for mode in ('take','value'):
            for users in (1,8,32):
                cfg=Config(users=users,requests=60,batch=4)
                a,b=[cls([data()],cfg,Cost(),Policy(2,(.6,)+(0.,)*8,False),.5,mode,
                         values={0.:[0.,6.,10.,15.]}).run() for cls in (LittleRace,Piggyback)]
                self.assertTrue(all(r.lan_bytes==r.plan.prompt+8*r.delivered+4*(r.rounds+r.stops)+12*r.uploads for r in b.completed))
                if users==1:
                    self.assertTrue(all(r.calls==1 for r in b.completed))
                    self.assertEqual(a.stop,b.stop)

    def test_inflight_packet_and_very_slow_end_do_not_block_or_cross_rounds(self):
        for end in (1.,1500.):
            costs=Cost()
            costs.end_ms=end
            cfg = Config(requests=6,lan_rtt=12.)
            sim,res=self.sim('take',cfg=cfg,cost=costs)
            self.assertTrue(all(r.used==0 and r.delivered==29 for r in res.completed))
            self.assertTrue(all(l==0 for *_,l in sim.decisions))
            if end==1.:
                self.assertGreater(sum(r.uploads for r in res.completed),0)
            else:
                self.assertLessEqual(sum(r.calls for r in res.completed),1+res.stop/end)

    def test_kv_surcharge_and_batch_admission(self):
        _,base=self.sim('full')
        _,res=self.sim('full',extra=1.)
        a,b=base.completed[0],res.completed[0]
        self.assertGreater(b.extra_kv,0)
        self.assertAlmostEqual(b.end_ms-a.end_ms,b.extra_kv*10.)
        self.assertAlmostEqual(b.latency-a.latency,b.extra_kv*10.)
        cfg=Config(users=8,requests=40,batch=4,edge_kv=900,cloud_kv=500)
        _,res=self.sim('take',cfg=cfg)
        self.assertTrue(all(d.peak<=d.capacity for d in res.devices.values()))
        self.assertTrue(any(r.kv_wait for r in res.completed))


if __name__=='__main__':
    unittest.main()
