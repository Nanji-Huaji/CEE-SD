"""Synthetic checks for the live FIFO rank and the paid extension protocol."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from simulator.drift import Drift,shocks
from simulator.little_race import Offer
from simulator.slots import Slots,Rule,ahead,multiplier,RENEW
from simulator.windows import Paths,LIMIT,EOS
from tools.slots import DEFAULT_LUT, LOCK, REFERENCE, audit, variants

if LOCK.is_file() and DEFAULT_LUT.is_file():
    from tools.drift import prices, settings
else:
    from drift_fixtures import prices, settings


def toy(n=37):
    y = tuple(range(400,400+n-1))+(EOS,)
    rows = tuple(tuple((y[t+i] if t+i<n and i<6 else 999,.87) for i in range(15)) for t in range(n))
    return Paths(13,359,.8,y,tuple(x[:5] for x in rows),rows)


class SlotTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s,cls.p = settings(),prices()
        cls.reference = ({'0.0':[.4]*31,'0.8':[.4]*31},REFERENCE)

    def make(self,rule=Rule(),paths=None,seed=8437):
        return Slots(paths or [toy()]*64,self.p,self.s,shocks('mix',seed),rule,
                     reference=self.reference,record=True)

    def test_fifo_rank_and_prefill(self):
        cached = lambda n:[SimpleNamespace(edge_kv=1) for _ in range(n)]
        pre = SimpleNamespace(edge_kv=0)
        for i in (0,1,15,16,17,31,32,47):
            self.assertEqual(ahead(cached(i),16),i//16)
        q = cached(3)+[pre]+cached(16)+[pre]+cached(8)
        self.assertEqual(ahead(q,16),4)
        self.assertEqual(ahead(q,16,q[8]),2)
        with self.assertRaises(ValueError):
            ahead(q,16,cached(1)[0])
        self.assertEqual(multiplier(0,.1,.3),1.1)
        self.assertEqual(multiplier(1,.1,.3),.7)
        self.assertEqual(multiplier(4,.1,.3),.4)

    def test_exact_original_timeline(self):
        e = self.make()
        original = Drift(e.plans,self.p,self.s,None,e.shock,'take',record=True)
        e.run();original.run()
        for k in ('timeline','decisions','actions'):
            self.assertEqual(getattr(e,k),getattr(original,k))
        self.assertGreater(e.tally['more1'],0)
        self.assertGreater(e.tally['prefill_extra'],0)

    def test_expanded_calls_padded_and_charged(self):
        e = self.make(Rule(end='five'))
        rows = e.run();audit(e,rows,e.plans)
        self.assertGreater(e.tally['ext_matches'],0)
        self.assertGreater(e.tally['wide_batches'],0)
        self.assertTrue(any(t and q==7 for _,t,now,c,x,l,q in e.receipts))
        self.assertTrue(any(dev=='edge0' and kv and q==7 for start,end,dev,ids,kv,q in e.timeline))
        for start,end,name,ids,kv,q in e.timeline:
            if kv:
                self.assertLessEqual(len(ids)*q,1024)
                expected = self.p.lookup('edge' if name=='edge0' else 'cloud','cached',len(ids),kv,q)
                self.assertAlmostEqual(end-start,expected+(.05 if name=='edge0' else 0.))

    def test_renewal_requires_paid_round_trip(self):
        class Trace(Slots):
            def proposal(self,r,s):
                old = s.arrived
                super().proposal(r,s)
                if old==2 and s.arrived==3 and s.cap>3:
                    self.grant[r.rid,s.t] = self.now
            def resume(self,r,s):
                self.assertion(s.started,3)
                t = self.grant[r.rid,s.t]
                self.delays.append(self.now-t)
                super().resume(r,s)
        e = Trace([toy()]*64,self.p,self.s,shocks('mix',8437),Rule(end='any'))
        e.grant,e.delays,e.assertion = {},[],self.assertEqual
        rows = e.run();audit(e,rows,e.plans)
        self.assertEqual(len(e.delays),e.tally['grants'])
        self.assertGreater(min(e.delays),e.cfg.lan_rtt/2)
        self.assertEqual(e.tally['grants'],e.tally['eligible'])
        self.assertGreater(e.tally['long_rows'],0)

    def test_selection_is_not_an_instantaneous_cancel(self):
        e = self.make(Rule(end='any'))
        s = Offer(6,5,0.,started=3,arrived=3,picked=3)
        r = SimpleNamespace(slot=s,user=0,calls=3,end_ms=30.,cancelled_busy=0)
        e.resume(r,s)
        self.assertEqual(r.calls,4)
        e.now = .1
        e.cancel(r,s)
        self.assertEqual(r.cancelled_busy,1)
        e.little_done(r,s)
        self.assertGreater(e.private_until[0],e.now)
        e.resume(r,s)
        self.assertEqual(r.calls,4)

    def test_stale_proposals_do_not_renew(self):
        e = self.make(Rule(end='any'))
        s = Offer(4,3,0.,started=3,arrived=2)
        r = SimpleNamespace(slot=Offer(10,3,1.))
        e.proposal(r,s)
        self.assertEqual(s.arrived,2)
        r.slot,s.picked = s,2
        e.proposal(r,s)
        self.assertEqual(e.tally['grants'],0)

    def test_bounded_tail_and_first(self):
        e = self.make(Rule(end='five'),[toy(LIMIT)])
        for t,cap in ((0,0),(1,5),(120,5),(121,5),(122,4),(123,3),(124,2),(125,1),(126,1),(127,0)):
            self.assertEqual(e.cap(e.new_slot(t),5),cap)
        rows = e.run();audit(e,rows,e.plans)
        self.assertEqual(e.receipts[0][3:6],(0,0,0))
        self.assertTrue(all(t+m<=LIMIT for _,t,m,again,now in e.actions))

    def test_paid_prefix_only(self):
        p = toy();draft = list(p.draft)
        draft[2] = (draft[2][0],)+((777,.01),)*14
        changed = replace(p,target=p.target[:2]+(222,)*(len(p.target)-3)+(EOS,),draft=tuple(draft))
        for end in ('early',*RENEW):
            r = Rule('batch',end,.1,.3)
            a,b = self.make(r,[p]),self.make(r,[changed])
            a.run();b.run()
            self.assertEqual(a.actions[:2],b.actions[:2])
            self.assertEqual(a.actions[1][1:3],(2,1))
            self.assertEqual(a.receipts[:2],b.receipts[:2])

    def test_all_arms_drain_without_wait(self):
        rules = variants(Rule('batch','three',.1,.3),'eta')
        rules.update({name:Rule(end=name) for name in RENEW})
        for a,v in rules.items():
            with self.subTest(a=a):
                e = self.make(v)
                rows = e.run();audit(e,rows,e.plans)
                self.assertFalse(e.pending)
                self.assertTrue(all(not d.used for d in e.devices.values()))
                self.assertTrue(all(l==arrived or a=='clip' and l==3 for rid,t,now,c,arrived,l,q in e.receipts))
                if a=='clip':
                    self.assertEqual(e.tally['long_rows'],0)
                    self.assertGreater(e.tally['long_cap'],0)
