"""Offline replay integration and intervention invariants (stdlib)."""
from dataclasses import replace
from unittest import TestCase

from simulator.drift import Drift, shocks
from simulator.edge_commit import fit, label
from simulator.edge_next import ARMS,FAMILIES,Next,Scores,bins,cost
from simulator.windows import Paths,EOS
from tools.edge_next import DEFAULT_LUT, LOCK, check

if LOCK.is_file() and DEFAULT_LUT.is_file():
    from tools.drift import prices, settings
else:
    from drift_fixtures import prices, settings


def example(n=41):
    target = tuple(range(400,400+n-1))+(EOS,)
    steps = []
    for t in range(n):
        steps.append(tuple((target[t+j] if t+j<n and (t+j)%7!=4 else 929,.89-.11*(j%3))
                           for j in range(15)))
    return Paths(7,342,.8,target,tuple(x[:5] for x in steps),tuple(steps))


class PriceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s,cls.p = settings(),prices()
        cls.scorer = Scores({'bins':bins([example()]),'logit':fit([example()])})
        cls.theta = {k:.4 for k in FAMILIES}

    def new(self,arm,paths=None,**kwargs):
        paths = paths or [example()]*8
        return Next(paths,self.p,self.s,self.scorer,shocks('mix',4317),arm,self.theta,**kwargs)

    def test_json_pairs_match_synthetic_tuple_features(self):
        self.assertEqual(self.scorer.evaluate(([400,.9],[11,.6]),45,.8),
                         self.scorer.evaluate(((400,.9),(11,.6)),45,.8))

    def test_price_monotonic_and_ablated(self):
        self.assertGreater(cost('r50',12,42,20)[0],cost('r50',12,42,0)[0])
        self.assertGreater(cost('r10',12,42,8)[0],cost('r150',12,42,8)[0])
        self.assertGreater(cost('r50',12,20,8)[0],cost('r50',12,120,8)[0])
        self.assertEqual(cost('r50',9,20,0,wan_only=True),cost('r50',38,80,30,wan_only=True))

    def test_agrees_with_legacy_scheduling(self):
        for arm in ('take','gate','wait'):
            e = self.new(arm,record=True,observe_points=arm=='take')
            original = Drift(e.plans,self.p,self.s,None,e.shock,arm,record=True)
            a,b = e.run(),original.run()
            self.assertEqual(e.timeline,original.timeline)
            self.assertEqual(e.actions,original.actions)
            self.assertEqual([(r.first,r.finish) for r in a],[(r.first,r.finish) for r in b])

    def test_all_arms_drain(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                e = self.new(arm,[example()]*64)
                rows = e.run();check(e,rows,e.plans)
                self.assertTrue(all(not x.used for x in e.devices.values()))
                if arm not in ('wait','patient'):
                    self.assertEqual(sum(r.waits for r in rows),0)

    def test_history_responds_only_to_confirmed_draws(self):
        e = self.new('take',[example()],observe_points=True)
        e.run()
        point = e.points[0]
        self.assertEqual(point.p,point.adapted)
        self.assertTrue(any(x.p!=x.adapted for x in e.points if x.t>point.t))
        self.assertFalse(any(e.pending))

    def test_prefix_causality(self):
        p = example()
        # First response commits two. Corrupt the *next* not yet computed token
        # and every future target, preserving the visible prefix at the hook.
        rows = list(p.draft)
        rows[2] = (rows[2][0],)+((822,.001),)*14
        other = replace(p,target=p.target[:2]+(871,)*(len(p.target)-3)+(EOS,),draft=tuple(rows))
        for arm in (a for a in ARMS if a!='peek'):
            events = []
            for data in (p,other):
                e = self.new(arm,[data],record=True)
                e.run()
                events.append(e.actions[:2])
            self.assertEqual(*events,arm)
            self.assertEqual(events[0][1][1:3],(2,1))

    def test_forced_paths_differ_by_exactly_one_paid_forward(self):
        ref = self.new('take',observe_points=True);ref.run()
        for point in (ref.points[1],ref.points[-2],ref.points[len(ref.points)//2]):
            actions = []
            outs = []
            for more in (False,True):
                e = self.new('take',fork=(point,more),record=True)
                e.run()
                self.assertEqual(e.moment,point)
                self.assertIsNone(e.force_end)
                outs.append(e.outcome)
                actions.append([x for x in e.actions if x[:2]==(point.rid,point.t)])
            self.assertEqual(actions[0][:-1],actions[1][:-2])
            self.assertEqual(actions[0][-1][3],False)
            self.assertEqual(actions[1][-2][3],True)
            self.assertEqual(actions[1][-1][3],False)
            self.assertLess(actions[1][-2][4],actions[1][-1][4])
            self.assertEqual(outs[1][0]-outs[0][0],1)
            self.assertEqual(outs[1][1]-outs[0][1],label(ref.plans[point.rid],point.t,point.m))

    def test_unmatched_fork_rejected(self):
        ref = self.new('take',observe_points=True);ref.run()
        bad = replace(ref.points[-1],time=-1.)
        with self.assertRaises(ValueError):
            self.new('take',fork=(bad,True)).run()
