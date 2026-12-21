import unittest
from dataclasses import replace
from unittest.mock import patch

from simulator.engine import Config, Engine
from simulator.headroom import pack
from simulator.windows import Paths, Rule, replay
from tools.send_pairs import Wave, branch, candidates, pair, run_wave


RULE = Rule(1, 2, 0., .5)


def path(n=12, index=7, weak=(), inner=False):
    ids = tuple(range(n))
    draft = tuple(tuple((j, .1 if j in weak else .9) for j in range(t, t+15)) for t in ids)
    little = tuple(((t if inner else 1000, .9),) for t in ids)
    return Paths(index, 320, .8, ids, little, draft)


class Prices:
    max_batch = 16
    end_ms = 1.

    def width(self, op):
        return op.q

    def latency(self, first, batch, kv, q):
        return batch + .01*q + (.05 if first.device == 'edge' else 0.)


class SendPairs(unittest.TestCase):
    def test_actual_prefixes_and_both_decisions(self):
        p = path(n=10)
        plan = replay(p, RULE).plan
        points = list(candidates(p, RULE, plan))
        # t=8 is still governed by the protocol limit, not future EOS.
        self.assertEqual([(x.t, x.m, x.sent) for x in points],
                         [(t, m, 3) for t in (0, 4, 8) for m in (1, 2, 3)])
        capped = points[2]
        self.assertEqual(branch(p, RULE, capped, 0), (plan, 4))
        # The original policy stops at tail=2, but one more is physically legal.
        self.assertEqual(branch(p, RULE, capped, 1)[1], 5)
        self.assertEqual(branch(p, RULE, points[-1], 1)[1], 2)

    def test_exclude_physical_tail_and_sequence_caps(self):
        p = path(n=128, inner=True)
        rule = Rule(1, 9, 0., .5)
        points = list(candidates(p, rule, replay(p, rule).plan))
        self.assertEqual([x.m for x in points if x.t == 0], list(range(2, 11)))
        self.assertEqual([x.m for x in points if x.t == 120], list(range(2, 7)))
        self.assertTrue(all(x.i == 1 and x.d == x.m-2 for x in points))

    def test_force_only_one_round_then_reapply_same_rule(self):
        p = path(weak=(6,))
        original = replay(p, RULE).plan
        point = next(x for x in candidates(p, RULE, original) if (x.t, x.m) == (4, 1))
        stop, k0 = branch(p, RULE, point, 0)
        plus, k1 = branch(p, RULE, point, 1)
        # Stop reaches t=6, where the confidence rule immediately sends.
        # Plus reaches t=7, where it sends three. Neither arm sends three at t=4.
        self.assertEqual((k0, k1), (2, 3))
        self.assertEqual(stop, pack(p, [(1, 0, m) for m in (3, 1, 1, 3)], str(RULE)).plan)
        self.assertEqual(plus, pack(p, [(1, 0, m) for m in (3, 2, 3, 3)], str(RULE)).plan)
        self.assertEqual(stop.steps[:point.cut], plus.steps[:point.cut])

    def test_extra_rejection_no_commit_and_no_selection_by_hit(self):
        # For this fixture the fixed RNG draws the first of four positions.
        # Only change the unseen next draw, never the original send at t=0.
        p = path(n=3, index=11, weak=(0,))
        first = (p.draft[0][0], (999, .95), *p.draft[0][2:])
        mismatch = replace(p, draft=(first, *p.draft[1:]))
        cfg = Config(users=1, requests=1)
        rows = []
        for item in (p, mismatch):
            plan = replay(item, RULE).plan
            rows.append(pair('test', cfg, Prices(), RULE, item, [plan], 0))
        self.assertEqual([r['extra'] for r in rows], [1, 0])
        for r in rows:
            self.assertEqual((r['t'], r['m'], r['decision']), (0, 1, 'stop'))
            self.assertEqual(r['gain_ms'], r['stop_ms'] - r['plus_ms'])
            self.assertEqual(r['batch_gain_ms'], r['gain_ms'])
        self.assertEqual(rows[0]['stop_ms'], Engine([plan], cfg, Prices()).run().stop)

    def test_wave_has_fixed_order_shared_gpu_and_no_refill(self):
        items = [path(32, 15), path(4, 29), path(36, 41)]
        plans = [replay(p, RULE).plan for p in items]
        cfg = Config(users=3, requests=3, batch=3)
        sim = Wave(plans, cfg, Prices(), 1, 3)
        result = sim.run()
        requests = sorted(result.completed, key=lambda r: r.rid)
        self.assertEqual(sim.sent, 3)
        self.assertEqual([r.plan.index for r in requests], [15, 29, 41])
        self.assertTrue(all(r.arrival == 0 for r in requests))
        self.assertTrue(any(r.edge_wait > 0 for r in requests))
        self.assertLess(requests[1].latency, result.stop)
        row = pair('test', cfg, Prices(), RULE, items[1], plans, 1)
        self.assertEqual(row, pair('test', cfg, Prices(), RULE, items[1], plans, 1))
        self.assertEqual(row['batch_gain_ms'], row['batch_stop_ms']-row['batch_plus_ms'])
        self.assertLess(row['stop_ms'], row['batch_stop_ms'])

    def test_reject_altered_pre_action_history(self):
        p = path()
        plans = [replay(p, RULE).plan]
        cfg = Config(requests=1)
        with patch('tools.send_pairs.run_wave', side_effect=[(1., 1., 'a'), (1., 1., 'b')]):
            with self.assertRaisesRegex(ValueError, 'histories differ'):
                pair('test', cfg, Prices(), RULE, p, plans, 0)
        with self.assertRaisesRegex(ValueError, 'missed the intervention'):
            run_wave(plans, cfg, Prices(), 0, len(plans[0].steps))
