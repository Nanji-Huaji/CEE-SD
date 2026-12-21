"""Run with python -B -S -m unittest discover -s test -p test_send_horizon.py."""
import unittest
from unittest.mock import Mock, patch

from simulator.engine import Config, Engine
from simulator.headroom import pack
from simulator.send_horizon import HorizonPolicy, Sample, fit, samples
from simulator.send_value import ValuePolicy, features, labels, replay_actions, ridge
from simulator.windows import EOS, LIMIT, Paths, Rule
from tools import send_horizon


class Prices:
    end_ms = 10.
    edge_extra = .05
    max_batch = 16

    @staticmethod
    def lookup(device, kind, batch, kv, q):
        return (8 if device == 'edge' else 20) + .01*kv + .1*q

    def latency(self, first, batch, kv, q):
        return self.lookup(first.device, first.kind, batch, kv, q) + self.edge_extra*(first.device == 'edge')

    @staticmethod
    def width(op):
        return op.q


def path(j):
    target = (*range(27 + j), EOS)
    draft = tuple(tuple((a, .95 if (t + j) % 3 else .2) for a in (target[t:] + (999,)*15)[:15])
                  for t in range(len(target)))
    little = tuple(((777, .4),)*5 if t % 3 == 1 else r[:5] for t, r in enumerate(draft))
    return Paths(j, 45, 0., target, little, draft)


def const(value):
    return (float(value),) + (0.,)*16


class HorizonTest(unittest.TestCase):
    def test_all_legal_states_and_exact_one_step(self):
        data = [path(j) for j in range(4)]
        rule = Rule(3, 4, 0., .6)
        args = rule, Prices(), 20, 50
        w, n = fit([samples(p, *args) for p in data], depth=3)
        one = [(features(pt.l, pt.i, pt.m, LIMIT-pt.t, p.draft[pt.t]), pt.gain)
               for p in data for pt in labels(p, *args, visited=False)]
        self.assertEqual((w[0], n), ridge(one))
        self.assertGreater(n, sum(len(labels(p, *args)) for p in data))
        model = HorizonPolicy(rule.little, w[:1])
        original = ValuePolicy(rule.little, w[0], 16.)
        for p in data:
            for t, draft in enumerate(p.draft):
                obs = LIMIT-t, p.little[t], draft, .6
                self.assertEqual(model.act(*obs), original.act(*obs))

    def test_continuation_teacher_excludes_entire_prompt_at_all_depths(self):
        # Each fold has one constant prompt. Teacher for the negative prompt
        # predicts Q1=3, Q2=5. At two draws left only Q1 can still be used.
        x = (1.,)
        prompts = [[Sample(x, v, left, x if left > 1 else None) for left in (3, 2, 1)]
                   for v in (3., -3.)]
        w, n = fit(prompts, folds=2, depth=3)
        self.assertEqual(n, 6)
        self.assertAlmostEqual(w[0][0], 0.)
        self.assertAlmostEqual(w[1][0], 6/6)
        self.assertAlmostEqual(w[2][0], 8/6)

    def test_unpredictable_next_gain_is_not_an_oracle_option(self):
        # Identical next observations, gains +/-100. E[gain | x] is zero,
        # whereas taking max(0, realized gain) would invent a positive option.
        x = (1.,)
        prompt = [Sample(x, 0., 2, x), Sample(x, 100., 1, None),
                  Sample(x, 0., 2, x), Sample(x, -100., 1, None)]
        w, _ = fit([prompt]*4, depth=9)
        self.assertEqual(w, ((0.,),)*9)

    def test_prefix_only_and_budget_clipping(self):
        model = HorizonPolicy(1, (const(-1), const(2)))
        little, draft = [(1, .9)], [(3, .7)]
        # Stops when only one more draw is possible, even with positive Q2.
        self.assertEqual(model.act(3, little, draft, .7), (1, 0, 1))
        self.assertEqual(model.estimate(1, 0, 1, LIMIT, draft), 2.)
        self.assertEqual(model.act(2, little, draft, .7), (1, 0, 1))
        # Receding H=2 keeps going; the diagnostic H=2 option has only Q1
        # left after its forced draw, so stops immediately without reading #3.
        self.assertEqual(model.act(LIMIT, little, draft*9, .7), (1, 0, 9))
        self.assertEqual(model.option_end(1, 0, 1, LIMIT, draft*2), 2)
        stop = HorizonPolicy(1, (const(1), const(0)))
        self.assertEqual(stop.act(LIMIT, little, draft, .7), (1, 0, 1))
        with self.assertRaises(ValueError):
            model.option_end(1, 0, 1, 2, draft)

    def test_forced_option_telescopes_to_full_replays(self):
        p, rule, prices = path(0), Rule(1, 9, 0., .6), Prices()
        model = HorizonPolicy(1, (const(1),)*4)
        gains = {(s.t, s.m): s.gain for s in labels(p, rule, prices, 20, 50, visited=False)}
        for pt in labels(p, rule, prices, 20, 50)[::7]:
            end = model.option_end(pt.l, pt.i, pt.m, LIMIT-pt.t, p.draft[pt.t])
            self.assertEqual(end, min(pt.m+4, pt.i+10))
            def duration(m):
                plan = pack(p, replay_actions(p, rule, (pt.t, m)), 'branch').plan
                return Engine([plan], Config(requests=1), prices).run().completed[0].latency
            self.assertAlmostEqual(duration(pt.m)-duration(end), sum(gains[pt.t, j] for j in range(pt.m, end)))

    def test_paired_validation_ties_and_replay_order(self):
        self.assertEqual(send_horizon.select([[1, 3], [3, 4], [4, 3], [2, 1]]), 2)
        with self.assertRaises(ValueError):
            send_horizon.select([[1, 3], [3, 4], [4], [2, 1]])
        prices = Mock()
        cell = 'r50', 8
        measure = Mock(return_value={'system_tps': 123.})
        with patch.multiple(send_horizon, create=True, DATA=list(range(3)), PRICES=prices,
                            SETTINGS={cell: {'rule': {'little': 1, 'tail': 9, 'draft_threshold': .6}}},
                            PLANS={cell: ['a', 'b', 'c']}, measure=measure):
            self.assertEqual(send_horizon.tps(*cell, [2, 0, 2, 1], 199), 123.)
            measure.assert_called_once_with(['c', 'a', 'c', 'b'], prices, *cell, 199, False)
            for ids in ([], [-1], [3]):
                with self.assertRaises(ValueError):
                    send_horizon.tps(*cell, ids, 199)
