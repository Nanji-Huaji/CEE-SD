"""CPU only: python -B -S -m unittest discover -s test -p test_confirm_stopping.py"""
import unittest
from unittest.mock import Mock, patch

from simulator.engine import Engine
from simulator.send_shortcut import single
from simulator.send_value import committed, ridge
from simulator.windows import EOS, LIMIT, Paths
from tools import confirm_stopping as cs


class Prices:
    max_batch = 1
    edge_extra = .05

    @staticmethod
    def width(op):
        return op.q

    @staticmethod
    def lookup(device, kind, b, kv, q):
        # Distinguish prefill, KV gaps and widths. Include a deliberately
        # nonmonotone cached price so the DP cannot prune legal lengths.
        base = {'decode': 8., 'verify': 13., 'cached': 5.}[kind]
        return base + .02*kv + .4*q + (4. if device == 'cloud' and q == 2 else 0.)

    def latency(self, op, b, kv, q):
        return (self.lookup(op.device, 'cached' if kv else op.kind, b, kv, q)
                + self.edge_extra*(op.device == 'edge'))


def fixture(temp=.8):
    y = (11, 12, 13, 14, 15, EOS)
    rows = []
    for t in range(len(y)):
        # t=0 ends in full acceptance (gap 2); t=2 rejects on its first ID.
        # No future canonical ID is part of the resulting local fork.
        local = tuple((token, .82) for token in y[t:]) if t != 2 else ()
        rows.append((local+((999, .9),)*15)[:15])
    return Paths(0, 33, temp, y, (), tuple(rows))


def duration(path, widths, net='r10'):
    result = Engine([cs.program(path, widths)], cs.config(net), Prices()).run()
    return result.completed[0].latency


def enumerate_schedules(path, t=0):
    if t == len(path.target):
        yield []
        return
    for m in range(1, cs.bound(t)+1):
        k = committed(path, t, m)
        for suffix in enumerate_schedules(path, t+k):
            yield [m, *suffix]


class StoppingTest(unittest.TestCase):
    def test_oracle_matches_exhaustive_legal_schedules(self):
        path = fixture()
        nodes, _, optimum = cs.solve(path, cs.config('r10'), Prices(), .55)
        m, estimated = cs.actions(path, nodes, 'oracle', None)
        self.assertEqual(m[0], 1)
        self.assertEqual(nodes[0].moves[0][1:], (2, 2))
        self.assertEqual({x[1:] for x in nodes[2].moves}, {(3, 1)})
        self.assertAlmostEqual(optimum, estimated)
        self.assertAlmostEqual(optimum, duration(path, m))
        self.assertAlmostEqual(optimum, min(duration(path, a) for a in enumerate_schedules(path)))

    def test_ridge_labels_use_risk_continuation_not_oracle(self):
        path = fixture(0.)
        nodes, baseline, _ = cs.solve(path, cs.config('slow'), Prices(), .55)
        def force(m):
            a = [1, m]
            t = 2+committed(path, 2, m)
            while t < len(nodes):
                m = nodes[t].risk
                a.append(m)
                t += committed(path, t, m)
            return duration(path, a, 'slow')
        self.assertAlmostEqual(force(nodes[2].risk), baseline)
        for m, y in enumerate(nodes[2].gains, 1):
            self.assertAlmostEqual(y, force(m)-force(m+1))
        self.assertFalse(nodes[0].gains)

    def test_all_wans_match_engine_with_first_send_and_clipped_eos(self):
        for net in cs.NETWORKS:
            cfg = cs.config(net)
            data = [fixture(temp) for temp in (0., .8)]
            coef, count = ridge(cs.samples(data, cfg, Prices(), .55))
            self.assertEqual(count, 2*5*9)
            self.assertEqual(len(coef), len(cs.FEATURES))
            for path in data:
                rows = cs.replay(path, cfg, Prices(), .55, coef)
                self.assertEqual(len({r['ttft_ms'] for r in rows}), 1)
                for r in rows:
                    self.assertEqual(r['widths'].split(':')[0], '1')
                    self.assertEqual(r['tokens'], 6)
                    self.assertLess(r['check_error_ms'], 1e-9)
                control = single(path, 'F', 10, .55, send_first=True).plan
                self.assertEqual(rows[0]['ms'], Engine([control], cfg, Prices()).run().completed[0].latency)

    def test_causal_prefix_and_length_constraints(self):
        # Any read of a future draw would raise IndexError here.
        stop = (-1.,)+(0.,)*(len(cs.FEATURES)-1)
        go = (1.,)+(0.,)*(len(cs.FEATURES)-1)
        self.assertEqual(cs.predict([(1, .6)], 1, .8, stop), 1)
        self.assertEqual(cs.predict([], 0, .8, go), 1)
        self.assertEqual(cs.predict([], LIMIT-1, .8, go), 1)
        self.assertEqual(cs.predict([(1, .6)]*9, 2, .8, go), 10)
        self.assertEqual(cs.predict([(1, .6)], LIMIT-3, .8, go), 2)
        with self.assertRaises(ValueError):
            cs.program(fixture(), [2, 1])
        with self.assertRaises(ValueError):
            cs.program(fixture(), [1, 11])
        with self.assertRaises(ValueError):
            cs.program(fixture(), [1])

    def test_one_token_request_has_no_optimizable_rounds(self):
        p = Paths(3, 44, .8, (EOS,), (), (((123, .5),),))
        rows = cs.replay(p, cs.config('slow'), Prices(), .25, ())
        self.assertEqual(len({r['ms'] for r in rows}), 1)
        self.assertTrue(all(r['widths'] == '1' and r['ms'] == r['ttft_ms'] for r in rows))

    def test_pool_before_dividing(self):
        rows = [dict(tokens=10, ms=40, base_ms=10, rounds=2, sent=10),
                dict(tokens=20, ms=60, base_ms=140, rounds=4, sent=18)]
        data = cs.aggregate(rows)
        self.assertEqual(data['tps'], 300.)
        self.assertEqual(data['gain_pct'], 50.)

    def test_fit_is_historical_validation_only(self):
        # Do not load any files or write models when the split is incomplete.
        with patch.object(cs, 'inputs'), patch.object(cs, 'prices'), \
                patch.object(cs, 'load_paths', return_value=[]) as load, \
                patch.object(cs, 'prompt_ids', return_value={}):
            with self.assertRaises(ValueError):
                cs.fit(Mock())
            load.assert_called_once_with(cs.BASE, 'valid')

    def test_changed_freeze_prevents_test_read(self):
        with patch.object(cs, 'digest', return_value='edited'), \
                patch.object(cs.Path, 'read_bytes', side_effect=[b'{}', b'{"frozen_sha256":"original"}']), \
                patch.object(cs, 'load_paths') as load:
            with self.assertRaisesRegex(ValueError, 'Modified model'):
                cs.evaluate(cs.Path('model'), cs.BASE)
            load.assert_not_called()
