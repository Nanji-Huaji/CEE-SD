import unittest
from dataclasses import replace

from simulator.engine import Config
from simulator.window_rl import Policy
from simulator.windows import EOS, LIMIT, Paths
from tools.little_values import estimate


class Prices:
    edge_extra = .05

    @staticmethod
    def lookup(device, part, batch, kv, q):
        assert (part, batch) == ('cached', 1)
        if device == 'edge':
            return 1. + kv * .01 + q * .1
        assert device == 'cloud'
        return 3. + kv * .02 + q * .2


class LittleValuesTest(unittest.TestCase):
    cfg = Config(wan_rtt=5., wan_mbps=.8, batch=16)
    policy = Policy(2, (0.,) * 9, False)

    def test_savings_and_bonus_gap(self):
        target = (7, 5, 6, EOS)
        draft = tuple(tuple((x, .5) for x in target[t:]) + ((8, .5),) * 14 for t in range(4))
        good = Paths(0, 10, 0., target, draft, draft)
        bad = replace(good, temp=.8, little=(((9, .5),) * 5,) * 4)
        values = estimate([good, bad], self.policy, .4, self.cfg, Prices())
        self.assertEqual(set(values), {0., .8})
        for l in range(4):
            self.assertAlmostEqual(values[.8][l], -.1 * l)
        self.assertEqual(values[0.][0], 0.)
        # SKIP sends one. Only at t=1 does TAKE save a whole extra round:
        # t=3, edge (kv=11,q=2) 1.36, cloud (12,2) 3.64, WAN 5.20.
        # Each matched ID adds .10 edge + .20 cloud + .08 serialization now.
        for l in (1, 2, 3):
            self.assertAlmostEqual(values[0.][l], (1.36 + 3.64 + 5.20) / 3 - .38 * l)

    def test_tail_and_width_caps_even_before_early_eos(self):
        draft = (((8, 1.),) * 15,) * 2
        path = Paths(0, 10, 0., (7, EOS), draft, draft)
        policy = replace(self.policy, weights=(1.,) + (0.,) * 8)
        values = estimate([path], policy, .4, self.cfg, Prices())
        # SKIP m=10 vs TAKE m=13: same nine tail calls, shifted by 3 KV.
        self.assertAlmostEqual(values[0.][3], -(.3 + 9 * .03 + .6 + .24))

    def test_only_eligible_noninitial_prefixes_count(self):
        draft = ((8, .5),) * 15
        miss = ((9, .5),) * 5
        little = (miss,) * (LIMIT - 5) + (draft,) * 5
        path = Paths(0, 10, 0., (7,) * (LIMIT - 1) + (EOS,), little, (draft,) * LIMIT)
        values = estimate([path], self.policy, .4, self.cfg, Prices())
        # Draft always misses Target. Only the final 4-l eligible prefixes match Little.
        for l in (1, 2, 3):
            matched = (4 - l) / (LIMIT - l - 2)
            self.assertAlmostEqual(values[0.][l], -l * (.1 + .28 * matched))
