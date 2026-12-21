"""No queue oracle: compare complete programs and reconstruct edge-visible load."""
import unittest
from unittest.mock import patch

from simulator.arp_live import simulate
from simulator.engine import Config, Engine
from simulator.send_pressure import Load, PressureEngine, prepare
from simulator.window_rl import Policy, rollout
from simulator.windows import EOS, LIMIT, Paths, Rule, decide
from tools import send_pressure as runner


class Prices:
    max_batch = 4
    end_ms = .03

    def width(self, op):
        return op.q

    def latency(self, first, batch, kv, q):
        return 1.0 if first.device == 'edge' else 2.0

    def configure(self, rule, overhead):
        assert rule.policy == 'send' and overhead == .05


def path(index, n, temp=0.):
    target = (*range(n-1), EOS)
    draft, little = [], []
    for t in range(n):
        d = [(target[j] if j < n else 900, .88) for j in range(t, t+15)]
        if t % 4 == 1:
            d[1] = (901, .2)
        draft.append(tuple(d))
        if t % 3 == 0:
            d[1] = (902, .3)
        little.append(tuple(d[:5]))
    return Paths(index, 40+index, temp, target, tuple(little), tuple(draft))


POLICY = Policy(2, (.92, 0., 0., 0., .3, 0., 0., 0., 0.), False)


class PressureTests(unittest.TestCase):
    def test_competition_and_capacity_boundary(self):
        load = Load(120, 20, 60, 1, 50, 200)
        self.assertFalse(load.trigger('full'))  # an exact fit is admitted
        self.assertTrue(load.trigger('contest'))
        self.assertTrue(load.trigger('slot'))
        over = Load(120, 21, 60, 1, 50, 200)
        self.assertTrue(over.trigger('full'))
        self.assertFalse(over.trigger('slot'))
        self.assertFalse(Load(120, 21, 60, 0, 0, 200).trigger('contest'))
        with self.assertRaises(ValueError):
            PressureEngine([prepare(path(0, 1), POLICY)], Config(edges=2), Prices(), 'off')

    def test_both_forks_equal_independent_replays_including_rollbacks_and_repeats(self):
        a, b = path(0, 128), path(1, 37, .8)
        data = [a, b, b]
        forks = [prepare(p, POLICY) for p in data]
        cfg = Config(users=8, requests=15, warmup=3, batch=4, wan_mbps=.5, cloud_kv=750)
        prices = Prices()
        expected = Engine([rollout(p, POLICY).plan for p in data], cfg, prices).run()
        off = PressureEngine(forks, cfg, prices, 'off').run()
        self.assertEqual(expected.completed, off.completed)
        self.assertEqual(expected.tokens_in_window, off.tokens_in_window)

        def first(remaining, little, draft, feedback, *_):
            if remaining == LIMIT:
                return decide(Rule(POLICY.little, 0), remaining, little, draft)
            return POLICY.act(remaining, little, draft, feedback)

        expected, _ = simulate(data, cfg, prices, first)
        engine = PressureEngine(forks, cfg, prices, 'fixed0')
        actual = engine.run()
        self.assertEqual(expected.completed, actual.completed)
        self.assertEqual(expected.tokens_in_window, actual.tokens_in_window)
        self.assertEqual(runner.metrics(engine, actual)['changed_rate'], 1.)
        self.assertEqual(runner.metrics(engine, actual)['control_bytes'], 0)

    def test_ledger_tracks_actual_start_not_enqueue_and_only_visible_peers(self):
        fork = prepare(path(0, 9), POLICY)
        cfg = Config(users=6, requests=6, lan_mbps=1., lan_rtt=5., wan_mbps=.03,
                     wan_rtt=50., cloud_kv=2*fork.normal.plan.reserve)
        engine = runner._Wave([fork], cfg, Prices(), 'fixed0')
        result = engine.run()
        self.assertEqual((engine.flying, engine.queued, engine.pending_tokens), (0, 0, 0))
        self.assertTrue(any(e.load.queued > 0 for e in engine.log.values()))
        self.assertLess(engine.log[0].load.others, cfg.users-1)
        self.assertEqual(len(result.completed), cfg.users)
        for r in result.completed:
            e = engine.log[r.rid]
            now = e.decision_ms
            flight = queued = others = 0
            for rid, peer in engine.log.items():
                if rid == r.rid:
                    continue
                visible = (rid+1)*320*.008/cfg.lan_mbps + cfg.lan_rtt
                if visible <= now < peer.enqueue_ms:
                    others += 1
                if peer.enqueue_ms < now < peer.start_ms:
                    queued += peer.load.own
                if peer.start_ms <= now < peer.ack_ms:
                    flight += peer.load.own
            self.assertEqual(e.load, Load(flight, queued, 184, others, 184*others, cfg.cloud_kv))
            self.assertEqual(now, e.enqueue_ms)
            self.assertAlmostEqual(e.ack_ms, r.finish - cfg.lan_rtt/2 - r.plan.steps[-1].size*.008)

    def test_selection_excludes_warmup_only_and_fixed_control(self):
        scores = {m:[2., 2.] for m in runner.MODES}
        changes = {m:[1, 1] for m in runner.MODES}
        scores['fixed0'] = [20., 20.]
        scores['slot'] = [11., 11.]
        changes['slot'] = [1, 0]
        self.assertEqual(runner.choose(scores, changes), 'off')
        scores['contest'] = [3., 2.]
        self.assertEqual(runner.choose(scores, changes), 'contest')

    def test_tps_preserves_order_repeated_paths_and_seed(self):
        data = [path(0, 25), path(1, 40, .8), path(2, 7)]
        forks = [prepare(p, POLICY) for p in data]
        meta = dict(batch=4, warmup=3, test_requests=15, cloud_kv=768)
        settings = {('r150', 8):dict(selected='contest', policy=dict(little=2))}
        ids = [2, 0, 2, 1, 2]
        cfg = Config(users=8, requests=15, warmup=3, batch=4, cloud_kv=768, wan_rtt=150, seed=4321)
        expected = PressureEngine([forks[i] for i in ids], cfg, Prices(), 'contest').run()
        with patch.multiple(runner, create=True, DATA=data, META=meta, SETTINGS=settings,
                            PRICES=Prices(), _forks=lambda n,u:forks):
            self.assertEqual(runner.tps('r150', 8, ids, 4321),
                             1000*expected.tokens_in_window/(expected.stop-expected.start))
            with self.assertRaises(ValueError):
                runner.tps('r150', 8, [-1], 4321)


if __name__ == '__main__':
    unittest.main()
