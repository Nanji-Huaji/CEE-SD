"""Structural tests for the CPU-only, deployment-timed routing experiment."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from simulator.windows import Paths

try:
    from experiments.exp.terminal_20261220 import replay as r
    from experiments.exp.terminal_20261220.check import (
        ORIN,
        ROOT,
        b,
        candidates,
        enrich,
        fixture,
        panel_data,
        records,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"experiments", "experiments.exp", "experiments.exp.terminal_20261220"}:
        raise
    raise unittest.SkipTest("Requires the archived terminal replay") from exc


def small_table():
    return {
        "prefill": {"128": 64.0, "576": 288.0},
        "cached": {str(w): {"320": 10.0 + w, "448": 12.0 + w} for w in (1, 2, 3, 5, 9, 17)},
        "ms": [11.0, 22.0, 33.0],
    }


class EndClock(unittest.TestCase):
    def test_time_and_context(self):
        s = r.Clock(small_table(), False)
        self.assertEqual(s.shape(384, 1), 12.0)
        self.assertEqual(s.price(250.0, 0, 320, 1), 11.0)
        self.assertEqual(s.price(250.0, 750, 320, 1), 22.0)
        self.assertEqual(s.price(2250.0, 750, 320, 1), 11.0)
        self.assertEqual(s.price(1750.0, 0, 0, 384), 192.0)
        self.assertEqual(s.shape(320, 6), 16.0)
        self.assertEqual(s.shape(304, 6), 16.0)
        self.assertEqual(s.shape(520, 6), 18.0)

    def test_normalization_and_prompt_anchor(self):
        from experiments.exp.terminal_20261220.check import normalize

        grid = {320: 11.0, 448: 13.0}
        data = small_table()
        data["ms"] = [normalize(13.0, 448, grid)]
        data["actual"] = {"7": [331, 209.0]}
        clock = r.Clock(data, False)
        self.assertAlmostEqual(clock.price(10, 0, 448, 1), 13.0)
        self.assertAlmostEqual(clock.price(10, 0, 0, 331, 7), 209.0)
        self.assertAlmostEqual(clock.price(10, 0, 0, 333, 7), 210.0)
        with self.assertRaises(KeyError):
            clock.price(10, 0, 0, 331, 8)

    def test_graph_prices(self):
        q = r.Clock(small_table(), True)
        for low, high, cell in ((4, 4, 3), (5, 8, 5), (9, 16, 9), (17, 17, 17)):
            for w in range(low, high + 1):
                self.assertEqual(q.shape(320, w), q.shape(320, cell))
        with self.assertRaises(AssertionError):
            q.shape(320, 18)

    def test_latency_visibility(self):
        pending = []
        e = SimpleNamespace(
            devices_end=[r.Clock(small_table(), True)],
            phase=[0],
            billing=[r.Counter()],
            period=[11.0],
            route=b.Route("round"),
            lag=100.0,
            schedule=lambda *x: pending.append(x),
        )
        e.reading = lambda *args: r.Service.reading(e, *args)
        req = SimpleNamespace(user=0)
        for params in ((0, 0, 320), (200, 320, 3), (1000, 323, 1)):
            r.Service.cost(e, req, *params)
        self.assertEqual(e.period, [11.0])
        self.assertEqual(len(pending), 1)
        time, cb, *args = pending[0]
        self.assertAlmostEqual(time, 1122.09375)
        cb(*args)
        self.assertGreater(e.period[0], 11.0)


class DeploymentPaths(unittest.TestCase):
    def setUp(self):
        draft = tuple(
            tuple((k, 0.8) for k in group)
            for group in ((2, 3, 4, 5, 6), (3, 4, 5, 6, 7), (8, 2, 3, 4, 5))
        )
        self.p = Paths(42, 320, 0.0, (2, 1, 8), (), draft)

    def test_shared_error_then_diverge(self):
        x = enrich([self.p], {(42,): [2, 3, 9]}, {(42, 1): [4, 7]})[42]
        self.assertEqual([a[0] for a in x.little[0]], [2, 3, 4, 7])
        self.assertEqual([a[0] for a in x.little[2]], [9])

    def test_missing_data_cannot_extend_branch(self):
        with self.assertRaises(AssertionError):
            enrich([self.p], {(42,): [2, 3, 9]}, {(42, 1): [4]})
        with self.assertRaises(KeyError):
            enrich([self.p], {(42,): [2, 3, 9]}, {})

    def test_same_final_id_probe(self):
        x = enrich([self.p], {(42,): [2, 1, 8]}, {(42, 2): [2, 3, 4, 5]})[42]
        self.assertEqual([a[0] for a in x.little[2]], [8, 2, 3, 4, 5])


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = fixture()
        assert d == b.s.get(ROOT / "fixtures.json")
        table, _ = panel_data("orin", records(ORIN / "panel.jsonl"), d["stream"])
        paths, rows, _, _ = candidates(
            b.t.peer.PANEL, "orin", ORIN, "cached_candidates.jsonl", "candidates.jsonl"
        )
        assert sum(x["same_cloud"] for x in rows) == 6468
        # The other clock is deliberately synthetic, never included in results.
        cls.env = patch.multiple(
            r,
            CLOCKS={
                "orin": r.Clock(dict(table, ms=[10.5]), True),
                "int8": r.Clock(small_table(), False),
            },
            PATHS={"orin": paths, "int8": paths},
            create=True,
        )
        cls.env.start()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()

    def test_asymmetric_windows_have_same_direct_rounds_as_original(self):
        for windows in [(3, 1, 0), (4, 2, 1), (5, 4, 4)]:
            e = r.instance(27, "direct", windows, record=True)
            rows = e.run()
            e.audit(rows)
            for x in rows:
                w, l = e.window(x)
                turns = list(b.t.peer.windows(x.plan.path, f"L{w}x{l}"))
                self.assertEqual(len(turns), x.rounds)
                self.assertEqual(sum(z.up + z.down for z in turns), x.wan_bytes)
                self.assertEqual(sum(z.fresh + z.proactive for z in turns), x.calls)
                self.assertEqual(e.billing[x.user]["prefill"], 1)

    def test_edge_only_surface_never_drafts(self):
        row = r.trial(("smoke", 421, "no_little", (4, 1, 1)))
        self.assertEqual(row["int8_calls"], 0)
        self.assertEqual(row["int8_edge"], 1)
        self.assertEqual(row["orin_edge"], 0)
        e = r.instance(28, "no_little", (4, 1, 1))
        rows = e.run()
        e.audit(rows)
        for q in rows:
            self.assertEqual((q.uploads, q.stops, e.stats[q.rid]["hint_bytes"]), (0, 0, 0))

    def test_exit_with_complete_kv_but_no_logits(self):
        e = r.instance(31, "live8", (4, 2, 1))
        p = SimpleNamespace(path=SimpleNamespace(prompt_len=335))
        request = SimpleNamespace(user=0, rid=0, plan=p, delivered=125, end_kv=460, calls=3, end_ms=10.0)
        e.now = 500.0
        e.direct(request)
        self.assertEqual(e.sessions[0].counts["recompute_tail"], 1)
        self.assertEqual(request.end_kv, 461)
        self.assertEqual(e.billing[0]["step"], 2)
        self.assertEqual(e.billing[0]["prefill"], 0)

    def test_endpoints_and_handoffs(self):
        for mode in ("live4", "live8", "tier", "edge"):
            row = r.trial(("smoke", 422, mode, (5, 2, 1)))
            if mode == "edge":
                self.assertEqual(row["orin_edge"], 1.0)
            if mode.startswith("live"):
                self.assertGreater(row["switches"], 0)
            self.assertGreater(row["int8_calls"], 0)


if __name__ == "__main__":
    unittest.main()
