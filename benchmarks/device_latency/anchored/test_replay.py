"""Check the portable main20 tables, including the missing-data contract."""

import csv
import json
import unittest
from collections import Counter, defaultdict

import estimate as gsm
import replay
from main20_source import CSV, FRESH

OUT = gsm.HERE.parent / "main20"


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["family"], r["task"], r["method"]


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = {key(r): r for r in rows(CSV)}
        cls.results = rows(OUT / "estimates.csv")
        cls.parts = defaultdict(list)
        for row in rows(OUT / "roles.csv"):
            cls.parts[key(row)].append(row)

    def test_no_retired_inputs(self):
        pins = json.loads((OUT / "input_sha256.json").read_bytes())
        self.assertFalse(any("4060" in k or "dssd" in k.lower() for k in pins))
        self.assertEqual(len(pins), 52)
        self.assertEqual(
            {k for k in pins if k.endswith("main20_inputs.csv")},
            {CSV.relative_to(gsm.ROOT).as_posix()},
        )
        self.assertEqual(
            Counter(r["board"] for r in rows(OUT / "calibration.csv")),
            {"orin": 27, "4090": 141},
        )
        with self.assertRaises(ValueError):
            gsm.paths("qwen3", "dssd")

    def test_all_arms_missingness_and_clocks(self):
        self.assertEqual(len(self.results), 45)
        self.assertEqual({key(r) for r in self.results}, set(self.ref))
        self.assertEqual(
            Counter(r["status"] for r in self.results),
            dict(
                conditional=10, conditional_cross_task=20, **{"missing_orin_0.5B": 15}
            ),
        )
        for r in self.results:
            orig = self.ref[key(r)]
            n = int(r["tokens"])
            wall = float(orig["protocol_s"])
            sync = float(orig["sync_s"])
            self.assertEqual(n, int(orig["tokens"]))
            self.assertAlmostEqual(float(r["a800_sync_tok_s"]), n / sync)
            self.assertAlmostEqual(float(r["a800_wan20_tok_s"]), n / wall)
            self.assertAlmostEqual(
                float(r["wan_B_per_tok"]) * n, float(orig["wan_bytes"]), places=4
            )
            self.assertEqual(r["est_GFLOP_per_token"], orig["est_GFLOP_per_token"])
            parts = self.parts.get(key(r), [])
            if r["family"] == "qwen15":
                self.assertFalse(parts)
                self.assertTrue(
                    all(
                        not r[k]
                        for k in (
                            *replay.SPEEDS,
                            "compute_tok_s",
                            "delta_s",
                            "frontier_3d",
                            "frontier_2d",
                        )
                    )
                )
                continue
            end = float(r["orin_s"])
            edge = float(r["rtx4090_s"])
            self.assertGreater(end, 0)
            self.assertEqual(edge > 0, r["method"] == "cee")
            self.assertAlmostEqual(sum(float(p["dest_s"]) for p in parts), end + edge)
            delta = end + edge - float(r["old_credit_s"])
            self.assertAlmostEqual(delta, float(r["delta_s"]))
            self.assertAlmostEqual(float(r["wan20_tok_s"]), n / (wall + delta))
            self.assertAlmostEqual(float(r["compute_tok_s"]), n / (sync + delta))
            self.assertAlmostEqual(float(r["no_credit_tok_s"]), n / (wall + end + edge))
            self.assertLessEqual(
                float(r["width_stress_tok_s"]), float(r["wan20_tok_s"]) + 1e-10
            )
            for role, device in gsm.role_mapping(r["family"], r["method"]).items():
                group = [p for p in parts if p["runtime_role"] == role]
                self.assertEqual({(p["board"], p["model"]) for p in group}, {device})
                self.assertAlmostEqual(
                    sum(float(p["estimated_calls"]) for p in group),
                    int(orig[role + "_calls"]),
                )
                if r["method"] == "dssd":
                    self.assertEqual({p["price_method"] for p in group}, {"dsd"})
                    self.assertEqual(
                        {p["operation"] for p in group}, {"prefill", "q1", "q2"}
                    )

    def test_dssd_restarts_rejections_and_terminal(self):
        trace = [(108, 1), (64108, 2), (36, 3), (12, 4), (108, 1), (24, 2)]
        self.assertEqual(replay.dssd_q2(trace, 32000, 2, 27), 2)
        for invalid in [
            [(12, 1)],
            [(24, 1), (12, 2), (24, 3)],
            [(24, 1), (64012, 2)],
            [(25, 1)],
            [(24, 2)],
            [(120, 1)],
        ]:
            with self.assertRaises(ValueError):
                replay.dssd_q2(invalid, 32000, 1, 1)
        with self.assertRaises(ValueError):
            replay.dssd_q2(trace, 32000, 2, 26)

    @unittest.skipUnless(FRESH.exists(), "private evidence not installed")
    def test_wire_inference_matches_independent_gamma8_cache_shapes(self):
        # Geometry check only; TK-SLT never supplies prices or traffic to DSSD.
        for family in ("llama", "qwen3"):
            data = FRESH / "downloaded" / f"full-{family}-gsm8k-dssd"
            actual = json.loads((data / "audit.json").read_bytes())["requests"]
            native = json.loads(next(data.glob("*_metrics.json")).read_bytes())
            vocab = json.loads((data / "loaded.json").read_bytes())["shared_vocab"]
            requests = []
            for size, ordinal in native["comm_trace_edge_cloud"]:
                if ordinal == 1:
                    requests.append([])
                requests[-1].append((size, ordinal))
            clean, _, (_, forwards, _) = gsm.load(family, "tk-slt")
            for i in range(1, 8):
                self.assertEqual(clean[i]["gen_ids"], actual[i]["gen_ids"])
                draft = [e for e in forwards[i] if e["role"] == "draft"]
                q2 = replay.dssd_q2(requests[i], vocab, 1, len(draft))
                self.assertEqual(
                    q2,
                    sum(e["op"] == "decode" and e["input_width"] == 2 for e in draft),
                )

    def test_pareto_ties_incomplete_and_cost_tradeoff(self):
        a = dict(wan20_tok_s=2, wan_B_per_tok=3, est_GFLOP_per_token=5)
        b = dict(a, wan20_tok_s=1, est_GFLOP_per_token=4)
        self.assertFalse(replay.dominates(a, a.copy()))
        self.assertTrue(replay.dominates(a, b, work=False))
        self.assertFalse(replay.dominates(a, b))
        with self.assertRaisesRegex(ValueError, "partial panel"):
            list(replay.compare(self.results[1:]))
        case = [r.copy() for r in self.results[:5]]
        case[1]["wan20_tok_s"] = None
        with self.assertRaisesRegex(ValueError, "partial coverage"):
            list(replay.compare(case))

    def test_conditional_frontiers(self):
        for r in self.results:
            if r["family"] == "qwen15":
                continue
            common = r["method"] in ("cee", "cuhlm")
            self.assertEqual(r["frontier_2d"], str(common))
            expected = common or key(r) == ("qwen3", "gsm8k", "tk-slt")
            for field in (
                "frontier_3d",
                "frontier_3d_no_credit",
                "frontier_3d_width_stress",
            ):
                self.assertEqual(r[field], str(expected))
        pairs = rows(OUT / "pairs.csv")
        self.assertEqual(len(pairs), 36)
        self.assertEqual(sum(not r["cee_wan20_gain_pct"] for r in pairs), 12)
        (critical,) = [
            r
            for r in pairs
            if (r["family"], r["task"], r["baseline"]) == ("qwen3", "mt", "tk-slt")
        ]
        self.assertAlmostEqual(
            float(critical["cee_width_stress_gain_pct"]), 0.29, places=2
        )


if __name__ == "__main__":
    unittest.main()
