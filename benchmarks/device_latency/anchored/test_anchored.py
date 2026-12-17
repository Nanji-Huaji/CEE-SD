"""Offline checks of role placements, source clocks and calculation identities."""

import csv
import math
import unittest
from collections import Counter

import estimate as e
from anchors import Anchors


def table(name):
    with (e.HERE / "tables" / name).open() as f:
        return list(csv.DictReader(f))


class Substitutions(unittest.TestCase):
    def test_endpoint_not_runtime_named_role(self):
        for family in e.FAMILIES:
            self.assertEqual(e.scenarios(family), [("orin", "4090")])
            for m in ("dsd", "dssd", "tk-slt", "cuhlm"):
                self.assertEqual(e.role_mapping(family, m), {"draft": ("orin", e.SMALL[family])})
            self.assertEqual(e.role_mapping(family, "cee"), {
                "little": ("orin", e.SMALL[family]), "draft": ("4090", e.MID[family])
            })
        with self.assertRaises(ValueError):
            e.load("llama", "dssd")  # never consult the archived Middle run by default
        self.assertFalse(e.role_mapping("llama", "sd", "orin", "4060"))

    def test_credit_never_inflates_or_removes_entire_decode_plus_more(self):
        for clean, obs, total_ms in [(1, 2, 1970), (2, 1, 2230), (0.8, 1, 970), (1, 1, 300)]:
            alpha = e.scale_credit(clean, obs, total_ms)
            self.assertLessEqual(alpha, 1)
            self.assertLessEqual(alpha * total_ms, 1000 * clean + 1e-9)

    @unittest.skipUnless(e.D.exists(), "local raw device archive not installed")
    def test_legacy_board_calibrations_and_holes(self):
        A = Anchors(e.D, main20=False)
        self.assertEqual(len(A.cells), 216)
        r = dict(
            op="decode",
            mode="graph_step",
            input_width=1,
            physical_width=1,
            cache_capacity=768,
            kv_before=320,
        )
        q = A.estimate("4060", "qwen3-0.6b", r)
        self.assertAlmostEqual(q["ms"], 10.74804 - 1.21395, places=6)
        self.assertIn("difference", q["grade"])
        self.assertIsNone(A.estimate("orin", "qwen3-0.6b", r))
        b = A.estimate(
            "4060", "qwen3-0.6b", {**r, "mode": "graph_verify", "physical_width": 8, "input_width": 5}
        )
        self.assertTrue(b["proxy_width"])
        self.assertAlmostEqual(b["stress_ms"], 5 * q["ms"])
        self.assertTrue(A.estimate("4060", "qwen3-0.6b", {**r, "kv_before": 450})["kv_extrapolated"])

    def test_scope_and_eight_methods(self):
        full = [r for r in table("estimates.csv") if r["scope"] == "full80"]
        self.assertEqual(len(full), 40)
        self.assertEqual(
            len({(r["family"], r["small_board"], r["middle_board"], r["method"]) for r in full}), 40
        )
        common = [r for r in full if (r["small_board"], r["middle_board"]) == ("4060", "4090")]
        self.assertEqual(Counter(r["family"] for r in common), dict.fromkeys(e.FAMILIES, 8))
        for r in full:
            f = lambda k: float(r[k])
            delta = f("dest_conditional_s") - f("A800_clean_credit_proxy_s")
            self.assertAlmostEqual(delta, f("delta_s"), places=6)
            self.assertAlmostEqual(
                f("conditional_compute_tps"), f("output_tokens") / (f("A800_clean_s") + delta), places=6
            )
            self.assertAlmostEqual(
                f("conditional_native_protocol_tps"),
                f("output_tokens") / (f("native_protocol_baseline_s") + delta),
                places=6,
            )
            self.assertLessEqual(f("width_stress_tps"), f("conditional_compute_tps") + 1e-8)
            self.assertLessEqual(f("no_old_credit_tps"), f("conditional_compute_tps") + 1e-8)
            if r["method"] in ("ar", "sd"):
                self.assertEqual(delta, 0)
                self.assertEqual(f("ledger_comm_s"), 0)
                self.assertEqual(r["status"], "observed_A800_local_reference")
            else:
                self.assertAlmostEqual(
                    f("moved_calls"), f("anchored_calls") + f("missing_calls"), places=6
                )

    def test_native_and_modeled_clocks_separate(self):
        for row in table("estimates.csv"):
            if row["scope"] != "full80":
                self.assertEqual(row["conditional_native_protocol_tps"], "")
        triples = [r for r in table("requests.csv") if r["family"] == "qwen3" and r["method"] == "cee"]
        self.assertEqual(len(triples), 79)
        self.assertEqual(sorted(int(r["ordinal"]) for r in triples), list(range(1, 80)))
        for r in triples:
            self.assertTrue(0 < float(r["source_credit_fraction"]) <= 1)


if __name__ == "__main__":
    unittest.main()
