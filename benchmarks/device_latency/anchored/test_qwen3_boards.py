"""Offline checks for the opt-in Qwen3 target calibrations (no GPU or writes)."""

import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import qwen3_boards as boards
from anchors import Anchors

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "experiments/edge_device_model"
LIVE = D / "live_collection_20261211"
SOURCES = (boards._ORIN, *boards._RTX)


class MissingArchive(unittest.TestCase):
    def test_missing_is_not_another_board(self):
        absent = D.parent / "missing-qwen3-archive"
        with self.assertRaises(FileNotFoundError):
            Anchors(absent, main20=True)
        self.assertEqual(Anchors(absent, main20=False).cells, [])

    def test_digest_checked_before_parsing(self):
        with patch.object(Path, "read_bytes", return_value=b"not JSONL"):
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                Anchors(D.parent / "missing-qwen3-archive", main20=True)


@unittest.skipUnless(
    all((LIVE / name).is_file() for name, _ in SOURCES),
    "local Qwen3 replay archive not installed",
)
class BoardCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = Anchors(D, main20=True)
        cls.new = [
            r for r in cls.a.cells if "live_collection_20261211/" in r["sources"]
        ]

    def test_provenance_and_population(self):
        sources = {
            p: sha
            for p, sha in self.a.sources.items()
            if "live_collection_20261211/" in p
        }
        self.assertEqual(
            sources,
            {(LIVE / p).relative_to(ROOT).as_posix(): sha for p, sha in SOURCES},
        )
        self.assertFalse(any("4060" in p or "/eager/" in p for p in self.a.sources))
        self.assertFalse(
            any(
                "live_collection_20261211/" in p
                for p in Anchors(D, main20=False).sources
            )
        )
        counts = Counter((r["board"], r["mode"], r["n"]) for r in self.new)
        self.assertEqual(
            counts,
            {
                ("orin", "eager_static_prefill", 3): 3,
                ("orin", "graph_step", 10): 6,
                ("orin", "graph_verify", 10): 3,
                ("4090", "eager_static_prefill", 40): 3,
                ("4090", "graph_step", 40): 5,
                ("4090", "graph_verify", 40): 22,
            },
        )
        for r in self.new:
            orin = r["board"] == "orin"
            self.assertEqual(r["model"], "qwen3-0.6b" if orin else "qwen3-1.7b")
            self.assertEqual(
                r["evidence"],
                "pure_forward_orin_20261211"
                if orin
                else "pure_forward_4090_30pt_20261211",
            )
            self.assertEqual(len(r["sources"].split(";")), 1 if orin else 2)
            self.assertEqual(r["clock"], "sync_wall_ms")
            self.assertEqual(r["statistic"], "arithmetic_mean")
            self.assertEqual(r["n_raw"], r["n"])
            self.assertEqual(r["cache_capacity"], 768)

    def test_raw_wall_means_and_logical_advance(self):
        ms = {
            (r["board"], r["kv_before"], r["input_width"], r["physical_width"]): r["ms"]
            for r in self.new
        }
        self.assertEqual(len(ms), 42)
        self.assertAlmostEqual(ms["orin", 0, 411, 411], 164.77136466666664)
        self.assertAlmostEqual(ms["orin", 534, 1, 1], 16.0197754)
        self.assertAlmostEqual(ms["orin", 499, 3, 4], 16.8606111)
        self.assertAlmostEqual(ms["4090", 0, 311, 311], 36.288048)
        self.assertAlmostEqual(ms["4090", 311, 1, 1], 7.281808275)
        self.assertAlmostEqual(ms["4090", 358, 18, 24], 8.3852371)

    def test_missing_shapes_stay_proxies(self):
        step = dict(
            op="decode",
            mode="graph_step",
            input_width=1,
            physical_width=1,
            kv_before=311,
            cache_capacity=768,
        )
        self.assertIsNone(self.a.estimate("4060", "qwen3-0.6b", step))
        self.assertIsNone(self.a.estimate("orin", "qwen15-0.5b", step))
        self.assertTrue(self.a.estimate("orin", "qwen3-0.6b", step)["kv_extrapolated"])
        # Only the proposal stage was measured, not this single forward.
        block = dict(
            step,
            op="verify",
            mode="graph_verify",
            input_width=9,
            physical_width=16,
            kv_before=521,
        )
        price = self.a.estimate("orin", "qwen3-0.6b", block)
        self.assertTrue(price["proxy_width"])
        self.assertIn("physical_bucket_proxy", price["grade"])
        self.assertIn("serial_q_stress", price["grade"])

    def test_conflicting_grid_is_rejected_before_add(self):
        a = Anchors.__new__(Anchors)
        a.D, a.root, a.sources = D, ROOT, {}
        key = ("4090", "qwen3-1.7b", "graph_step", 311, 1, 1, 768, "pure_forward")
        a._raw = {key: [1.0]}
        with self.assertRaisesRegex(ValueError, "conflicting 4090 grid cell"):
            boards.add_calibration(a)
        self.assertEqual(a._raw, {key: [1.0]})

    def test_orin_rejects_bad_identity_and_forward_witness(self):
        rows = list(map(json.loads, (LIVE / boards._ORIN[0]).read_bytes().splitlines()))
        rep = next(
            r
            for r in rows
            if r["event"] == "rep" and r["index"] == 0 and r["kind"] == "verify_k"
        )
        for row, changes in [
            (rows[0], {"device": "NVIDIA GeForce RTX 4060 Laptop GPU"}),
            (rows[0], {"probe_sha256": ""}),
            (rows[2], {"cache_type": "DynamicCache"}),
            (rep, {"mode": "eager"}),
            (rep, {"warmup": True}),
            (rep, {"graph_replays": []}),
            (rep, {"stage": {"actual_gamma": 3}}),
            (rep, {"wall_us": float("nan")}),
        ]:
            with (
                self.subTest(changes=changes),
                patch.dict(row, changes),
                self.assertRaises(ValueError),
            ):
                boards._orin(rows)
        del rep["mode"]
        with self.assertRaisesRegex(ValueError, "Orin mode"):
            boards._orin(rows)

    def test_4090_rejects_bad_model_mode_and_mixed_trials(self):
        rows = list(
            map(json.loads, (LIVE / boards._RTX[0][0]).read_bytes().splitlines())
        )
        model = next(r for r in rows if r["record_type"] == "model")
        summary = next(r for r in rows if r["record_type"] == "summary")
        trial = next(
            r
            for r in rows
            if r["record_type"] == "iteration" and r["clock"] == "sync_wall_ms"
        )
        for row, changes in [
            (model, {"config_sha256": ""}),
            (model, {"hidden_states": False}),
            (summary, {"effective_mode": "eager_fallback"}),
            (trial, {"warmup": True}),
            (trial, {"clock": "cuda_event_ms"}),
            (trial, {"rep": 1}),
            (trial, {"logical_end": 999}),
        ]:
            with (
                self.subTest(changes=changes),
                patch.dict(row, changes),
                self.assertRaises(ValueError),
            ):
                boards._rtx(rows)
        del summary["effective_mode"]
        with self.assertRaisesRegex(ValueError, "4090 summary mismatch"):
            boards._rtx(rows)


if __name__ == "__main__":
    unittest.main()
