"""CPU-only regression checks; mutation tests never write the private inputs."""

import hashlib
import json
import unittest

import main20_source as s


class Main20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = s.CSV.read_bytes()
        cls.rows = list(s.table(cls.data))

    def test_inventory(self):
        digest = hashlib.sha256(self.data).hexdigest()
        self.assertEqual(s.SHA.read_bytes(), f"{digest}  main20_inputs.csv\n".encode())
        self.assertEqual(len(self.rows), 45)
        self.assertEqual(len({r["metrics_sha256"] for r in self.rows}), 45)
        archived = {r["config_id"] for r in self.rows}
        self.assertEqual(archived, s.archived_cell_ids())
        current = s.paper.matrix.build_rerun_matrix("main20")
        self.assertEqual(len(current), 45)
        for config in current:
            # Only the nine CEE rows changed identity with log/centi scaling.
            is_cee = config["eval_mode"] == s.MODES["cee"]
            self.assertEqual(s.paper._cell_id(config) in archived, not is_cee)
        self.assertEqual(sum(int(r["tokens"]) for r in self.rows), 602109)
        self.assertEqual(sum(int(r["decodes"]) for r in self.rows), 4800)

    def test_corrected_little_and_native_counters(self):
        for case in s.CASES:
            runs = {
                r["method"]: r
                for r in self.rows
                if r["family"] + "-" + r["task"] == case
            }
            self.assertEqual(set(runs), set(s.MODES))
            c, d = runs["cee"], runs["dssd"]
            self.assertEqual(
                d["source"], f"dssd_20261212_2335/downloaded/full-{case}-dssd"
            )
            self.assertNotEqual(c["uuid"], d["uuid"])
            self.assertNotEqual(c["little_model"], c["draft_model"])
            for method, r in runs.items():
                self.assertEqual(r["decodes"], "160" if case.endswith("-mt") else "80")
                self.assertEqual(r["target_model"], c["target_model"])
                if method != "cee":
                    self.assertEqual(r["draft_model"], c["little_model"])
                self.assertEqual(int(r["little_calls"]), int(r["little_candidates"]))
                self.assertEqual(
                    int(r["draft_calls"]) + int(r["little_accepted"]),
                    int(r["draft_candidates"]),
                )
                self.assertAlmostEqual(
                    float(r["queue_s"]), int(r["target_calls"]) * 0.05
                )
                self.assertGreater(
                    float(r["protocol_s"]), float(r["comm_s"]) + float(r["queue_s"])
                )
        # TK-SLT fallback and CUHLM skips: wire connections are not target forwards.
        for method in ("tk-slt", "cuhlm"):
            self.assertTrue(
                any(
                    r["target_calls"] != r["connections"]
                    for r in self.rows
                    if r["method"] == method
                )
            )

    def test_logical_work(self):
        self.assertEqual(
            s.logical_rows("cee", 5, 12, 9, 4, 10), dict(little=5, draft=14, target=16)
        )
        self.assertEqual(
            s.logical_rows("tk-slt", 0, 12, 12, 4, 10), dict(draft=12, target=16)
        )
        self.assertEqual(
            s.logical_rows("cuhlm", 0, 10, 10, 4, 10), dict(draft=10, target=4)
        )
        with self.assertRaises(ValueError):
            s.logical_rows("cuhlm", 0, 9, 9, 4, 10)

    @unittest.skipUnless(s.FRESH.exists(), "private WAN20 evidence not installed")
    def test_reproducible(self):
        self.assertEqual(s.render(s.build()), (self.data, s.SHA.read_bytes()))

    @unittest.skipUnless(s.FRESH.exists(), "private WAN20 evidence not installed")
    def test_reject_mutations(self):
        case, method, source, files = next(s.local_cells())
        matrix = {r["config_id"] for r in self.rows}
        for name, key, value, why in [
            ("receipt.json", "phase", "smoke", "scope"),
            ("receipt.json", "generated_tokens", 1, "totals"),
            ("protocol.json", "draft_model", "tiny-llama-1.1b", "config"),
            (
                "dist_split_spec_mt_bench_metrics.json",
                "target_forward_times",
                1,
                "hashes",
            ),
        ]:
            obj = json.loads(files[name])
            obj.get("config", obj)[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, why):
                s.audit(
                    case,
                    method,
                    source,
                    {**files, name: json.dumps(obj).encode()},
                    matrix,
                    {},
                )


if __name__ == "__main__":
    unittest.main()
