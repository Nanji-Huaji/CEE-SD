"""CPU-only architecture report checks; no model or experiment data needed."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import ce_arch_report as report


def grid(arms="CE", temps=(0.0,), questions=2, scenario="net"):
    return [
        dict(
            scenario=scenario,
            arm=a,
            window=f"{a}-w",
            temp=t,
            index=i,
            prompt_id=f"p{i}",
            seed=100 * i + round(t * 10),
            gen_ids=list(range(4 * (i + 1))),
            correct=i == 0,
            time=i + 1,
            estimate_s=2 + 4 * i,
            network_s=0.5,
            compute_s=1.5 + 4 * i,
            wan_bytes=50 * (i + 1),
            rounds=(4 if a == "A" else 2) * (i + 1),
        )
        for i in range(questions)
        for t in temps
        for a in arms
    ]


class TestArchitectureReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "priced.jsonl"

    def write(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return self.path

    def test_cli_scenarios_pairs_and_exclusive_output(self):
        rows = grid("ABCDEF", (0, 0.7)) + grid("CEF", scenario="other")
        rows[-1]["gen_ids"] = [9] * 128
        rows[-4]["gen_ids"][0] = 9  # Different sequence even at equal length.
        self.write(reversed(rows))
        out = self.path.parent / "report"
        cmd = [sys.executable, "-B", "-m", "tools.ce_arch_report", self.path]
        root = Path(report.__file__).parents[1]
        subprocess.run([*cmd, "--out", out], cwd=root, check=True)
        data = json.loads((out / "summary.json").read_text())
        self.assertEqual(data, report.make_report(self.write(rows)))
        self.assertEqual(
            data["bootstrap"], dict(unit="question", samples=10000, seed=1234)
        )
        s = data["scenarios"]["net"]
        self.assertEqual(s["pooled"]["positive"], s["temperatures"]["0.7"])
        p = s["pooled"]["all"]
        self.assertEqual((p["questions"], p["rows_per_arm"]), (2, 4))
        self.assertEqual(p["groups"]["A"]["rounds_per_128_tokens"], 128)
        self.assertIn("cloud forward", data["rounds_note"])
        self.assertEqual(
            [pair["candidate"] + pair["base"] for pair in p["paired"]],
            ["EC", "FC", "EF", "CB", "ED", "CA", "EA"],
        )
        other = data["scenarios"]["other"]["pooled"]
        self.assertEqual(list(other), ["all"])
        self.assertEqual(other["all"]["groups"]["F"]["at_128"], 1)
        pair = other["all"]["paired"][1]
        self.assertEqual(pair["exact_sequences"], 0)
        self.assertIsNone(pair["exact_estimated_tps_change_pct"])
        with (out / "groups.csv").open(newline="") as stream:
            groups = list(csv.DictReader(stream))
        with (out / "paired.csv").open(newline="") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(groups), 4 * 6 + 2 * 3)
        self.assertEqual(len(pairs), 4 * 7 + 2 * 3)
        temps = {r["temperature"] for r in groups}
        self.assertEqual(temps, {"0.0", "0.7", "all", "positive"})
        self.assertEqual(pairs[-1]["exact_estimated_tps_change_pct"], "")
        before = {f: f.read_bytes() for f in out.iterdir()}
        with self.assertRaises(FileExistsError):
            report.write_report(data, out)
        self.assertEqual(before, {f: f.read_bytes() for f in out.iterdir()})

    def test_totals_percentiles_changes_and_exact_subset(self):
        rows = grid()
        rows[1].update(time=2, estimate_s=4, compute_s=3.5, rounds=1)
        rows[3].update(time=3, estimate_s=2, compute_s=1.5, rounds=5, gen_ids=[7] * 6)
        s = report.make_report(self.write(rows))["scenarios"]["net"]["pooled"]["all"]
        e = s["groups"]["E"]
        self.assertEqual((e["generated_tokens"], e["correct"], e["at_128"]), (10, 1, 0))
        self.assertEqual((e["time"], e["network_s"], e["compute_s"]), (5, 1, 5))
        self.assertEqual(e["estimated_tps"], 10 / 6)
        self.assertEqual(e["protocol_tps"], 10 / 6)
        self.assertEqual(e["decode_tps"], 10 / 5)
        self.assertEqual(e["rounds_per_128_tokens"], 128 * 6 / 10)
        self.assertEqual(e["wan_bytes_per_token"], 150 / 10)
        self.assertAlmostEqual(e["p95_ms_per_token"], 0.95 * 1000 + 0.05 * 2000 / 6)
        (p,) = s["paired"]
        self.assertAlmostEqual(p["estimated_tps_change_pct"], 100 * (10 / 6 / 1.5 - 1))
        self.assertAlmostEqual(p["protocol_tps_change_pct"], 100 * (10 / 6 / 3 - 1))
        self.assertEqual(p["decode_tps_change_pct"], -50)
        self.assertAlmostEqual(p["rounds_per_128_tokens_delta"], 128 * (0.6 - 0.5))
        # Each single-question extreme has probability 1/4 in a two-question draw.
        self.assertEqual(p["estimated_tps_low95_pct"], -50)
        self.assertEqual(p["estimated_tps_high95_pct"], 125)
        self.assertEqual(p["rounds_per_128_tokens_delta_low95"], -32)
        self.assertAlmostEqual(p["rounds_per_128_tokens_delta_high95"], 128 / 3)
        self.assertEqual(p["exact_sequences"], 1)
        self.assertEqual(p["exact_estimated_tps_change_pct"], -50)
        self.assertEqual(p["exact_rounds_per_128_tokens_delta"], -32)

    def test_cluster_both_arms_and_all_selected_temperatures_by_question(self):
        rows = grid(temps=(0, 0.2, 0.7), questions=4)
        for r in rows:
            if r["temp"]:
                r["window"] = "positive"
                # Swapping costs and rounds within each question cancels only
                # when resampling complete questions, shared by both arms.
                if (r["temp"] == 0.2) == (r["arm"] == "E"):
                    r["estimate_s"] += r["index"] + 1
                    r["compute_s"] += r["index"] + 1
                    r["rounds"] -= 1
        s = report.make_report(self.write(reversed(rows)))["scenarios"]["net"]
        first = s["temperatures"]["0.2"]["paired"][0]
        self.assertLess(first["estimated_tps_change_pct"], 0)
        self.assertIsNone(s["pooled"]["all"]["groups"]["C"]["window"])
        self.assertEqual(s["pooled"]["positive"]["groups"]["C"]["window"], "positive")
        for section in s["pooled"].values():
            (p,) = section["paired"]
            for bound in ("low95", "high95"):
                self.assertEqual(p[f"estimated_tps_{bound}_pct"], 0)
                self.assertEqual(p[f"rounds_per_128_tokens_delta_{bound}"], 0)

    def test_reject_incomplete_duplicate_or_ambiguous_pairs(self):
        rows = grid("CEF", (0, 0.7))
        bad = [
            [],
            grid("AE"),
            grid("CF"),
            rows[:-1],
            rows[:-3],
            [*rows, dict(rows[0], seed=777)],
            [dict(r, prompt_id="one_id") for r in rows],
        ]
        for i, data in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                report.make_report(self.write(data))

    def test_reject_invalid_measurements(self):
        for field, value in [
            ("seed", 42),
            ("prompt_id", "different"),
            ("window", "different"),
            ("arm", "G"),
            ("split", "valid"),
            ("index", False),
            ("temp", -1),
            ("gen_ids", []),
            ("gen_ids", [True]),
            ("gen_ids", [1] * 129),
            ("correct", 1),
            ("time", 0),
            ("network_s", -1),
            ("compute_s", float("nan")),
            ("estimate_s", 9),
            ("time", float("inf")),
            ("wan_bytes", 1.5),
            ("rounds", 0),
            ("rounds", 9),
        ]:
            rows = grid()
            rows[-1][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                report.make_report(self.write(rows))
