"""Real archive tests. All temporary files are below this handoff directory."""

import copy, csv, hashlib, io, json, os, shutil, subprocess, sys, tempfile, unittest, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__:
    from . import build as b, verify as v
else:
    sys.path.insert(0, str(HERE))
    import build as b
    import verify as v


requires_sources = unittest.skipUnless(b.LIVE.is_dir(), "private endpoint sources not installed")


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=HERE, prefix=".tests-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.zip = HERE / "endpoint-evidence.zip"
        cls.h = v.sha(cls.zip.read_bytes())
        with zipfile.ZipFile(cls.zip) as archive:
            cls.entries = {name: archive.read(name) for name in archive.namelist()}

    def reject(self, entries):
        data = v.canonical_zip(entries)
        p = self.root / "forged.zip"
        p.write_bytes(data)
        with self.assertRaises(ValueError):
            v.verify(p, v.sha(data))

    @requires_sources
    def test_all_258_against_actual_source_lines(self):
        # Independent reconciliation, including every measured byte-line identity,
        # every CSV field, true execution counts, timing pair and warmup exclusion.
        table = list(csv.DictReader(io.StringIO(self.entries[v.ME].decode())))
        self.assertEqual(len(table), 258)
        self.assertEqual(v.sha(self.entries[v.ME]), v.CSV_SHA)
        for mode in ("graph", "eager"):
            source = (
                b.LIVE / "orin_qwen3_repair_1856/collected/v2" / mode / "result.jsonl"
            ).read_bytes()
            self.assertEqual(v.sha(source), v.RAW_SHA[mode])
            original = source.splitlines(keepends=True)
            actual = {
                i: e
                for i, line in enumerate(original, 1)
                if (e := json.loads(line)).get("event") == "rep"
                and e["warmup"] is False
            }
            self.assertEqual(len(actual), 129)
            projected = list(map(v.parse, self.entries[v.OR[mode]].splitlines()))
            selected = [r for r in table if r["mode"] == mode]
            self.assertEqual(set(actual), {x["jsonl_line_1based"] for x in projected})
            self.assertEqual(len(selected), 129)
            for res, row in zip(projected, selected, strict=True):
                i = int(row["jsonl_line_1based"])
                r = actual[i]
                op = r["operands"][0]
                desired = {
                    "mode": mode,
                    "request_id": r["request_id"],
                    "op_id": r["op_id"],
                    "kind": r["kind"],
                    "rep": r["index"],
                    "kv_before": r["kv_before"],
                    "kv_after": r["kv_after"],
                    "first_q": op["q"],
                    "first_effective_K": op["K"],
                    "first_source_K": op["source_K"],
                    "proposal_tokens": (
                        r["stage"]["actual_gamma"]
                        if r["kind"] == "draft_block"
                        else None
                    ),
                    "graph_handle_replays": len(r["graph_replays"]),
                    "eager_forwards": r["eager_calls"],
                    "wall_us": r["wall_us"],
                    "cuda_stream_us": r["stream_us"],
                    "jsonl_line_1based": i,
                    "source_sha256": v.sha(source),
                }
                self.assertEqual(
                    res,
                    {
                        **desired,
                        "source_line_sha256": v.sha(original[i - 1]),
                        "event": "rep",
                        "warmup": False,
                    },
                )
                self.assertEqual(
                    row, {k: "" if x is None else str(x) for k, x in desired.items()}
                )

    @requires_sources
    def test_all_120_card_observations_and_58_status_source_lines(self):
        live = b.LIVE
        catalog = {
            "source_catalog": b.C / "edge_evidence.py",
            "admission_log": live / "water4090_round3_dispatch/admission.jsonl",
            "follower_log": live / "water4090_round3_dispatch/segment_follow.jsonl",
            "dispatch_protocol": live / "water4090_round3_dispatch/README.zh.md",
            "verified_outcome": live / "laptop4060_shared_2224/verified-outcome.json",
            "health_receipt": live
            / "laptop4060_shared_2224/win-paths-health-receipt.json",
            "outcome_report": live / "laptop4060_shared_2224/REPORT.md",
            "preflight_protocol": live / "laptop4060_shared_preflight/README.zh.md",
        }
        desktop = v.parse(self.entries[v.DE])
        mobile = v.parse(self.entries[v.MO])
        sources = {k: p.read_bytes() for k, p in catalog.items()}
        pins = {**desktop["raw_sha256"], **mobile["raw_sha256"]}
        self.assertEqual(pins, {k: v.sha(raw) for k, raw in sources.items()})
        allrows = desktop["historical_admission_snapshots"] + [
            desktop["historical_result"],
            desktop["historical_follower"],
            desktop["future_prerequisites_not_authorization"],
            mobile["historical_check"],
            mobile["future_prerequisites_not_authorization"],
        ]
        refs = [ref for row in allrows for ref in row["source_lines"]]
        self.assertEqual((len(allrows), len(refs)), (35, 58))
        for ref in refs:
            self.assertEqual(
                ref["source_line_sha256"],
                v.sha(sources[ref["role"]].splitlines()[ref["line_1based"] - 1]),
            )
        cards = 0
        for orig, row in zip(
            sources["admission_log"].splitlines()[1:-1],
            desktop["historical_admission_snapshots"],
            strict=True,
        ):
            obs = v.parse(orig)
            for c in row["values"]["cards"]:
                self.assertEqual(
                    [c["used_mib"], c["utilization_pct"], c["compute_process_count"]],
                    obs["cards"][str(c["card_index"])],
                )
                cards += 1
        self.assertEqual(cards, 120)

    @requires_sources
    def test_original_edge_evidence_reconciles(self):
        # The original Orin checker would only create a report IF absent. Verify
        # all required reports exist, as here, before calling the read-only branch.
        self.assertTrue(
            all(
                (
                    b.LIVE / "orin_qwen3_repair_1856/collected/v2" / m / "verified.json"
                ).is_file()
                for m in v.OR
            )
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(b.C / "edge_evidence.py")],
            check=True,
            capture_output=True,
        )
        self.assertEqual(proc.stdout, (b.C / b.EFILE).read_bytes())
        snapshot = v.parse(proc.stdout)
        self.assertEqual(v.sha(proc.stdout), b.E_SHA)
        self.assertEqual(snapshot["rtx_4090"]["occupied_card_observations"], 120)
        self.assertEqual(
            snapshot["laptop_4060"]["confirmed_long_prefix_measurements"], 0
        )
        self.assertEqual(
            snapshot["orin"]["modes"]["eager"]["measured_repetitions"], 129
        )
        self.assertFalse(snapshot["linux_cpu"]["included_in_hardware_timing"])

    @requires_sources
    def test_identical_rebuild_and_output_exclusivity(self):
        out = self.root / "rebuild.zip"
        h, n = b.build(out)
        self.assertEqual(h, self.h)
        self.assertEqual(n, self.zip.stat().st_size)
        self.assertEqual(out.read_bytes(), self.zip.read_bytes())
        self.assertEqual(set(self.entries), v.FILES)
        with self.assertRaises(ValueError):
            b.build(out)

    def test_verifier_runs_outside_checkout(self):
        only = self.root / "standalone"
        only.mkdir()
        shutil.copyfile(HERE / "verify.py", only / "checker.py")
        shutil.copyfile(self.zip, only / "download.zip")
        p = subprocess.run(
            [sys.executable, "-I", "-B", "checker.py", "download.zip", self.h],
            cwd=only,
            capture_output=True,
            check=True,
        )
        j = v.parse(p.stdout)
        self.assertEqual(j["orin"]["count"], 258)
        self.assertEqual(j["current_device_status"], "not_checked")
        self.assertFalse(j["grants_launch_permission"])
        self.assertEqual(len(list(only.iterdir())), 2)

    def test_wrong_external_pin(self):
        with self.assertRaisesRegex(ValueError, "external ZIP hash"):
            v.verify(self.zip, "1" * 64)

    def test_source_clock_and_warmup_perturbations(self):
        for var in (
            "remove",
            "repeat",
            "wrong-partner",
            "warmup",
            "clock",
            "tokens",
            "identifier",
            "source",
            "line",
        ):
            with self.subTest(variant=var):
                z = dict(self.entries)
                m = v.OR["graph"]
                rows = [v.parse(l) for l in z[m].splitlines()]
                i = 4
                if var == "remove":
                    rows.pop(i)
                elif var == "repeat":
                    rows[i] = rows[i - 1]
                elif var == "wrong-partner":
                    rows.reverse()
                elif var == "warmup":
                    rows[i]["warmup"] = True
                elif var == "clock":
                    rows[i]["cuda_stream_us"] += 1
                elif var == "tokens":
                    rows[i]["proposal_tokens"] = [1, 2]
                elif var == "identifier":
                    rows[i]["extra_path"] = "synthetic-text"
                elif var == "source":
                    rows[i]["source_sha256"] = "0" * 64
                elif var == "line":
                    rows[i]["source_line_sha256"] = "0" * 64
                z[m] = b"".join((json.dumps(x) + "\n").encode() for x in rows)
                self.reject(z)

    def test_status_cannot_be_promoted(self):
        for n in (v.MO, v.DE, "COVERAGE.json"):
            z = dict(self.entries)
            s = v.parse(z[n])
            s["current_launch_authorized"] = True
            s["measured_rows"] = 120
            z[n] = json.dumps(s).encode()
            self.reject(z)

    def test_member_whitelist_and_privacy_fail_closed(self):
        z = dict(self.entries)
        z["collector.py"] = b"not executable"
        self.reject(z)
        z = dict(self.entries)
        del z[v.DE]
        self.reject(z)
        z = dict(self.entries)
        z["GUIDE.zh.txt"] += b"\nexample@synthetic.invalid"
        self.assertRaises(ValueError, b.safe_scan, z)
        self.reject(z)

    def test_noncanonical_zip_metadata_rejected(self):
        raw = self.zip.read_bytes() + b"hidden-extra"
        q = self.root / "tail.zip"
        q.write_bytes(raw)
        with self.assertRaises(ValueError):
            v.verify(q, v.sha(raw))


if __name__ == "__main__":
    unittest.main(verbosity=2)
