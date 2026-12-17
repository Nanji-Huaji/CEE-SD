"""CPU-only tests. Private historical traces are needed only for the rebuild test."""

import gzip
import json
import unittest
from collections import Counter
from unittest.mock import patch

if __package__:
    from . import workloads as w
else:
    import workloads as w


class ShapeTests(unittest.TestCase):
    def test_rollback_and_logical_not_padded_advance(self):
        valid = [(768, 0, 20, 20), (768, 17, 3, 4), (768, 20, 2, 4)]
        w.check_request(valid)
        for bad in (
            valid[:1],
            valid[1:],
            valid[:2] + [(768, 21, 2, 4)],
            valid + [(768, 0, 8, 8)],
            valid + [(0, 21, 1, 1)],
            [(0, 0, 20, 20), (0, 20, 3, 4)],
            [(768, 0, 22, 24), (768, 17, 3, 4)],
            [(768, 0, 767, 767), (768, 766, 2, 4)],
            [(0, 0, 20, 20), (0, 18, True, 1)],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                w.check_request(bad)

    def test_preserve_observed_bucket_reject_unknown_or_fallback(self):
        event = dict(
            op="decode",
            cache_capacity=768,
            kv_before=314,
            kv_after=317,
            input_width=3,
            physical_width=4,
            graph_bucket=4,
            mode="graph_verify",
        )
        self.assertEqual(w.observed_shape(event, [4, 8]), (768, 314, 3, 4))
        for bad in (
            dict(mode="eager_fallback"),
            dict(mode="unknown"),
            dict(kv_after=318),
            dict(graph_bucket=8),
            dict(cache_capacity=None),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                w.observed_shape({**event, **bad}, [4, 8])
        with self.assertRaises(ValueError):
            w.observed_shape(event, [8])

    def test_all_requests_counted_but_only_three_kept(self):
        traces = [[(0, 0, n, n), (0, 5, 1, 1)] for n in (11, 6, 9, 8, 14)]
        g = w.group("llama", "test", traces)
        self.assertEqual([r[0][2] for r in g["requests"]], [6, 9, 14])
        self.assertIn([0, 5, 1, 1, 5], g["counts"])
        self.assertEqual(sum(r[-1] for r in g["counts"]), 10)
        with self.assertRaisesRegex(ValueError, "dependent"):
            w.group("llama", "test", traces[:4], turns=2)
        # A malformed request must not escape checking just because it isn't picked.
        traces[0][-1] = (0, 12, 1, 1)
        with self.assertRaises(ValueError):
            w.group("llama", "test", traces)

    def test_specedge_decoder_not_draft_and_incomplete_rounds(self):
        meta, rows = [], []
        for i in range(80):
            meta.append(
                dict(request=i, ordinal=i, turn=1, prompt_len=314, gen_len=3, rounds=2)
            )
            rows.extend(
                [
                    dict(
                        request=i,
                        round=1,
                        base=314,
                        proposed=3,
                        cap=768,
                        tkv=0,
                        first_q=314,
                        first_K=314,
                        target_q=317,
                        confirmed=1,
                    ),
                    dict(
                        request=i,
                        round=2,
                        base=315,
                        proposed=1,
                        cap=768,
                        tkv=314,
                        first_q=1,
                        first_K=1,
                        target_q=2,
                        confirmed=2,
                    ),
                ]
            )
        self.assertEqual(
            w.spec_requests(rows, meta, 1)[0], [(0, 0, 317, 317), (0, 314, 2, 2)]
        )
        for bad in (
            rows[:-1],
            rows[1:],
            [dict(rows[0], target_q=314)] + rows[1:],
            rows[:-1] + [dict(rows[-1], tkv=315)],
        ):
            with self.assertRaises(ValueError):
                w.spec_requests(bad, meta, 1)

    @unittest.skipUnless(w.ARCHIVE.is_file(), "no SpecEdge source bundle")
    def test_wrong_archive_sha_rejected(self):
        with (
            patch.object(w, "ARCHIVE_SHA", "0" * 64),
            self.assertRaisesRegex(ValueError, "SHA256"),
        ):
            list(w.spec_groups())


class PublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = w.OUTPUT.read_bytes()
        cls.raw = gzip.decompress(cls.blob)
        cls.data = json.loads(cls.raw)

    def test_gzip_header_no_filename_or_timestamp_and_golden_payload(self):
        self.assertEqual(self.blob[:8], b"\x1f\x8b\x08\x00\x00\x00\x00\x00")
        self.assertEqual(
            w.sha(self.raw),
            "0ebc2f56b16234d36ed1a400b65fa8c6d12feea24835d466394240ae93160174",
        )
        self.assertEqual(w.encode(self.data), self.blob)

    def test_schema_coverage_and_frequencies(self):
        self.assertEqual(set(self.data), {"groups"})
        names = {f"specedge-{a}-{t}" for a in "LM" for t in ("gsm8k", "he", "mt")}
        names.update(f"{m}-gsm8k" for m in ("cee", "static", "dsd", "tk-slt", "cuhlm"))
        groups = self.data["groups"]
        self.assertEqual(len(groups), 33)
        totals, prefill, held = Counter(), Counter(), Counter()
        for family in ("llama", "qwen15", "qwen3"):
            self.assertEqual(
                {g["name"] for g in groups if g["family"] == family}, names
            )
        for g in groups:
            self.assertEqual(set(g), {"family", "name", "counts", "requests"})
            static = g["name"] in ("cee-gsm8k", "static-gsm8k")
            counts = Counter()
            for cap, kv, q, k, n in g["counts"]:
                self.assertTrue(all(type(x) is int for x in (cap, kv, q, k, n)))
                self.assertEqual(cap, 768 if static else 0)
                self.assertTrue(0 < q <= k and kv >= 0 and n > 0)
                if static and kv:
                    self.assertIn(k, (4, 8, 16, 24, 32, 40))
                    self.assertLessEqual(kv + k, cap)
                else:
                    self.assertEqual(q, k)
                self.assertNotIn((cap, kv, q, k), counts)
                counts[cap, kv, q, k] = n
                totals[g["name"].split("-")[0]] += n
                if kv == 0:
                    prefill[g["family"]] += n
            self.assertEqual(len(g["requests"]), 3)
            widths = [seq[0][2] for seq in g["requests"]]
            self.assertEqual(widths, sorted(set(widths)))
            sample = Counter()
            for seq in g["requests"]:
                w.check_request(seq)
                sample.update(map(tuple, seq))
                held[seq[0][0]] += len(seq)
            self.assertLessEqual(sample, counts)
        self.assertEqual(
            totals,
            dict(specedge=85912, cee=6302, static=5222, dsd=1119, tk=803, cuhlm=2131),
        )
        self.assertEqual(prefill, dict(llama=824, qwen15=824, qwen3=824))
        self.assertEqual(held, {0: 3871, 768: 447})

    @unittest.skipUnless(
        w.ARCHIVE.is_file() and w.trace_path("llama", "cee").is_file(),
        "source traces not present in this checkout",
    )
    def test_rebuild_all_sources(self):
        self.assertEqual(w.build(), self.data)


if __name__ == "__main__":
    unittest.main()
