"""CPU-only regression cases, independent of any measured panel."""

import json
import unittest

if __package__:
    from .pricing import PriceBook, evaluate
else:
    from pricing import PriceBook, evaluate


def point(kv, q, wall, *, cap=0, K=None, family="A"):
    return dict(
        family=family,
        cap=cap,
        kv=kv,
        q=q,
        K=q if K is None else K,
        wall_ms=wall,
        stream_ms=wall / 2,
    )


def trial(kv, q, wall, *, request=0, repeat=0, step=0, name="test", **kw):
    row = point(kv, q, wall, **kw)
    return dict(row, name=name, request=request, repeat=repeat, step=step, stream_ms=1)


def calibration():
    return [
        point(0, 16, 16),
        point(0, 8, 8),
        point(16, 2, 6),
        point(8, 2, 2),
        point(0, 8, 50, cap=64),
        point(8, 2, 20, cap=64, K=4),
        point(16, 2, 40, cap=64, K=4),
        point(8, 2, 80, cap=64, K=8),
        point(16, 2, 88, cap=64, K=8),
    ]


class PriceTests(unittest.TestCase):
    def setUp(self):
        self.book = PriceBook(calibration())

    def test_exact_prefill_and_separate_decode_curves(self):
        b = self.book
        self.assertTrue(b.exact("A", 0, 0, 8, 8))
        self.assertEqual(b.price("A", 0, 0, 8, 8), 8.0)
        self.assertFalse(b.exact("A", 0, 0, 11, 11))
        self.assertEqual(b.price("A", 0, 0, 11, 11, "stream_ms"), 5.5)
        self.assertEqual(b.price("A", 64, 0, 8, 8), 50.0)
        self.assertTrue(b.exact("A", 64, 8, 2, 4))
        self.assertFalse(b.exact("A", 64, 12, 2, 4))
        self.assertEqual(b.price("A", 64, 12, 2, 4), 30.0)
        self.assertEqual(b.price("A", 64, 12, 2, 8), 84.0)
        self.assertEqual(b.price("A", 0, 12, 2, 2), 4.0)

    def test_no_nearest_neighbour_extrapolation_or_mixing(self):
        for shape in (
            ("B", 0, 8, 2, 2),
            ("A", 32, 8, 2, 4),
            ("A", 64, 8, 1, 4),
            ("A", 64, 8, 2, 5),
            ("A", 64, 8, 2, 2),
            ("A", 64, 0, 12, 12),
            ("A", 0, 0, 7, 7),
            ("A", 0, 0, 17, 17),
            ("A", 0, 7, 2, 2),
            ("A", 0, 17, 2, 2),
        ):
            with self.subTest(shape=shape):
                self.assertFalse(self.book.exact(*shape))
                with self.assertRaises(ValueError):
                    self.book.price(*shape)
        with self.assertRaises(ValueError):
            self.book.price("A", 0, 8, 2, 2, "unknown")

    def test_bad_rows_and_invalid_geometry(self):
        base = point(8, 2, 2)
        for rows in ([], [base, base], [{}], [trial(8, 2, 2)]):
            with self.assertRaises(ValueError):
                PriceBook(rows)
        for patch in (
            {"family": " "},
            {"cap": -1},
            {"kv": -1},
            {"kv": True},
            {"q": 2.0},
            {"q": 0},
            {"K": 1},
            {"K": 4},
            {"kv": 0, "cap": 64, "K": 4},
            {"cap": 11, "K": 4},
            {"wall_ms": False},
            {"wall_ms": float("inf")},
            {"stream_ms": float("nan")},
            {"wall_ms": -1},
            {"stream_ms": 0},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                PriceBook([dict(base, **patch)])

    def test_whole_request_means_coverage_and_holdout_isolation(self):
        rows = []
        for repeat in range(2):
            rows.extend(
                [
                    trial(0, 8, 6 + 2 * repeat, repeat=repeat),
                    trial(8, 2, 2, repeat=repeat, step=1),
                    trial(10, 2, 3, repeat=repeat, step=2),
                    trial(0, 12, 13, repeat=repeat, request=1),
                    trial(12, 2, 4, repeat=repeat, request=1, step=1),
                ]
            )
        (report,) = evaluate(self.book, rows[::-1])
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["trials"], 10)
        self.assertEqual(report["steps"], 5)
        self.assertEqual(report["exact_fraction"], 2 / 5)
        self.assertEqual(report["interpolated_fraction"], 3 / 5)
        a, b = report["per_request"]
        self.assertEqual(a["wall_ms"]["observed_ms"], 12)
        self.assertEqual(a["wall_ms"]["predicted_ms"], 13)
        self.assertAlmostEqual(a["wall_ms"]["rel_error"], 1 / 12)
        self.assertAlmostEqual(b["wall_ms"]["rel_error"], 1 / 17)
        # Opposing request errors cancel only in the aggregate, not per request.
        self.assertEqual(report["wall_ms"]["observed_ms"], 29)
        self.assertEqual(report["wall_ms"]["abs_error_ms"], 0)
        self.assertAlmostEqual(report["stream_ms"]["rel_error"], 1.9)
        self.assertIs(report["passed"], True)
        self.assertEqual(self.book.price("A", 0, 0, 8, 8), 8)
        self.assertFalse(self.book.exact("A", 0, 10, 2, 2))

    def test_wall_gate_is_inclusive_and_group_specific(self):
        book = PriceBook([point(0, 8, 105), point(0, 8, 94.99, family="B")])
        reports = evaluate(
            book,
            [
                trial(0, 8, 100, name="a", family="B"),
                trial(0, 8, 100, name="a"),
                trial(0, 8, 99, name="b"),
            ],
        )
        self.assertEqual(
            [(r["family"], r["name"], r["passed"]) for r in reports],
            [("A", "a", True), ("A", "b", False), ("B", "a", False)],
        )

    def test_missing_duplicate_and_nonmatching_traces(self):
        a = trial(0, 8, 8)
        b = trial(8, 2, 2, step=1)
        c = dict(a, repeat=1)
        for rows in (
            [],
            [{}],
            [a, a],
            [dict(a, request=1)],
            [c],
            [a, dict(b, step=2)],
            [a, dict(c, repeat=2)],
            [a, b, c],
            [a, c, dict(a, request=1)],
            [a, c, dict(b, repeat=1)],
            [a, dict(c, q=16, K=16)],
            [dict(a, step=True)],
            [dict(a, request=-1)],
            [dict(a, repeat="0")],
            [dict(a, name="")],
            [dict(a, stream_ms=float("nan"))],
            [dict(a, wall_ms=-1)],
            [dict(b, step=0)],
            [a, dict(a, step=1)],
            [a, dict(b, cap=64, K=4)],
            [a, dict(b, kv=9)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(self.book, rows)

    def test_rollback_advances_logical_not_padded_width(self):
        rows = [trial(0, 8, 50, cap=64), trial(8, 2, 20, cap=64, K=4, step=1)]
        last = trial(9, 2, 22.5, cap=64, K=4, step=2)
        self.assertTrue(evaluate(self.book, [*rows, last])[0]["passed"])
        with self.assertRaises(ValueError):
            evaluate(self.book, [*rows, dict(last, kv=11)])  # 11 > 8 + q=2


if __name__ == "__main__":
    unittest.main()
