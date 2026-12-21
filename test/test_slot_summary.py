"""Synthetic panels only; no replay data or external dependencies."""
import random
import unittest

from tools.slot_summary import summarize


def panel():
    rows = []
    for arm, rates in [('new', [2, 8, 5, 20, 10]), ('ref', [4, 1, 5, 10, 20])]:
        for seed, rate in zip([3, 7, 19, 50, 81], rates):
            rows.append(dict(case='mix', arm=arm, seed=seed, tps=rate, extra=seed / 2,
                             ttft=rate if arm == 'new' else 12,
                             p95=24 if arm == 'new' else 16,
                             end_ms=4 if arm == 'new' else 8))
    return rows


class SlotSummaryTest(unittest.TestCase):
    def test_all_means_and_ratio_of_means(self):
        means, (change,) = summarize(panel(), [('new', 'ref')])
        self.assertEqual(means, [
            dict(case='mix', arm='new', tps=9, ttft=9, p95=24, end_ms=4, extra=16),
            dict(case='mix', arm='ref', tps=8, ttft=12, p95=16, end_ms=8, extra=16),
        ])
        self.assertEqual(set(change), {'case', 'arm', 'base', 'wins', 'tps', 'lo', 'hi',
                                       'ttft', 'p95', 'end_ms'})
        self.assertEqual((change['case'], change['arm'], change['base']), ('mix', 'new', 'ref'))
        self.assertEqual(change['wins'], 2)  # The tie at seed 19 is not a win.
        self.assertEqual(change['tps'], 12.5)
        self.assertEqual(change['ttft'], -25)
        self.assertEqual(change['p95'], 50)
        self.assertEqual(change['end_ms'], -50)

    def test_paired_nearest_ranks(self):
        # For 20 draws ranks are 1 and 19; for 21 draws they are 2 and 20.
        for draws, seed, low, high in [(20, 9341, 18 / 36, 52 / 29), (21, 12, 32 / 54, 58 / 26)]:
            with self.subTest(draws=draws):
                _, (change,) = summarize(panel(), [('new', 'ref')], draws=draws, seed=seed)
                self.assertAlmostEqual(change['lo'], 100 * (low - 1))
                self.assertAlmostEqual(change['hi'], 100 * (high - 1))

    def test_common_draws_and_order_independence(self):
        rows = panel()
        rows += [dict(r, arm='copy') for r in rows if r['arm'] == 'new']
        rows += [dict(r, case='still', tps=r['tps'] * 2) for r in rows]
        pairs = [('new', 'ref'), ('copy', 'ref')]
        means, changes = summarize(rows, pairs, draws=41)
        self.assertEqual((len(means), len(changes)), (6, 4))
        self.assertEqual(len({(r['lo'], r['hi']) for r in changes}), 1)
        random.Random(57).shuffle(rows)
        self.assertEqual(summarize(rows, pairs[::-1], draws=41), (means, changes))

    def test_incomplete_or_duplicate_panel(self):
        rows = panel()
        for bad in [[], rows[:-1], rows + [rows[0]],
                    rows + [dict(r, case='other') for r in rows if r['arm'] == 'ref'],
                    rows + [dict(r, case='other', seed=r['seed'] + 1) for r in rows]]:
            with self.assertRaises(ValueError):
                summarize(bad, [('new', 'ref')])
        with self.assertRaises(ValueError):
            summarize(rows, [('unknown', 'ref')])

    def test_invalid_fields(self):
        for key in ('seed', 'ttft', 'extra'):
            rows = panel()
            del rows[0][key]
            with self.assertRaises(ValueError):
                summarize(rows, [('new', 'ref')])
        for key, value in [('tps', float('nan')), ('p95', float('inf')),
                           ('extra', -float('inf')), ('extra', '1')]:
            rows = panel()
            rows[-1][key] = value
            with self.assertRaises(ValueError):
                summarize(rows, [('new', 'ref')])


if __name__ == '__main__':
    unittest.main()
