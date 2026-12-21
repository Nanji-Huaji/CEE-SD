"""Seed means and paired bootstrap comparisons for slot experiments."""
from math import ceil, fsum, isfinite
import random
from statistics import fmean


_KEYS = {'case', 'seed', 'arm'}
_METRICS = {'tps', 'ttft', 'p95', 'end_ms'}


def _panel(rows):
    if not rows or not (_KEYS | _METRICS).issubset(rows[0]):
        raise ValueError('Missing rows or required fields')
    fields = rows[0].keys()
    metrics = sorted(fields - _KEYS)
    groups = {}
    seeds = set()
    for row in rows:
        if row.keys() != fields:
            raise ValueError('Inconsistent fields')
        case, arm, seed = row['case'], row['arm'], row['seed']
        if not isinstance(case, str) or not isinstance(arm, str) or type(seed) is not int:
            raise ValueError('Invalid case, arm or seed')
        group = groups.setdefault((case, arm), {})
        if seed in group:
            raise ValueError(f'Duplicate row: {(case, arm, seed)}')
        for key in metrics:
            value = row[key]
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f'Invalid {key} for {(case, arm, seed)}')
        group[seed] = row
        seeds.add(seed)
    cases = sorted({case for case, arm in groups})
    arms = sorted({arm for case, arm in groups})
    for case in cases:
        for arm in arms:
            if groups.get((case, arm), {}).keys() != seeds:
                raise ValueError(f'Missing seeds for {(case, arm)}')
    return groups, cases, arms, sorted(seeds), metrics


def _change(value, base):
    if base == 0:
        raise ValueError('Undefined percentage change from zero')
    return 100 * (value / base - 1)


def summarize(rows, pairs, *, draws=4000, seed=9341):
    """Return per-arm means and relative changes with nearest-rank TPS P5/P95."""
    if type(draws) is not int or draws < 1:
        raise ValueError('draws must be a positive integer')
    groups, cases, arms, seeds, metrics = _panel(rows)
    pairs = sorted(pairs)
    for arm, base in pairs:
        if arm not in arms or base not in arms:
            raise ValueError(f'Unknown arm in pair {(arm, base)}')

    # One bootstrap plan for every case and pair, aligned by sorted seed ID.
    rng = random.Random(seed)
    n = len(seeds)
    samples = [rng.choices(range(n), k=n) for _ in range(draws)]
    means, comparisons = [], []
    for case in cases:
        avg, tps = {}, {}
        for arm in arms:
            group = [groups[case, arm][s] for s in seeds]
            avg[arm] = {k: fmean(row[k] for row in group) for k in metrics}
            tps[arm] = [row['tps'] for row in group]
            means.append(dict(case=case, arm=arm, **avg[arm]))
        for arm, base in pairs:
            x, y = tps[arm], tps[base]
            # Each paired draw has equal sample sizes, so sums give the ratio of means.
            boot = sorted(_change(fsum(x[i] for i in ids), fsum(y[i] for i in ids))
                          for ids in samples)
            pct = {k: _change(avg[arm][k], avg[base][k]) for k in _METRICS}
            comparisons.append(dict(case=case, arm=arm, base=base,
                                    wins=sum(a > b for a, b in zip(x, y)), tps=pct['tps'],
                                    lo=boot[ceil(0.05 * draws) - 1], hi=boot[ceil(0.95 * draws) - 1],
                                    ttft=pct['ttft'], p95=pct['p95'], end_ms=pct['end_ms']))
    return means, comparisons
