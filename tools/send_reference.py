"""Freeze a cap-matched fixed tail on validation, then replay three held-out arms."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from simulator.protocol import Forward
from simulator.window_rl import Policy, rollout
from simulator.windows import LIMIT, Rule, load_paths, replay
from tools.ce_arch_cost import COST
from tools.window_headroom import BASE, CELLS, inputs
from tools.window_sweep import (DEFAULT_LUT, OVERHEAD, TEST_SEEDS, VALID_SEEDS,
                                Prices, digest, init, measure, to_csv, worker)

RL = Path('experiments/exp/rl_headroom_20261217')
ARMS = ('locked', 'rl_send', 'fixed')


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sources():
    # inputs verifies the proposal paths and the measured GPU cost table.
    rules = inputs(BASE)
    prior = read_json(RL/'policies.json')
    hashes = {str(p): digest(p) for p in (BASE/'validation/frozen.json', RL/'policies.json',
                                         DEFAULT_LUT, COST)}
    meta = prior['meta']
    if (meta['base'] != hashes[str(BASE/'validation/frozen.json')]
            or meta['lut'] != hashes[str(DEFAULT_LUT)] or meta['overhead'] != OVERHEAD
            or hashes[str(RL/'policies.json')] != read_json(RL/'audit.json')['frozen']):
        raise ValueError('Frozen RL inputs changed')

    def by_cell(records):
        result = {(r['net'], r['users']): r for r in records}
        if len(result) != len(records) or set(result) != set(CELLS):
            raise ValueError('Missing or duplicate frozen settings')
        return result

    send = by_cell([r for r in rules if r['policy'] == 'send'])
    fixed = by_cell([r for r in rules if r['policy'] == 'fixed'])
    models = by_cell([r for r in prior['policies'] if r['arm'] == 'rl_send'])
    settings = []
    for cell in CELLS:
        anchor = Rule(**send[cell]['rule'])
        baseline = Rule(**fixed[cell]['rule'])
        best = models[cell]['best']
        policy = Policy(**best['policy'])
        if (anchor.policy != 'send' or baseline.policy != 'fixed'
                or policy.dynamic_end or policy.little != anchor.little):
            raise ValueError(f'Expected a send-only policy at {cell}')
        settings.append(dict(net=cell[0], users=cell[1], cap=anchor.little, rl_send=best,
                             fixed=fixed[cell]['rule'], fixed_valid_tps=fixed[cell]['valid_score']))
    return dict(inputs_sha256=hashes, valid_seeds=VALID_SEEDS, test_seeds=TEST_SEEDS,
                edge_fee_ms=OVERHEAD, fixed_fee_ms=0., settings=settings)


def freeze(jobs):
    config = sources()
    settings = config['settings']
    # Re-run all ten free fixed windows, not the confidence-rule grid. Reuse
    # the original validation worker (24 paths, 96 warmup, 144 measured).
    trials = [(Rule(s['cap'], d), [(s['net'], s['users'])], VALID_SEEDS, 0., True)
              for s in settings for d in range(10)]
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(BASE, 'valid', DEFAULT_LUT)) as pool:
        grid = {(r['net'], r['users'], r['little'], r['tail'], r['seed']): r['system_tps']
                for block in pool.map(worker, trials) for r in block}
    for s in settings:
        scores = [[grid[s['net'], s['users'], s['cap'], d, seed] for seed in VALID_SEEDS]
                  for d in range(10)]
        d = max(range(10), key=lambda i: fmean(scores[i]))  # shorter tail wins ties
        best = fmean(scores[d])
        fixed = Rule(**s['fixed'])
        if best > s['fixed_valid_tps'] or (fixed.little == s['cap'] and
                (d != fixed.tail or best != s['fixed_valid_tps'])):
            raise ValueError('Validation disagrees with original fixed-window optimum')
        s.update(valid_tps_by_tail=scores, locked_tail=d, locked_valid_tps=best)
    return config


def actions(paths, cap):
    """Read actual operations once per unique plan, before the queue repeats it."""
    hist = Counter()
    clipped = 0
    for r in paths:
        remaining = LIMIT
        little = tail = rounds = 0
        for op in r.plan.steps:
            if isinstance(op, Forward):
                little += op.device == 'end'
                tail += op.device == 'edge' and op.kind == 'decode'
            elif op.deliver:
                # Each LAN reply ends a round. Use the 128-token budget, not
                # the eventual EOS position (unknown at decision time).
                if little != min(cap, max(1, remaining-2)) or not 0 <= tail <= 9:
                    raise ValueError('Unexplained Little clipping or invalid Draft tail')
                clipped += little < cap
                hist[tail] += 1
                rounds += 1
                remaining -= op.deliver
                little = tail = 0
        if rounds != r.rounds or LIMIT - remaining != r.plan.tokens:
            raise ValueError('Incomplete action trace')
    if (sum(d*n for d, n in hist.items()) != sum(r.tail for r in paths)
            or hist[0] != sum(r.immediate for r in paths)):
        raise ValueError('Action histogram disagrees with rollout')
    return dict(cap=cap, rounds=sum(hist.values()), **{f'd{d}': hist[d] for d in range(10)}), clipped


def init_test():
    global DATA, PRICES
    DATA = load_paths(BASE, 'test')
    if len(DATA) != 96 or len({(p.index, p.temp) for p in DATA}) != 96:
        raise ValueError('Expected 96 distinct test trajectories')
    PRICES = Prices(DEFAULT_LUT)


def evaluate(job):
    s, arm = job
    net, users = s['net'], s['users']
    counts = None
    if arm == 'rl_send':
        policy = Policy(**s['rl_send']['policy'])
        paths = [rollout(p, policy) for p in DATA]
        hist, clipped = actions(paths, s['cap'])
        counts = (dict(net=net, users=users, **hist), clipped)
        # The marker enables the original per-edge-forward fee, not a new
        # confidence threshold. All decisions above come from Policy.act.
        rule, fee = Rule(s['cap'], 9, 0., 1.), OVERHEAD
    else:
        rule = Rule(s['cap'], s['locked_tail']) if arm == 'locked' else Rule(**s['fixed'])
        paths = [replay(p, rule) for p in DATA]
        fee = 0.
    PRICES.configure(rule, fee)
    rows = []
    for seed in TEST_SEEDS:
        metrics = measure(paths, PRICES, net, users, seed, False)
        rows.append(dict(net=net, users=users, seed=seed, strategy=arm,
                         cap=rule.little, tail=rule.tail, fee=fee) | metrics)
    return rows, counts


def verify(rows):
    files = (BASE/'test/throughput.csv', RL/'rl.csv')
    if digest(files[1]) != read_json(RL/'audit.json')['csv']:
        raise ValueError('Original RL measurements changed')
    keys = ('net', 'users', 'seed', 'strategy', 'cap', 'tail', 'fee')
    metrics = [k for k in rows[0] if k not in keys]
    expected = {}
    for arm, path in zip(('fixed', 'rl_send'), files, strict=True):
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                if row.get('policy', row.get('strategy')) != arm or float(row.get('fee', 0)) > OVERHEAD:
                    continue
                key = row['net'], int(row['users']), int(row['seed']), arm
                if key in expected or (arm == 'rl_send' and float(row['fee']) != OVERHEAD):
                    raise ValueError(f'Invalid old result: {key}')
                expected[key] = row
    matched = Counter()
    for row in rows:
        if row['strategy'] == 'locked':
            continue
        key = tuple(row[k] for k in keys[:4])
        old = expected.pop(key)
        if row['strategy'] == 'fixed' and (int(old['little']), int(old['tail'])) != (row['cap'], row['tail']):
            raise ValueError(f'Fixed window changed: {key}')
        for k in metrics:
            if old[k] != ('' if row[k] is None else str(row[k])):
                raise ValueError(f'Old measurement changed: {key}, {k}: {old[k]} vs {row[k]}')
        matched[row['strategy']] += 1
    if expected:
        raise ValueError('Incomplete baseline replay')
    return dict(exact_matches=matched, metrics=metrics, reference_sha256={str(p): digest(p) for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    opt = parser.parse_args()
    out = opt.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('Use a fresh output directory')
    frozen = out/'frozen.json'
    write_json(frozen, freeze(opt.jobs))
    frozen_sha256 = digest(frozen)
    settings = read_json(frozen)['settings']
    valid_runs = len(settings) * 10 * len(VALID_SEEDS)
    print('Frozen', len(settings), 'cap-matched windows after', valid_runs, 'simulations', flush=True)
    jobs = [(s, arm) for s in settings for arm in ARMS]
    rows, hist, clipping = [], [], []
    with ProcessPoolExecutor(opt.jobs, initializer=init_test) as pool:
        for block, counts in pool.map(evaluate, jobs):
            rows.extend(block)
            if counts:
                h, n = counts
                hist.append(h)
                clipping.append(dict(net=h['net'], users=h['users'], cap=h['cap'],
                                     checked=h['rounds'], clipped=n))
    if digest(frozen) != frozen_sha256 or len(hist) != len(CELLS) or len(rows) != len(jobs)*len(TEST_SEEDS):
        raise ValueError('Missing runs or altered frozen selections')
    audit = verify(rows)
    to_csv(out/'test.csv', rows)
    to_csv(out/'actions.csv', hist)
    audit.update(valid_runs=valid_runs, runs=len(rows), unique_paths_per_cell=96, little_cap_audit=clipping,
                 frozen_sha256=frozen_sha256, test_sha256=digest(out/'test.csv'),
                 actions_sha256=digest(out/'actions.csv'))
    write_json(out/'audit.json', audit)
    print('Held-out simulations:', len(rows), 'exact matches:', dict(audit['exact_matches']))


if __name__ == '__main__':
    main()
