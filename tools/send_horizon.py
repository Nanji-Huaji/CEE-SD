"""Train cross-fitted edge lookahead, choose depth on validation, freeze, then test."""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from simulator.send_horizon import HorizonPolicy, fit, samples
from simulator.send_value import labels
from simulator.window_rl import rollout
from simulator.windows import LIMIT, Rule, load_paths
from tools.send_value import OLD
from tools.window_headroom import BASE, CELLS, inputs
from tools.window_rl import load_train, write
from tools.window_sweep import (DEFAULT_LUT, NETWORKS, OVERHEAD, TEST_SEEDS, VALID_SEEDS,
                                Prices, digest, measure, to_csv)

DEPTHS = (1, 2, 4, 9)
FOLDS = 4


def _init(split):
    global DATA, PRICES
    DATA = load_train(OLD/'train', BASE) if split == 'train' else load_paths(BASE, split)
    if len(DATA) != (96 if split == 'test' else 24):
        raise ValueError('Incomplete request split')
    PRICES = Prices(DEFAULT_LUT)


def train(key):
    net, rule = key
    PRICES.configure(rule, OVERHEAD)
    prompts = [samples(p, rule, PRICES, *NETWORKS[net]) for p in DATA]
    weights, n = fit(prompts, FOLDS, max(DEPTHS))
    return dict(rule=asdict(rule), n=n, weights=weights)


def policy(item, depth):
    return HorizonPolicy(item['rule']['little'], tuple(item['weights'][:depth]))


def select(scores):
    """One score per paired validation seed, preferring shallower exact ties."""
    if len(scores) != len(DEPTHS) or any(len(s) != len(VALID_SEEDS) for s in scores):
        raise ValueError('Incomplete validation grid')
    return DEPTHS[max(range(len(scores)), key=lambda j: fmean(scores[j]))]


def validate(item):
    net, u = item['net'], item['users']
    PRICES.configure(Rule(**item['rule']), OVERHEAD)
    scores = []
    for h in DEPTHS:
        model = policy(item, h)
        reps = [rollout(p, model) for p in DATA]
        scores.append([measure(reps, PRICES, net, u, s, True)['system_tps'] for s in VALID_SEEDS])
    return dict(**item, valid_tps=scores, depth=select(scores))


def _rules():
    rules = {(r['net'], r['users']): Rule(**r['rule']) for r in inputs(BASE) if r['policy'] == 'send'}
    if rules.keys() != set(CELLS) or any(r.policy != 'send' for r in rules.values()):
        raise ValueError('Missing send-only anchor')
    return rules


def _settings():
    return dict(base=digest(BASE/'validation/frozen.json'), lut=digest(DEFAULT_LUT),
                networks={k: list(v) for k, v in NETWORKS.items()}, fee=OVERHEAD,
                depths=list(DEPTHS), valid_seeds=list(VALID_SEEDS), test_seeds=list(TEST_SEEDS))


def freeze(jobs):
    rules = _rules()
    # No contention in the labels: users only enter via the frozen rule. Share
    # fits for identical (WAN, rule), not the validation choice of depth.
    keys = list(dict.fromkeys((net, rules[net, u]) for net, u in CELLS))
    train_sha = {f: digest(OLD/'train'/f) for f in ('inputs.json', 'greedy/little.jsonl', 'greedy/draft.jsonl')}
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=('train',)) as pool:
        models = dict(zip(keys, pool.map(train, keys), strict=True))
    print('Fitted', len(models), 'chains; sample counts:', [x['n'] for x in models.values()], flush=True)
    items = [dict(net=n, users=u, **models[n, rules[n, u]]) for n, u in CELLS]
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=('valid',)) as pool:
        chosen = list(pool.map(validate, items))
    return dict(**_settings(), train_sha256=train_sha, prompt_folds=FOLDS, policies=chosen)


def init_replay(folder: Path):
    """Initialize once per process from the freeze, BASE and standard pricing files."""
    global SETTINGS, PLANS
    saved = json.loads((folder/'frozen.json').read_bytes())
    rules = _rules()
    if (any(saved[k] != v for k, v in _settings().items()) or
            [(r['net'], r['users']) for r in saved['policies']] != CELLS):
        raise ValueError('Changed inputs or incomplete frozen settings')
    SETTINGS = dict(zip(CELLS, saved['policies'], strict=True))
    for cell, item in SETTINGS.items():
        if (Rule(**item['rule']) != rules[cell] or len(item['weights']) != max(DEPTHS)
                or select(item['valid_tps']) != item['depth']):
            raise ValueError(f'Invalid frozen selection for {cell}')
    _init('test')
    PLANS = {}


def _replay(net, u, ids, seed):
    item = SETTINGS[net, u]
    if not ids or any(not 0 <= j < len(DATA) for j in ids):
        raise ValueError('Expected nonempty sequence of test path indices')
    if (net, u) not in PLANS:
        model = policy(item, item['depth'])
        PLANS[net, u] = [rollout(p, model) for p in DATA]
    PRICES.configure(Rule(**item['rule']), OVERHEAD)
    return measure([PLANS[net, u][j] for j in ids], PRICES, net, u, seed, False)


def tps(net: str, u: int, ids: list[int], seed: int) -> float:
    """Resample the deck in the supplied order (duplicates allowed), then run DES."""
    return _replay(net, u, ids, seed)['system_tps']


def evaluate(job):
    net, u, h = job
    item = SETTINGS[net, u]
    if h:
        model = policy(item, h)
        reps = [rollout(p, model) for p in DATA]
        PRICES.configure(Rule(**item['rule']), OVERHEAD)
    rows = []
    for s in TEST_SEEDS:
        metrics = (measure(reps, PRICES, net, u, s, False) if h else
                   _replay(net, u, range(len(DATA)), s))
        rows.append(dict(net=net, seed=s, strategy=f'horizon_{h}' if h else 'horizon',
                         fee=OVERHEAD, depth=h or item['depth'], **metrics))
    return rows


def directions(net):
    """Matched states actually visited by the original rule, without contention.

    Compare forced-one and forced-one-then-causal-stopping gains at the SAME
    states. The latter telescopes along each chosen branch, not over rounds.
    """
    item = SETTINGS[net, 1]
    rule = Rule(**item['rule'])
    PRICES.configure(rule, OVERHEAD)
    models = {h: policy(item, h) for h in DEPTHS}
    groups = defaultdict(list)
    for path in DATA:
        args = path, rule, PRICES, *NETWORKS[net]
        gains = {(p.t, p.m): p.gain for p in labels(*args, visited=False)}
        for p in labels(*args):
            state = p.l, p.i, p.m, LIMIT - p.t, path.draft[p.t]
            one = models[1].estimate(*state) > 0
            for h, model in models.items():
                score = model.estimate(*state)
                end = model.option_end(*state)
                gain = sum(gains[p.t, m] for m in range(p.m, end))
                tags = ['all', 'continue' if score > 0 else 'stop']
                if (score > 0) != one:
                    tags.append('switch_to_continue' if score > 0 else 'switch_to_stop')
                for tag in tags:
                    groups[h, tag].append((score, p.gain, gain, end - p.m, gain if score > 0 else 0.))
    names = ('prediction_ms', 'forced_one_ms', 'forced_option_ms', 'option_draws', 'chosen_option_ms')
    return [dict(net=net, users=1, depth=h, group=tag, n=len(rows),
                 **dict(zip(names, map(fmean, zip(*rows)), strict=True)))
            for (h, tag), rows in sorted(groups.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=10)
    opt = p.parse_args()
    if opt.jobs < 1:
        p.error('Need at least one worker')
    out = opt.out
    out.mkdir(parents=True, exist_ok=False)
    frozen = out/'frozen.json'
    write(frozen, freeze(opt.jobs))
    sha = digest(frozen)
    print('Frozen', len(CELLS), 'selections before test:', sha, flush=True)
    jobs = [(net, u, h) for net, u in CELLS for h in (*DEPTHS, None)]
    with ProcessPoolExecutor(opt.jobs, initializer=init_replay, initargs=(out,)) as pool:
        rows = [r for block in pool.map(evaluate, jobs) for r in block]
        checks = [r for block in pool.map(directions, NETWORKS) for r in block]
    grid = {(r['net'], r['users'], r['seed'], r['strategy']): r for r in rows}
    if len(grid) != len(jobs)*len(TEST_SEEDS) or digest(frozen) != sha:
        raise ValueError('Missing results or changed freeze')
    for net, u in CELLS:
        for s in TEST_SEEDS:
            r = grid[net, u, s, 'horizon']
            name = f"horizon_{r['depth']}"
            if dict(r, strategy=name) != grid[net, u, s, name]:
                raise ValueError('Selected replay disagrees with fixed depth')
    to_csv(out/'test.csv', rows)
    to_csv(out/'directions.csv', checks)
    write(out/'audit.json', dict(frozen_sha256=sha, test_sha256=digest(out/'test.csv'),
                                 directions_sha256=digest(out/'directions.csv'), runs=len(rows)))
    print('Tested', len(rows), 'runs; independently replayed all selected depths')


if __name__ == '__main__':
    main()
