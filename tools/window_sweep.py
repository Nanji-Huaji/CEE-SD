"""Equal-budget validation search and locked held-out replay for three-tier windows."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from simulator.engine import Config, Engine
from simulator.experiment import summarize
from simulator.pricing import MeasuredPrices
from simulator.windows import Rule, load_paths, replay, rule_grid
from tools.window_summary import summarize as compare

NETWORKS = {'r10': (20, 10), 'r50': (20, 50), 'r150': (20, 150), 'slow': (1, 50)}
USERS = (1, 8, 32, 64)
VALID_SEEDS = (912, 913)
TEST_SEEDS = (1234, 1235, 1236, 1237, 1238)
FAMILIES = ('fixed', 'length', 'send', 'joint')
SLO = 10000.
OVERHEAD = .05  # ms, assumption per active local decision, not an RPC
DEFAULT_LUT = Path('experiments/exp/shared_serving_20261217/results/profile-03/lut.json')


class Prices(MeasuredPrices):
    def __init__(self, lut):
        super().__init__(lut)
        self.base_end = self.end_ms
        self.edge_extra = 0.

    def configure(self, rule, overhead):
        self.end_ms = self.base_end + (overhead if rule.little_threshold else 0.)
        self.edge_extra = overhead if rule.draft_threshold else 0.

    def latency(self, first, batch, kv, q):
        return super().latency(first, batch, kv, q) + (self.edge_extra if first.device=='edge' else 0.)


def measure(replays, prices, net, users, seed, valid):
    bw, rtt = NETWORKS[net]
    cfg = Config(users=users, warmup=96, requests=144 if valid else 288,
                 wan_mbps=bw, wan_rtt=rtt, seed=seed, batch=16, cloud_kv=24576)
    mapping = {id(r.plan): r for r in replays}
    res = Engine([r.plan for r in replays], cfg, prices).run()
    m, _ = summarize(res, cfg, SLO)
    cohort = [mapping[id(req.plan)] for req in res.completed]
    for r, req in zip(cohort, res.completed, strict=True):
        prompt = (req.plan.reserve - 144)*8 + (8 if req.plan.temp else 0)
        if req.wan_bytes != prompt + r.sent*8 + 12*r.rounds:
            raise ValueError('WAN byte accounting mismatch')
    n = sum(r.rounds for r in cohort)
    per128 = 128/m['completed_tokens']
    m.update(rounds128=n*per128, wan_bytes128=sum(r.wan_bytes for r in res.completed)*per128,
             mean_l=sum(r.little for r in cohort)/n, mean_d=sum(r.tail for r in cohort)/n,
             mean_sent=sum(r.sent for r in cohort)/n, immediate=sum(r.immediate for r in cohort)/n,
             mean_inner=sum(r.inner for r in cohort)/n)
    return m


def init(root, split, lut):
    global DATA, PRICES
    DATA = load_paths(root, split)
    if len(DATA) != (24 if split=='valid' else 96):
        raise ValueError('Unexpected number of request paths')
    PRICES = Prices(lut)


def worker(job):
    rule, settings, seeds, overhead, valid = job
    replays = [replay(path, rule) for path in DATA]
    PRICES.configure(rule, overhead)
    return [dict(net=net, seed=seed, policy=rule.policy, **asdict(rule),
                 **measure(replays, PRICES, net, users, seed, valid))
            for net, users in settings for seed in seeds]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def to_csv(path, rows):
    with path.open('x', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def run(opt, jobs, split):
    rows = []
    with ProcessPoolExecutor(max_workers=opt.jobs, initializer=init,
                             initargs=(opt.root, split, opt.lut)) as pool:
        for j, block in enumerate(pool.map(worker, jobs), 1):
            rows.extend(block)
            if j%20 == 0 or j == len(jobs):
                print(f'{split} {j}/{len(jobs)} jobs, {len(rows)} simulations', flush=True)
    return rows


def freeze(rows, metric, settings):
    # Caller supplies validation only. Treat ordering as a nuisance factor,
    # and use the other metric as tie-breaker when the SLO is unreachable.
    groups = defaultdict(lambda: defaultdict(list))
    for x in rows:
        if x['seed'] not in VALID_SEEDS:
            raise ValueError('Unexpected validation seed')
        key = x['net'], x['users'], x['policy']
        r = Rule(**{k:x[k] for k in Rule.__annotations__})
        groups[key][r].append(x)
    choices = []
    for net, users in settings:
        for p in FAMILIES:
            trials = groups[net,users,p]
            if len(trials)!=50 or any(sorted(v['seed'] for v in vs)!=list(VALID_SEEDS)
                                     for vs in trials.values()):
                raise ValueError('Unpaired selection grid')
            def score(r):
                return (fmean(v[metric] for v in trials[r]),
                        fmean(v['system_tps'] for v in trials[r]))
            best = max(trials, key=score)
            choices.append(dict(net=net, users=users, policy=p, rule=asdict(best),
                                valid_score=score(best)[0]))
    return choices


def manifest(root):
    files = [root/'inputs.json', root/'target.jsonl']
    files.extend(root/d/f'{role}.jsonl' for d in ('greedy','sampled') for role in ('little','draft'))
    return {str(f.relative_to(root)):digest(f) for f in files}


def validate(opt):
    settings = [(n,u) for n in NETWORKS for u in USERS]
    jobs = [(r, settings, VALID_SEEDS, OVERHEAD, True) for r in rule_grid()]
    rows = run(opt, jobs, 'valid')
    to_csv(opt.out/'valid.csv', rows)
    result = dict(lut_sha256=digest(opt.lut), path_sha256=manifest(opt.root),
                  valid_sha256=digest(opt.out/'valid.csv'), networks=NETWORKS, users=USERS,
                  valid_seeds=VALID_SEEDS, test_seeds=TEST_SEEDS, slo_ms=SLO, overhead_ms=OVERHEAD,
                  throughput=freeze(rows, 'system_tps', settings),
                  deadline=freeze(rows, 'goodput_rps', settings))
    with (opt.out/'frozen.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


def evaluate(opt):
    conf = json.loads(opt.frozen.read_bytes())
    if manifest(opt.root)!=conf['path_sha256'] or digest(opt.frozen.parent/'valid.csv')!=conf['valid_sha256']:
        raise ValueError('Data changed since validation')
    if not opt.sensitivity and (digest(opt.lut)!=conf['lut_sha256'] or opt.overhead!=OVERHEAD):
        raise ValueError('Primary test must match validation prices')
    groups = defaultdict(set)
    picks = {}
    for objective in ('throughput', 'deadline'):
        for row in conf[objective]:
            rule = Rule(**row['rule'])
            net, u = row['net'], row['users']
            if rule.policy!=row['policy']:
                raise ValueError('Rule family mismatch')
            groups[rule].add((net,u))
            picks[objective,net,u,rule.policy] = rule
    seeds = TEST_SEEDS if not opt.sensitivity else TEST_SEEDS[:2]
    jobs = [(r, [(n,u)], seeds, opt.overhead, False) for r,cells in groups.items()
            for n,u in sorted(cells)]
    rows = run(opt, jobs, 'test')
    for objective in ('throughput','deadline'):
        subset = [r for r in rows if picks[objective,r['net'],r['users'],r['policy']] ==
                  Rule(**{k:r[k] for k in Rule.__annotations__})]
        if len(subset) != len(NETWORKS)*len(USERS)*len(FAMILIES)*len(seeds):
            raise ValueError('Incomplete test')
        dest = opt.out/f'{objective}.csv'
        to_csv(dest, subset)
        with dest.open(newline='') as f:
            to_csv(opt.out/f'{objective}-comparisons.csv', compare(f))
    meta = dict(lut_sha256=digest(opt.lut), frozen_sha256=digest(opt.frozen),
                seeds=seeds, overhead_ms=opt.overhead, sensitivity=opt.sensitivity,
                distinct_runs=len(rows))
    (opt.out/'audit.json').write_text(json.dumps(meta, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--lut', type=Path, default=DEFAULT_LUT)
    p.add_argument('--frozen', type=Path, help='Evaluate only; without this flag, validate only')
    p.add_argument('--sensitivity', action='store_true')
    p.add_argument('--overhead', type=float, default=OVERHEAD)
    opt = p.parse_args()
    if opt.jobs<1 or not 0<=opt.overhead<1000 or (not opt.frozen and (opt.sensitivity or opt.overhead!=OVERHEAD)):
        p.error('Invalid run settings')
    opt.out.mkdir(parents=True, exist_ok=False)
    (evaluate if opt.frozen else validate)(opt)


if __name__ == '__main__':
    main()
