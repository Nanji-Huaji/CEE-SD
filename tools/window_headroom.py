"""Pre-RL opportunity check. Two commands: validation then frozen evaluation."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from simulator.headroom import Probe, causal, check_isolated, oracle
from simulator.windows import Rule, load_paths, replay
from tools.window_sweep import (DEFAULT_LUT, NETWORKS, OVERHEAD, TEST_SEEDS, USERS, VALID_SEEDS,
                                Prices, digest, manifest, measure, to_csv)

BASE = Path('experiments/exp/adaptive_windows_20261217')
CELLS = [(n,u) for n in NETWORKS for u in USERS]
PROXIES = [(1,1),(2,2),(4,4),(4,10),(8,8),(8,20)]
END = [0., .1,.25,.4,.6,.85,1.2,1.8,2.5]
EDGE = [Probe()] + [Probe(b,0.,penalty) for b in (.18,.35,.55,.75,1.,1.4,2.,3.)
                   for penalty in (0.,.25)]
MODES = ('edge','end','both')


def inputs(root):
    file = root/'validation/frozen.json'
    config = json.loads(file.read_bytes())
    if config['path_sha256']!=manifest(root) or config['lut_sha256']!=digest(DEFAULT_LUT):
        raise ValueError('The previous experiment changed')
    return config['throughput']


def init(root, split):
    global PRICES, DATA, RULES
    RULES = inputs(root)
    PRICES = Prices(DEFAULT_LUT)
    DATA = load_paths(root,split)


def rules(net,u):
    return {r['policy']:Rule(**r['rule']) for r in RULES if r['net']==net and r['users']==u}


def run(cell, name, spec, valid, fee=OVERHEAD):
    net,u = cell
    configs = rules(net,u)
    anchor = configs['send']
    if name in MODES:
        weights = tuple(spec)
        # Dynamic decisions pay the same fee as the previous experiment.
        # Edge-only leaves the fixed Little rule free of any dynamic fee.
        PRICES.configure(Rule(5,9,0. if name=='edge' else .1,.1),fee)
        bw,rtt = NETWORKS[net]
        paths, costs = zip(*(oracle(p,name,anchor,PRICES,bw,rtt,weights) for p in DATA))
        if u==1:
            assert weights==(1,1)
            check_isolated(paths,costs,PRICES,bw,rtt)
    elif name in ('probe_edge','probe_both'):
        probe = Probe(**spec)
        PRICES.configure(Rule(5,9,probe.end_budget > 0,.1),fee)
        paths = [causal(p,anchor,probe) for p in DATA]
    else:
        rule = configs[name]
        PRICES.configure(rule,fee)
        paths = [replay(p,rule) for p in DATA]
    return [dict(net=net,strategy=name,seed=seed,spec=json.dumps(spec),
                 **measure(paths,PRICES,net,u,seed,valid))
            for seed in (VALID_SEEDS if valid else TEST_SEEDS)]


def validate(cell):
    net,u = cell
    table = []
    def best(name, grid):
        def evaluate(spec):
            rows = run(cell,name,spec,True)
            table.extend(rows)
            return fmean(r['system_tps'] for r in rows)
        return max(grid,key=evaluate)
    chosen = {}
    for mode in MODES:
        chosen[mode] = best(mode, PROXIES if u>1 else [(1,1)])
    edge = best('probe_edge', [asdict(p) for p in EDGE])
    chosen['probe_edge'] = edge
    # Freeze edge first; the zero budget is the exact fixed-Little fallback.
    chosen['probe_both'] = best('probe_both',[dict(edge,end_budget=b) for b in END])
    return dict(net=net,users=u,chosen=chosen),table


def test(choice):
    cell = choice['net'],choice['users']
    rows = []
    for name,spec in dict(fixed={},send={},joint={},**choice['chosen']).items():
        rows.extend(run(cell,name,spec,False))
    return rows


def aggregate(rows, base_results):
    previous = {}
    with (base_results/'test/throughput.csv').open() as f:
        for x in csv.DictReader(f):
            previous[x['net'],int(x['users']),x['policy'],int(x['seed'])] = x
    out = []
    for net,u in CELLS:
        arms = {}
        for r in rows:
            if (r['net'],r['users']) != (net,u):
                continue
            name = r['strategy']
            if name in ('fixed','send','joint'):
                prior = previous[net,u,name,r['seed']]
                for k in ('system_tps','rounds128','mean_l','mean_d','p95_latency_ms'):
                    if float(prior[k])!=r[k]:
                        raise ValueError(f'Baseline drift for {name}/{net}/{u}/{k}')
            arms.setdefault(name,[]).append(r)
        assert len(arms)==8
        metrics = ('system_tps','p95_latency_ms','p95_ttft_ms','goodput_rps','rounds128',
                   'wan_bytes128','mean_l','mean_d','mean_edge_wait_ms','mean_cloud_wait_ms')
        vals = {}
        for name,group in arms.items():
            assert tuple(r['seed'] for r in group)==TEST_SEEDS
            vals[name] = {k:fmean(r[k] for r in group) for k in metrics}
        for name,v in vals.items():
            gains = [100*(x['system_tps']/b['system_tps']-1)
                     for x,b in zip(arms[name],arms['send'],strict=True)]
            ref = 'edge' if name=='both' else 'probe_edge' if name=='probe_both' else 'send'
            out.append(dict(net=net,users=u,strategy=name,**v,
                            vs_send=100*(v['system_tps']/vals['send']['system_tps']-1),
                            p95_vs_send=100*(v['p95_latency_ms']/vals['send']['p95_latency_ms']-1),
                            min_gain=min(gains),max_gain=max(gains),
                            incremental_vs=ref,incremental=100*(v['system_tps']/vals[ref]['system_tps']-1)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--frozen',type=Path)
    opt = p.parse_args()
    inputs(opt.base)
    meta = dict(base_sha256=digest(opt.base/'validation/frozen.json'),lut_sha256=digest(DEFAULT_LUT),
                fee_ms=OVERHEAD,valid_seeds=list(VALID_SEEDS),test_seeds=list(TEST_SEEDS))
    opt.out.mkdir(exist_ok=False,parents=True)
    if opt.frozen:
        frozen = json.loads(opt.frozen.read_bytes())
        if any(frozen[k]!=v for k,v in meta.items()) or (
                frozen['valid_sha256']!=digest(opt.frozen.parent/'validation.csv')):
            raise ValueError('Validation metadata changed')
        settings = frozen['settings']
        if [(v['net'],v['users']) for v in settings]!=CELLS:
            raise ValueError('Incomplete settings')
        with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(opt.base,'test')) as pool:
            rows = [r for block in pool.map(test,settings) for r in block]
        summary = aggregate(rows,opt.base)
        to_csv(opt.out/'runs.csv',rows)
        to_csv(opt.out/'summary.csv',summary)
        print('Paired holdout runs:',len(rows),'; matched all prior baselines')
        (opt.out/'audit.json').write_text(json.dumps(dict(frozen_sha256=digest(opt.frozen),
                                                         runs=len(rows)),indent=2))
    else:
        with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(opt.base,'valid')) as pool:
            settings, blocks = zip(*pool.map(validate,CELLS))
        rows = [r for block in blocks for r in block]
        to_csv(opt.out/'validation.csv',rows)
        meta.update(settings=settings,valid_sha256=digest(opt.out/'validation.csv'))
        (opt.out/'frozen.json').write_text(json.dumps(meta,indent=2))
        print('Frozen validation runs:',len(rows))


if __name__=='__main__':
    main()
