"""Question-cluster resampling: rerun the entire shared system, not individual rows."""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import quantiles

from simulator.windows import Rule, load_paths, replay
from tools.window_sweep import (DEFAULT_LUT, NETWORKS, OVERHEAD, USERS, Prices,
                                digest, manifest, measure, to_csv)


def init(root, config, lut, policy):
    global CANDIDATES, PRICES, CHOICES, POLICY
    POLICY = policy
    data = load_paths(root, 'test')
    assert len(data)==96 and [r.index for r in data[:48]]==[r.index for r in data[48:]]
    PRICES = Prices(lut)
    CHOICES = {(r['net'],r['users'],r['policy']):Rule(**r['rule'])
               for r in config['throughput'] if r['policy'] in ('fixed', POLICY)}
    CANDIDATES = {rule:[replay(p,rule) for p in data] for rule in set(CHOICES.values())}


def cluster_indices(b):
    # Same draw for all networks in a replicate. Keep both temperatures.
    rng = random.Random(771100+b)
    sampled = [rng.randrange(48) for _ in range(48)]
    return sampled + [i+48 for i in sampled]


def replicate(key):
    net,users,b = key
    draws = cluster_indices(b)
    result = {}
    for name in ('fixed', POLICY):
        r = CHOICES[net,users,name]
        deck = [CANDIDATES[r][i] for i in draws]
        PRICES.configure(r, OVERHEAD)
        result[name] = measure(deck, PRICES, net, users, 44100+b, False)
    f,j = result['fixed'],result[POLICY]
    return dict(net=net, users=users, replicate=b, gain_pct=100*(j['system_tps']/f['system_tps']-1),
                goodput_delta=j['goodput_rps']-f['goodput_rps'],
                p95_change_pct=100*(j['p95_latency_ms']/f['p95_latency_ms']-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('frozen', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--policy', choices=['joint', 'send', 'length'], default='joint')
    p.add_argument('--replicates', type=int, default=100)
    p.add_argument('--jobs', type=int, default=4)
    opt = p.parse_args()
    cfg = json.loads(opt.frozen.read_bytes())
    if cfg['path_sha256']!=manifest(opt.root) or cfg['lut_sha256']!=digest(DEFAULT_LUT):
        raise ValueError('Input mismatch')
    opt.out.mkdir(exist_ok=False)
    jobs = [(n,u,i) for n in NETWORKS for u in USERS for i in range(opt.replicates)]
    with ProcessPoolExecutor(max_workers=opt.jobs, initializer=init,
                             initargs=(opt.root,cfg,DEFAULT_LUT,opt.policy)) as pool:
        rows = []
        for i,r in enumerate(pool.map(replicate,jobs),1):
            rows.append(r)
            if i%opt.replicates==0:
                print(i,'/',len(jobs), flush=True)
    to_csv(opt.out/'draws.csv', rows)
    bands = []
    for n in NETWORKS:
        for u in USERS:
            group = [r for r in rows if r['net']==n and r['users']==u]
            row = dict(net=n,users=u,n=len(group))
            for metric in ['gain_pct','goodput_delta','p95_change_pct']:
                q = quantiles([r[metric] for r in group],n=20,method='inclusive')
                row.update({metric+'_p05':q[0], metric+'_p95':q[-1]})
            bands.append(row)
    to_csv(opt.out/'bands.csv',bands)


if __name__=='__main__':
    main()
