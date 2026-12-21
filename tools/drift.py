"""Frozen dynamic-load study. Usage: python -B -S -m tools.drift NEW_DIR --jobs 20"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from statistics import fmean
from types import SimpleNamespace

from simulator.drift import Drift, ARMS, arrivals, shocks
from simulator.drift_value import fit
from tools.little_race import (ROOT as PREVIOUS, BASE, FRESH, prices, Policy, load_paths,
                               digest, get, put, manifest, to_csv, DEFAULT_LUT, COST)

ROOT = Path('experiments/exp/drift_20261218')
LOCK = PREVIOUS/'run/frozen.json'
SEEDS = tuple(range(4380,4392))
CASES = {**{k:(64,k,.5,100.,800.) for k in ('still','wan','end','edge','cloud','mix')},
         **{f'mix{n}':(n,'mix',.5,100.,800.) for n in (1,8,32)},
         'free':(64,'mix',0.,100.,800.), 'dear':(64,'mix',2.,100.,800.),
         'stale':(64,'mix',.5,400.,800.), 'fast':(64,'mix',.5,100.,250.),
         'slow':(64,'mix',.5,100.,2400.)}
PANEL = ARMS+('clair',)


def settings():
    if digest(LOCK)!='a3493d2978f67f1ce78e46fccf70bab08dcba583d3e7fa4d7aca3b88560c1b49':
        raise ValueError('Old choice table changed')
    return {(r['net'],r['users']):SimpleNamespace(threshold=r['threshold'],policy=Policy(**r['rl']),
            values={float(t):v for t,v in r['values'].items()},route={float(k):a for k,a in r['choices'].items()})
            for r in get(LOCK)['rows']}


def groups(paths,n,seed):
    order = list(paths)
    random.Random(seed).shuffle(order)
    for k in range(0,len(order),n):
        yield order[k:k+n],seed*1000+k//n


def freeze():
    s = settings()
    if manifest(BASE)!=get(LOCK)['old_data']:
        raise ValueError('Old paths changed')
    old = load_paths(BASE,'valid')
    if len(old)!=24:
        raise ValueError('Calibration panel size')
    p = prices()
    model = fit(old)
    # Strong fixed comparator: single threshold tuned on waves of old paths ONLY.
    # Repetition compensates for the smaller calibration set, not more data.
    grid = sorted({v.threshold for v in s.values()})
    scores = {}
    for threshold in grid:
        rates = []
        for n in (8,64):
            for seed in (651,652,653):
                part,seq = next(groups(old*3,n,seed))
                run = Drift(part,p,s,model,shocks('mix',seq),'risk',threshold=threshold)
                rows = run.run()
                rates.append(1000*sum(r.delivered for r in rows)/max(r.finish for r in rows))
        scores[threshold] = rates
    perf = {k:fmean(y/max(v[j] for v in scores.values()) for j,y in enumerate(row))
            for k,row in scores.items()}
    files = [LOCK,DEFAULT_LUT,COST,ROOT/'ops/plan.md',Path('simulator/drift.py'),
             Path('simulator/drift_value.py'),Path('tools/drift.py')]
    return dict(threshold=max(perf,key=perf.get),scores=perf,model=model,cases=CASES,arms=PANEL,
                seeds=SEEDS,old=manifest(BASE),files={str(f):digest(f) for f in files})


def init(frozen):
    global S,P,MODEL,THRESHOLD,PATHS
    S,P,MODEL,THRESHOLD = settings(),prices(),frozen['model'],frozen['threshold']
    PATHS = load_paths(FRESH,'test')
    if len(PATHS)!=128 or [x.index for x in PATHS[:64]]!=[x.index for x in PATHS[64:]]:
        raise ValueError('Expected 64 prompt pairs')


def run(job):
    case,seed,arm = job
    n,kind,fee,lag,epoch = CASES[case]
    waves = []
    for w,(paths,seq) in enumerate(groups(PATHS,n,seed)):
        shock = shocks(kind,seq,epoch)
        engine = Drift(paths,P,S,MODEL,shock,arm,fee=fee,lag=lag,threshold=THRESHOLD)
        rows = engine.run()
        tokens = sum(r.delivered for r in rows)
        last = max(r.finish for r in rows)
        for r,path,at in zip(rows,paths,arrivals(n),strict=True):
            if not (r.plan.path is path and r.delivered==len(path.target) and r.arrival==at<r.first<=r.finish
                    and r.wan_bytes==r.plan.prompt+8*r.sent+12*r.rounds
                    and r.lan_bytes==r.plan.prompt+8*r.delivered+4*(r.rounds+r.stops)+12*r.uploads
                    and 0<=r.matched<=r.used<=r.offered<=r.uploads<=r.calls
                    and r.sent>=r.rounds>=1 and r.take<=r.available<=r.rounds-1):
                raise ValueError(('Cohort, timing or billing',job,w,r.rid))
        if any(d.scheduled+engine.vacation[k]>last+1e-6 for k,d in engine.devices.items()):
            raise ValueError('External reservation or GPU overbooked')
        if engine.tokens!=tokens or engine.peak!=n:
            raise ValueError('Wrong concurrency or delivered tokens')
        signature = repr((seq,shock,[(x.index,x.temp) for x in paths],arrivals(n)))
        wave = dict(case=case,seed=seed,arm=arm,wave=w,n=n,trace=hashlib.sha256(signature.encode()).hexdigest()[:20],
                    tokens=tokens,span_ms=last,edge_ms=engine.devices['edge0'].scheduled,
                    cloud_ms=engine.devices['cloud'].scheduled,edge_block=engine.vacation['edge0'],
                    cloud_block=engine.vacation['cloud'])
        for key in ('calls','used','matched','uploads','stops','available','waits','wait_ms','rounds','sent',
                    'end_ms','extra_kv','lan_bytes','wan_bytes','edge_wait','cloud_wait','kv_wait'):
            wave[key] = sum(getattr(r,key) for r in rows)
        for key in ('changes','net_changes','speed_changes','marginal','continues','accepts','bonus'):
            wave[key] = sum(getattr(s,key) for s in engine.states)
        wave['acceptance'] = json.dumps([s.accepts/r.sent for s,r in zip(engine.states,rows,strict=True)],separators=(',',':'))
        wave['latencies'] = json.dumps([r.latency for r in rows],separators=(',',':'))
        wave['firsts'] = json.dumps([r.first-r.arrival for r in rows],separators=(',',':'))
        waves.append(wave)
    return waves


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('out',type=Path)
    arg.add_argument('--jobs',type=int,default=16)
    args = arg.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    frozen = freeze()
    put(out/'frozen.json',frozen)
    print('Calibration',frozen['threshold'],frozen['scores'],frozen['model']['samples'],flush=True)
    audit = PREVIOUS/'run/audit.json'
    if digest(audit)!='1683e233097d10a5bec3341f56583749df9c89c1d7b3dfcc409fd61595ae4cf1' or get(audit)['manifest']!=manifest(FRESH):
        raise ValueError('Changed replay inputs')
    jobs = [(k,i,a) for k in CASES for i in SEEDS for a in PANEL]
    results = []
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(frozen,)) as pool:
        for j,rows in enumerate(pool.map(run,jobs),1):
            results.extend(rows)
            if j%180==0:
                print(j,'/',len(jobs),rows[0]['case'],flush=True)
    to_csv(out/'waves.csv',results)
    put(out/'audit.json',dict(inputs=manifest(FRESH),rows=len(results),jobs=len(jobs),
        hashes={f:digest(out/f) for f in ('frozen.json','waves.csv')}))
    print('Paired wave rows',len(results),flush=True)


if __name__=='__main__':
    main()
