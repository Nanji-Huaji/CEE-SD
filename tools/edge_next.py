"""Fit on the retired panel, tune on validation, then run the predeclared comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import fmean

from simulator.drift import arrivals, shocks, Drift
from simulator.edge_commit import fit, label
from simulator.edge_next import ARMS, FAMILIES, Next, Scores, bins
from simulator.experiment import _p95
from simulator.windows import load_paths
from tools.drift import BASE, FRESH, LOCK, COST, DEFAULT_LUT, ROOT as PREVIOUS, settings, groups, prices
from tools.little_race import digest, get, put, manifest, to_csv

ROOT = Path('experiments/exp/edge_next_20261218')
SEEDS = tuple(range(19500,19512))
CASES = {'mix':(64,'mix',100.),'mix1':(1,'mix',100.),'mix8':(8,'mix',100.),
         'mix32':(32,'mix',100.),'still':(64,'still',100.),'edge':(64,'edge',100.),
         'wan':(64,'wan',100.),'stale':(64,'mix',400.)}
GRID = (.20,.25,.30,.35,.40,.45,.50,.55)


def init(model,phase):
    global PATHS,MODEL,S,P,CUTS
    MODEL = Scores(model)
    S,P,CUTS = settings(),prices(),model.get('cutoffs',{})
    PATHS = load_paths(BASE,'valid') if phase=='valid' else load_paths(FRESH,'test')
    if len(PATHS)!=(24 if phase=='valid' else 128):
        raise ValueError('Wrong data split')


def tune(job):
    n,seed = job
    paths,seq = next(groups(PATHS*3,n,seed))
    wave = shocks('mix',seq)
    base = Drift(paths,P,S,None,wave,'take').run()
    ref = max(r.finish for r in base)
    rows = []
    for family in FAMILIES:
        for theta in GRID:
            engine = Next(paths,P,S,MODEL,wave,family,{family:theta})
            rows_run = engine.run()
            end = max(r.finish for r in rows_run)
            rows.append(dict(seed=seed,n=n,arm=family,theta=theta,ref_ms=ref,ms=end,ratio=ref/end))
    return rows


def freeze(out,jobs):
    if (digest(PREVIOUS/'run/frozen.json')!='bd330a9ae112f34868d310338228c1962db49319483d476d7ec49b836efd2578'
            or manifest(BASE)!=get(LOCK)['old_data']):
        raise ValueError('Archived study changed')
    old = load_paths(BASE,'test')
    if len(old)!=96:
        raise ValueError('Expected 48 old training pairs')
    model = {'logit':fit(old),'bins':bins(old)}
    print('training labels',model['logit']['samples'],flush=True)
    with ProcessPoolExecutor(min(8,jobs),initializer=init,initargs=(model,'valid')) as pool:
        trials = [r for group in pool.map(tune,[(n,i) for n in (8,64) for i in range(812,816)]) for r in group]
    to_csv(out/'selection.csv',trials)
    cuts = {}
    for family in FAMILIES:
        perf = {x:fmean(r['ratio'] for r in trials if r['arm']==family and r['theta']==x) for x in GRID}
        cuts[family] = max(perf,key=perf.get)
        print('tune',family,cuts[family],{k:round(v,5) for k,v in perf.items()},flush=True)
    files = (Path('simulator/edge_commit.py'),Path('simulator/edge_next.py'),Path('simulator/drift.py'),
             Path('tools/edge_next.py'),ROOT/'ops/plan.md',COST,DEFAULT_LUT,LOCK)
    model.update(cutoffs=cuts,cases=CASES,seeds=SEEDS,arms=ARMS,train=manifest(BASE),
                 files={str(f):digest(f) for f in files})
    put(out/'model.json',model)
    return get(out/'model.json')


def audit_data():
    if digest(PREVIOUS/'run/audit.json')!='b0e690f38f62972fe70d88dee8f152475dc823dbdd519911369507f660d3d951':
        raise ValueError('Mismatched previous panel digest')
    if get(PREVIOUS/'run/audit.json')['inputs']!=manifest(FRESH):
        raise ValueError('Mismatched input data')
    old,fresh = get(BASE/'inputs.json'),get(FRESH/'inputs.json')
    panels = [[x for x in old if x['split']==s] for s in ('test','valid')]+[fresh]
    if [len(g) for g in panels]!=[48,12,64]:
        raise ValueError('Changed cohorts')
    for k in ('prompt_id','index'):
        if len({x[k] for g in panels for x in g})!=124:
            raise ValueError('Overlapping prompt splits')
    return [len(g) for g in panels]


def check(engine,rows,paths):
    for path,r,at in zip(paths,rows,arrivals(len(paths)),strict=True):
        if not (r.plan.path is path and r.delivered==len(path.target) and r.arrival==at<r.first<=r.finish
                and r.wan_bytes==r.plan.prompt+8*r.sent+12*r.rounds
                and r.lan_bytes==r.plan.prompt+8*r.delivered+4*(r.rounds+r.stops)+12*r.uploads
                and 0<=r.matched<=r.used<=r.offered<=r.uploads<=r.calls
                and r.sent>=r.rounds>=1 and r.take<=r.available<=r.rounds-1):
            raise ValueError('Broken path, timing or bills')
    if engine.tokens!=sum(len(x.target) for x in paths) or engine.peak!=len(paths):
        raise ValueError('Changed concurrency or outputs')


def run(job):
    case,seed,arm = job
    n,kind,lag = CASES[case]
    capture = case=='mix' and arm=='take'
    waves,points,requests = [],[],[]
    for w,(paths,seq) in enumerate(groups(PATHS,n,seed)):
        clock = shocks(kind,seq)
        engine = Next(paths,P,S,MODEL,clock,arm,CUTS,lag=lag,observe_points=capture)
        rows = engine.run()
        check(engine,rows,paths)
        if capture:
            # Reproduce all baseline timings with the original, unmodified engine.
            ref = Drift(paths,P,S,None,clock,'take',lag=lag).run()
            if any((x.first,x.finish,x.sent,x.rounds,x.calls)!=(y.first,y.finish,y.sent,y.rounds,y.calls)
                   for x,y in zip(rows,ref,strict=True)):
                raise ValueError('Probe changed reference scheduling')
        requests.extend(rows)
        span = max(r.finish for r in rows)
        key = repr(([(p.index,p.temp) for p in paths],arrivals(n),clock,seq))
        device = engine.devices
        wave = dict(case=case,seed=seed,arm=arm,wave=w,trace=hashlib.sha256(key.encode()).hexdigest()[:20],
                    tokens=engine.tokens,span=span,n=n,decisions=engine.checked,longer=engine.continued,
                    edge_ms=device['edge0'].scheduled,cloud_ms=device['cloud'].scheduled,
                    edge_batches=sum(device['edge0'].histogram.values()),cloud_batches=sum(device['cloud'].histogram.values()))
        for k in ('rounds','sent','used','matched','end_ms','calls','stops','lan_bytes','wan_bytes',
                  'edge_wait','cloud_wait','kv_wait','wait_ms','waits'):
            wave[k] = sum(getattr(r,k) for r in rows)
        wave['accepted'] = sum(s.accepts for s in engine.states)
        wave['lengths'] = json.dumps([r.latency for r in rows],separators=(',',':'))
        wave['first'] = json.dumps([r.first-r.arrival for r in rows],separators=(',',':'))
        waves.append(wave)
        if capture:
            for p in engine.points:
                path = paths[p.rid]
                y = label(path,p.t,p.m)
                points.append(dict(seed=seed,wave=w,index=path.index,**asdict(p),y=y))
    def total(field):
        return sum(w[field] for w in waves)
    tok = total('tokens')
    if tok!=16275 or len(requests)!=128:
        raise ValueError('Incomplete seed')
    span = total('span')
    agg = dict(case=case,seed=seed,arm=arm,tps=1000*tok/span,ttft=_p95([r.first-r.arrival for r in requests]),
               p95=_p95([r.latency for r in requests]),mean=fmean(r.latency for r in requests),
               edge_util=100*total('edge_ms')/span,cloud_util=100*total('cloud_ms')/span,
               m=total('sent')/total('rounds'),accept=100*total('accepted')/total('sent'),
               cont=100*total('longer')/total('decisions'))
    for k in ('calls','sent','used','matched','rounds','waits','stops','decisions'):
        agg[k+'128'] = total(k)*128/tok
    agg['edge_forwards128'] = agg['sent128']-agg['matched128']
    for k in ('end_ms','lan_bytes','wan_bytes','edge_wait','cloud_wait','kv_wait','wait_ms'):
        agg[k] = total(k)/128
    return agg,waves,points


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('out',type=Path)
    arg.add_argument('--jobs',type=int,default=16)
    args = arg.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    model = freeze(out,args.jobs)
    panels = audit_data()
    jobs = [(case,seed,arm) for case in CASES for seed in SEEDS for arm in ARMS]
    panel,per,paired = [],[],{}
    num = 0
    with (out/'points.csv').open('x',newline='') as f, ProcessPoolExecutor(
            args.jobs,initializer=init,initargs=(model,'test')) as pool:
        for j,(agg,waves,points) in enumerate(pool.map(run,jobs),1):
            per.append(agg)
            for w in waves:
                k = w['case'],w['seed'],w['wave']
                sig,arms = paired.setdefault(k,(w['trace'],set()))
                if sig!=w['trace'] or w['arm'] in arms:
                    raise ValueError('Unpaired waves')
                arms.add(w['arm'])
            panel.extend(waves)
            if points:
                if not num:
                    writer = csv.DictWriter(f,fieldnames=list(points[0]))
                    writer.writeheader()
                writer.writerows(points)
                num += len(points)
            if j%(len(SEEDS)*len(ARMS))==0:
                print('finished',agg['case'],j,len(jobs),flush=True)
    if not all(a==set(ARMS) for sig,a in paired.values()):
        raise ValueError('Missing arms')
    to_csv(out/'waves.csv',panel)
    to_csv(out/'per_seed.csv',per)
    files = ('points.csv','model.json','selection.csv','waves.csv','per_seed.csv')
    put(out/'audit.json',dict(hashes={f:digest(out/f) for f in files},test=manifest(FRESH),panels=panels,
        waves=len(panel),jobs=len(jobs),points=num))
    print('Paired outputs:',len(panel),'waves;',num,'decisions',flush=True)


if __name__=='__main__':
    main()
