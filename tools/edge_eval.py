"""Score the locked controller, with exact one-step interventions at disagreements."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from math import log, fsum
from pathlib import Path
import random
from statistics import fmean, median

from simulator.edge_next import ARMS, Next, Point
from simulator.drift import shocks
from simulator.edge_commit import label
from tools import edge_next as d
from tools.edge_next import CASES,SEEDS,get,put,digest,to_csv


FIELDS = ('p','bucket','product','adapted')
EXTRA = [('queue','fixed'),('queue','frozen'),('queue','prob'),('queue','wan'),('queue','bucket'),
         ('history','queue'),('quick','queue'),('patient','queue'),('quick','gate'),('patient','wait')]


def read(folder,name):
    with (folder/name).open() as f:
        yield from csv.DictReader(f)


def auc(scores):
    # A tied score receives half credit regardless of the order of the replay.
    pairs = sorted(scores)
    good = positives = negatives = 0
    i = 0
    while i<len(pairs):
        j = i
        count = 0
        while j<len(pairs) and pairs[j][0]==pairs[i][0]:
            count += pairs[j][1]
            j += 1
        misses = j-i-count
        good += count*(negatives+misses/2)
        negatives += misses
        positives += count
        i = j
    return good/(positives*negatives) if positives and negatives else None


def metrics(values,feature,subset):
    bins = [[] for i in range(10)]
    losses,brier = [],[]
    for p,y in values:
        if not (0<=p<=1 and y in (0,1)):
            raise ValueError('Invalid probability or label')
        bins[min(9,int(p*10))].append((p,y))
        losses.append(-log(max(1e-9,p if y else 1-p)))
        brier.append((p-y)**2)
    profile = []
    for i,group in enumerate(bins):
        if not group:
            continue
        predicted,observed = zip(*group)
        profile.append(dict(feature=feature,subset=subset,bin=i,count=len(group),
                            confidence=fmean(predicted),frequency=fmean(observed)))
    ece = fsum(x['count']*abs(x['confidence']-x['frequency']) for x in profile)/len(values)
    result = dict(subset=subset,feature=feature,n=len(values),avg=fmean(p for p,_ in values),
                  hit=fmean(y for _,y in values),auc=auc(values),brier=fmean(brier),nll=fmean(losses),ece=ece)
    return result,profile


def point(row):
    methods = {'rid':int,'t':int,'m':int,'net':str,'users':int,'queued':int,
               'old':{'False':False,'True':True}.__getitem__,'new':{'False':False,'True':True}.__getitem__}
    return Point(**{k:methods.get(k,float)(row[k]) for k in Point.__dataclass_fields__})


def gather(folder,model):
    features = defaultdict(list)
    disputes = defaultdict(list)
    counts = defaultdict(int)
    cutoff = model['cutoffs']['queue']
    for r in read(folder,'points.csv'):
        key = int(r['seed']),int(r['wave'])
        p,y = point(r),int(r['y'])
        counts[key] += 1
        if p.new!=(p.p>cutoff*p.pressure):
            raise ValueError('Features stale')
        tags = ['all',str(p.temp)]
        if .35<=p.risk<=.85:
            tags.append('boundary')
        if p.old!=p.new:
            tags.append('disagree')
            disputes[key].append((p,y))
        for tag in tags:
            for name in FIELDS:
                features[tag,name].append((getattr(p,name),y))
    sample,inventory = [],[]
    if set(counts)!={(s,w) for s in SEEDS for w in range(2)}:
        raise ValueError('Missing wave for fork sample')
    for key,n in counts.items():
        seed,w = key
        points = disputes[key]
        chosen = random.Random(74329+seed*100+w).sample(points,min(20,len(points)))
        sample.extend((seed,w,p,y) for p,y in chosen)
        inventory.append(dict(seed=seed,wave=w,opportunities=n,disputes=len(points),
                              more=sum(p.new for p,y in points),
                              more_hits=sum(p.new and y for p,y in points),
                              send_hits=sum(not p.new and y for p,y in points),draws=len(chosen)))
    return features,sample,inventory


def fork(job):
    seed,w,p,y = job
    paths,seq = list(d.groups(d.PATHS,64,seed))[w]
    if label(paths[p.rid],p.t,p.m)!=y:
        raise ValueError('Mismatched sampled point')
    twins = []
    for action in (False,True):
        e = Next(paths,d.P,d.S,d.MODEL,shocks('mix',seq),'take',d.CUTS,
                 fork=(p,action),record=True)
        rows = e.run()
        d.check(e,rows,paths)
        if e.moment!=p or e.outcome is None or e.force_end is not None:
            raise ValueError('Missing action')
        paid = [(m,again,time) for rid,t,m,again,time in e.actions if rid==p.rid and t==p.t]
        if not (paid[-1][0]==p.m+int(action) and not paid[-1][1]
                and (not action or paid[-2]==(p.m,True,p.time) and paid[-1][2]>p.time)):
            raise ValueError('Not exactly one more forward')
        twins.append((rows,e.outcome,paid))
    (a,stop,pa),(b,more,pb) = twins
    if pa[:-1]!=pb[:-2] or more[1]-stop[1]!=y or more[0]-stop[0]!=1:
        raise ValueError('Failed one-step check')
    diff = [x.finish-z.finish for x,z in zip(a,b,strict=True)]  # + means continuing helped
    own = diff[p.rid]
    return dict(seed=seed,wave=w,rid=p.rid,index=paths[p.rid].index,t=p.t,m=p.m,temp=p.temp,net=p.net,
                queued=p.queued,pressure=p.pressure,p=p.p,risk=p.risk,old=int(p.old),new=int(p.new),y=y,
                stop_k=stop[1],more_k=more[1],extra_edge_ms=pb[-1][2]-p.time,
                response_ms=stop[2]-more[2],own_ms=own,others_ms=(fsum(diff)-own)/63,
                wave_ms=max(x.finish for x in a)-max(x.finish for x in b),
                rounds=a[p.rid].rounds-b[p.rid].rounds)


def resamples():
    g = random.Random(6009)
    return [g.choices(SEEDS,k=len(SEEDS)) for _ in range(4000)]


def effects(rows,draws):
    result = []
    for tag in ('chosen','send','more','y0','y1'):
        selected = [r for r in rows if tag=='chosen' or (tag=='send' and not r['new']) or (tag=='more' and r['new'])
                    or tag=='y'+str(r['y'])]
        if not selected:
            continue
        for k in ('extra_edge_ms','response_ms','own_ms','others_ms','wave_ms','rounds'):
            per = defaultdict(list)
            for r in selected:
                # For 'chosen', 'more', 'send', + means learned decision helped.
                # For y0/1, + means MORE helped. Always report raw extra step cost.
                sign = 1 if k=='extra_edge_ms' or tag[0]=='y' or r['new'] else -1
                per[r['seed']].append(sign*r[k])
            vals = [v for vec in per.values() for v in vec]
            sums = {i:fsum(per[i]) for i in SEEDS}
            boot = []
            for ids in draws:
                n = sum(len(per[i]) for i in ids)
                if n:
                    boot.append(sum(sums[i] for i in ids)/n)
            boot.sort()
            result.append(dict(group=tag,metric=k,n=len(vals),hit=fmean(r['y'] for r in selected),
                               mean=fmean(vals),median=median(vals),positive=sum(v>1e-8 for v in vals),
                               negative=sum(v< -1e-8 for v in vals),lo=boot[int(.05*len(boot))-1],hi=boot[int(.95*len(boot))-1]))
    return result


def aggregate(folder,draws):
    raw = {(r['case'],int(r['seed']),r['arm']):r for r in read(folder,'per_seed.csv')}
    if len(raw)!=len(CASES)*len(SEEDS)*len(ARMS):
        raise ValueError('Missing seed')
    means,changes = [],[]
    for c in CASES:
        for a in ARMS:
            rows = [raw[c,i,a] for i in SEEDS]
            means.append(dict(case=c,arm=a,**{k:fmean(float(r[k]) for r in rows) for k in rows[0]
                                              if k not in ('case','arm','seed')}))
        for a,b in [(a,'take') for a in ARMS if a!='take']+EXTRA:
            row = dict(case=c,arm=a,base=b)
            for k in ('tps','ttft','p95','mean','end_ms'):
                x,y = [{i:float(raw[c,i,arm][k]) for i in SEEDS} for arm in (a,b)]
                row[k] = 100*(fmean(x.values())/fmean(y.values())-1) if any(y.values()) else None
                if k=='tps':
                    row['wins'] = sum(x[i]>y[i] for i in SEEDS)
                if k=='tps' or (c=='mix' and k in ('ttft','p95')):
                    boot = sorted(100*(sum(x[i] for i in ids)/sum(y[i] for i in ids)-1) for ids in draws)
                    row[k+'_lo'],row[k+'_hi'] = boot[199],boot[3799]
                elif k in ('ttft','p95'):
                    row[k+'_lo'],row[k+'_hi'] = None,None
            changes.append(row)
    return means,changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=16)
    args = parser.parse_args()
    out = args.out
    audit = get(out/'audit.json')
    for f,sha in audit['hashes'].items():
        if digest(out/f)!=sha:
            raise ValueError(f)
    model = get(out/'model.json')
    for name,sha in model['files'].items():
        if digest(Path(name))!=sha:
            raise ValueError(name)
    samples,chosen,qty = gather(out,model)
    if sum(x['opportunities'] for x in qty)!=audit['points']:
        raise ValueError('Probe accounting')
    print('disputes',sum(r['disputes'] for r in qty),'sampled',len(chosen),flush=True)
    draws = resamples()
    means,changes = aggregate(out,draws)
    for r in changes:
        if r['case']=='mix':
            print(r['arm'],r['base'],*[round(r[k],3) for k in ('tps','tps_lo','tps_hi','wins','ttft','p95','end_ms')],flush=True)
    scores,profile = [],[]
    for (subset,name),values in samples.items():
        stats,curve = metrics(values,name,subset)
        scores.append(stats);profile.extend(curve)
        print('score',subset,name,stats['n'],*[round(stats[k],5) for k in ('hit','avg','brier','auc','ece')],flush=True)
    del samples
    with ProcessPoolExecutor(args.jobs,initializer=d.init,initargs=(model,'test')) as pool:
        results = list(pool.map(fork,chosen))
    forks = effects(results,draws)
    for r in forks:
        if r['metric'] in ('wave_ms','own_ms','rounds'):
            print(r['group'],r['metric'],r['n'],*[round(r[k],4) for k in ('hit','mean','lo','hi','median')])
    hashes = {}
    for name,items in [('means',means),('comparison',changes),('metrics',scores),('calibration',profile),
                       ('opportunities',qty),('forks',results),('effects',forks)]:
        file = out/(name+'.csv')
        to_csv(file,items)
        hashes[file.name] = digest(file)
    put(out/'checks.json',dict(hashes=hashes,code=digest(Path('tools/edge_eval.py')),twins=len(results),draws=len(draws)))


if __name__=='__main__':
    main()
