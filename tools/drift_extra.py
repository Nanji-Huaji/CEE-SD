"""Exploratory: same TAKE under static pricing, and isolated one-decision forks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from pathlib import Path
import random
from statistics import fmean, median

from simulator.drift import Drift, shocks
from simulator.experiment import _p95
from tools import drift as d
from tools.drift_summary import interval

SEEDS = range(8100,8112)
BLOCK = (0.,27.5,55.,110.)
ARMS = ('risk','live','take055','tuned','take','wait','gate')


@dataclass(frozen=True)
class Partial:
    raw: object
    length: float

    def network(self,t):
        return self.raw.network(t)

    def scale(self,t,user):
        return self.raw.scale(t,user)

    def blocked(self,t,device):
        if device=='cloud':
            return self.raw.blocked(t,device)
        return max(0.,self.raw.blocked(t,device)-(110.-self.length))


class Paired(Drift):
    stamp = None
    candidates = None
    flipped = False
    constant = None

    def more(self,r,prefix,remaining):
        live = super().more(r,prefix,remaining)
        if self.arm!='take' or not r.slot.t or r.m>=min(10,remaining-1):
            return live
        risk = self.states[r.rid].risk
        if self.constant is not None:
            return risk<self.constant
        if live!=(risk<.55):
            signature = (r.rid,r.slot.t,r.m,live,self.now,risk,self.observe(r)[:2])
            if self.candidates is not None:
                self.candidates.append(signature)
            if signature==self.stamp:
                if self.flipped:
                    raise ValueError('Duplicate intervention')
                self.flipped = True
                return not live
        return live


def tune():
    s,p = d.settings(),d.prices()
    old = d.load_paths(d.BASE,'valid')
    scores = {}
    for threshold in sorted({r.threshold for r in s.values()}):
        values = []
        for n in (8,64):
            for seed in (651,652,653):
                paths,seq = next(d.groups(old*3,n,seed))
                e = Paired(paths,p,s,None,shocks('mix',seq),'take')
                e.constant = threshold
                rows = e.run()
                values.append(1000*sum(r.delivered for r in rows)/max(r.finish for r in rows))
        scores[threshold] = values
    return {k:fmean(y/max(v[j] for v in scores.values()) for j,y in enumerate(row)) for k,row in scores.items()}


def simulate(job):
    seed,length,arm,tuned = job
    span = 0.
    requests,interventions,waves = [],[],[]
    for paths,seq in d.groups(d.PATHS,64,seed):
        clock = Partial(shocks('mix',seq),length)
        e = Paired(paths,d.P,d.S,d.MODEL,clock,'take' if arm in ('take055','tuned') else arm)
        e.constant = {'take055':.55,'tuned':tuned}.get(arm)
        if arm=='take' and length==110:
            e.candidates = []
        rows = e.run()
        last = max(r.finish for r in rows)
        span += last
        requests.extend(rows)
        for r,p in zip(rows,paths,strict=True):
            if r.delivered!=len(p.target) or r.plan.path is not p:
                raise ValueError('Different request')
        if e.candidates is None:
            continue
        waves.append(dict(seq=seq,decisions=len(e.candidates),longer=sum(a[3] for a in e.candidates)))
        for sig in random.Random(339100+seq).sample(e.candidates,min(20,len(e.candidates))):
            rid,t,m,again,at,risk,(net,u) = sig
            alt = Paired(paths,d.P,d.S,d.MODEL,clock,'take')
            alt.stamp = sig
            other = alt.run()
            if not alt.flipped:
                raise ValueError('History did not reproduce')
            diffs = [b.finish-a.finish for a,b in zip(rows,other,strict=True)]
            interventions.append(dict(seed=seed,seq=seq,rid=rid,t=t,m=m,more=int(again),at=at,risk=risk,
                net=net,users=u,own_ms=diffs[rid],batch_ms=max(r.finish for r in other)-last,
                others_ms=(sum(diffs)-diffs[rid])/63,rounds=other[rid].rounds-rows[rid].rounds))
    n = len(requests)
    tokens = sum(r.delivered for r in requests)
    assert n==128 and tokens==16275
    r = dict(seed=seed,block=length,arm=arm,tps=tokens*1000/span,
             ttft=_p95([r.first-r.arrival for r in requests]),p95=_p95([r.latency for r in requests]),
             available=100*sum(r.available for r in requests)/(sum(r.rounds for r in requests)-n),
             end_ms=fmean(r.end_ms for r in requests),used128=128*sum(r.used for r in requests)/tokens)
    return r,waves,interventions


def sum_up(rows,forks):
    rng = random.Random(218714)
    draws = [rng.choices(range(len(SEEDS)),k=len(SEEDS)) for _ in range(4000)]
    raw = {(r['block'],r['seed'],r['arm']):r for r in rows}
    if len(raw)!=len(BLOCK)*len(SEEDS)*len(ARMS):
        raise ValueError('Unpaired comparison')
    comparisons = []
    for length in BLOCK:
        for a,b in [('take','take055'),('take','tuned'),('take','live'),('live','risk'),('wait','take'),
                    ('gate','take'),('take','risk'),('wait','risk'),('take055','risk')]:
            r = dict(block=length,arm=a,base=b)
            for k in ('tps','ttft','p95'):
                x,y = [[raw[length,i,arm][k] for i in SEEDS] for arm in (a,b)]
                r[k] = 100*(fmean(x)/fmean(y)-1.)
                if k=='tps':
                    r['lo'],r['hi'] = interval(x,y,draws)
            for k in ('available','used128','end_ms'):
                r[k] = fmean(raw[length,i,a][k] for i in SEEDS)
            comparisons.append(r)
            print(length,a,b,*[round(r[k],3) for k in ('tps','lo','hi','ttft','p95','available')])
    effects = []
    for name in ('all','send','more'):
        selected = [x for x in forks if name=='all' or x['more']==int(name=='more')]
        if not selected:
            continue
        for key in ('own_ms','batch_ms','others_ms','rounds'):
            values = [x[key] for x in selected]
            groups = [[x[key] for x in selected if x['seed']==i] for i in SEEDS]
            samples = sorted(sum(sum(groups[j]) for j in ids)/max(1,sum(len(groups[j]) for j in ids)) for ids in draws)
            row = dict(action=name,metric=key,n=len(values),average=fmean(values),median=median(values),
                       wins=sum(x>1e-8 for x in values),ties=sum(abs(x)<=1e-8 for x in values),
                       lo=samples[199],hi=samples[3799])
            effects.append(row)
            print(name,key,len(values),*(round(row[k],3) for k in ('average','median','lo','hi','wins','ties')))
    return comparisons,effects


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('out',type=Path)
    arg.add_argument('--jobs',type=int,default=16)
    args = arg.parse_args()
    out = args.out
    if d.digest(out/'frozen.json')!='bd330a9ae112f34868d310338228c1962db49319483d476d7ec49b836efd2578':
        raise ValueError('Main calibration changed')
    scores = tune()
    threshold = max(scores,key=scores.get)
    print('TAKE old validation',threshold,scores,flush=True)
    d.put(out/'extra.json',dict(scores=scores,threshold=threshold,protocol=d.digest(d.ROOT/'ops/extra.md'),
                                 code=d.digest(Path('tools/drift_extra.py'))))
    tasks = [(i,x,a,threshold) for x in reversed(BLOCK) for i in SEEDS for a in ARMS]
    rows,waves,forks = [],[],[]
    with ProcessPoolExecutor(args.jobs,initializer=d.init,initargs=(d.get(out/'frozen.json'),)) as pool:
        for row,w,f in pool.map(simulate,tasks):
            rows.append(row); waves.extend(w); forks.extend(f)
    comparisons,effects = sum_up(rows,forks)
    for name,group in [('extra',rows),('disagree',waves),('forks',forks),('controlled',comparisons),('effects',effects)]:
        d.to_csv(out/(name+'.csv'),group)


if __name__=='__main__':
    main()
