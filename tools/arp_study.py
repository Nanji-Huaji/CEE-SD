"""Acceptance diagnostics and validation-matched ARP rules without RL."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
from statistics import fmean

from simulator.arp_windows import paths,HEAD
from simulator.headroom import Probe,causal
from simulator.windows import Rule,decide,LIMIT
from tools.window_headroom import BASE,CELLS,EDGE,END,inputs
from tools.window_rl import write
from tools.window_sweep import (DEFAULT_LUT,OVERHEAD,TEST_SEEDS,VALID_SEEDS,
                                Prices,digest,measure,to_csv)


def auc(rows):
    # Each positive is compared to all negatives, ties contribute half.
    pos=neg=earlier=points=0
    counts={}
    for p,y in rows:
        counts.setdefault(p,[0,0])[y]+=1
    for p,(zeros,ones) in sorted(counts.items()):
        points+=ones*(earlier+zeros/2)
        earlier+=zeros
        pos+=ones
        neg+=zeros
    return points/(pos*neg)


def metrics(rows):
    bins=[[] for _ in range(10)]
    for p,y in rows:
        bins[min(9,int(p*10))].append(p-y)
    return dict(n=len(rows),observed=fmean(y for _,y in rows),mean=fmean(p for p,_ in rows),
                brier=fmean((p-y)**2 for p,y in rows),auc=auc(rows),
                nll=-fmean(math.log(max(1e-15,p if y else 1-p)) for p,y in rows),
                ece=sum(abs(sum(b)) for b in bins)/len(rows))


def labels(path,fixed):
    # One paired observation for each canonical prefix, with no window selection.
    for t,y in enumerate(path.target):
        little,draft=path.little[t][0],path.draft[t][0]
        yield 'prefix','little',little,int(little[0]==draft[0])
        yield 'prefix','draft',draft,int(draft[0]==y)
    # Additional policy-independent audit on reached positions of a fixed 3+5
    # controller. Include the first rejection, never label its descendants zero.
    t=0
    while t<len(path.target):
        little,draft=path.little[t],path.draft[t]
        l,_,m=decide(fixed,LIMIT-t,little,draft)
        for j in range(l):
            hit=int(little[j][0]==draft[j][0])
            yield 'reached','little',little[j],hit
            if not hit:
                break
        a=0
        while a<m and t+a<len(path.target):
            hit=int(draft[a][0]==path.target[t+a])
            yield 'reached','draft',draft[a],hit
            if not hit:
                break
            a+=1
        t+=min(a+1,len(path.target)-t)


def diagnostics(root):
    fixed=Rule(3,5,0.,0.)
    table=[]
    for split in ['train','valid','test']:
        buckets={}
        for path in paths(root,split):
            for view,stage,(_,p,q),y in labels(path,fixed):
                for temp in (path.temp,'mix'):
                    for name,prob in [('arp',p),('raw',q)]:
                        buckets.setdefault((view,stage,temp,name),[]).append((prob,y))
        for (view,stage,temp,name),samples in buckets.items():
            table.append(dict(split=split,view=view,stage=stage,temp=temp,score=name,**metrics(samples)))
    to_csv(root/'prediction.csv',table)


def init(root,split):
    global DATA,RULES,PRICES
    DATA=paths(root,split)
    RULES={(r['net'],r['users']):Rule(**r['rule']) for r in inputs(BASE) if r['policy']=='send'}
    PRICES=Prices(DEFAULT_LUT)


def run(cell,probe,valid):
    net,u=cell
    anchor=RULES[cell]
    replays=[causal(p,anchor,probe) for p in DATA]
    PRICES.configure(Rule(5,9,float(probe.end_budget>0),1.),OVERHEAD)
    return [dict(net=net,strategy='arp_rule',seed=seed,fee=OVERHEAD,
                 **measure(replays,PRICES,net,u,seed,valid))
            for seed in (VALID_SEEDS if valid else TEST_SEEDS)]


def select(cell):
    trials=[]
    def score(probe):
        scores=[x['system_tps'] for x in run(cell,probe,True)]
        trials.append(dict(probe=asdict(probe),scores=scores))
        return fmean(scores)
    edge=max(EDGE,key=score)
    joint=max([replace(edge,end_budget=b) for b in END],key=score)
    return dict(net=cell[0],users=cell[1],best=asdict(joint),trials=trials)


def test(record):
    return run((record['net'],record['users']),Probe(**record['best']),False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    root=args.root
    diagnostics(root)
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(root,'valid')) as pool:
        results=list(pool.map(select,CELLS))
    frozen=root/'rule.json'
    write(frozen,dict(head=digest(HEAD),policies=results))
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(root,'test')) as pool:
        rows=[r for block in pool.map(test,json.loads(frozen.read_bytes())['policies']) for r in block]
    to_csv(root/'rule.csv',rows)
    print('Controlling for RL:',len(results),'validation selections,',len(rows),'evaluations')


if __name__=='__main__':
    main()
