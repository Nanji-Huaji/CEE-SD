"""Separate same-state one-step value from full sequential-policy performance."""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean,median,quantiles

from simulator.send_value import ValuePolicy,labels
from simulator.window_rl import rollout,Policy
from simulator.windows import load_paths,Rule
from tools.send_value import OLD,locked
from tools.window_headroom import BASE,CELLS
from tools.window_resample import cluster_indices
from tools.window_sweep import (DEFAULT_LUT,OVERHEAD,TEST_SEEDS,NETWORKS,Prices,digest,measure,to_csv)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def weights():
    rng=random.Random(912800)
    return [[rng.randrange(48) for _ in range(48)] for _ in range(1000)]


BOOT=weights()


def interval(values):
    q=quantiles(values,n=20,method='inclusive')
    return q[0],q[-1]


def paired_mean(rows,keys,metric):
    parts={k:[0.,0] for k in keys}
    for r in rows:
        stats=parts[r['index']]
        stats[0]+=metric(r)
        stats[1]+=1
    arr=list(parts.values())
    totals=[]
    for draw in BOOT:
        count=sum(arr[i][1] for i in draw)
        if count:
            totals.append(sum(arr[i][0] for i in draw)/count)
    return interval(totals)


def auc(pairs):
    buckets=defaultdict(lambda:[0,0])
    for score,hit in pairs:
        buckets[score][hit]+=1
    wins=pos=neg=0
    for score,(zeros,ones) in sorted(buckets.items()):
        wins+=ones*(neg+.5*zeros)
        pos+=ones
        neg+=zeros
    return wins/(pos*neg) if pos*neg else None


def stats(rows,keys):
    gains=[r['gain_ms'] for r in rows]
    lo,hi=paired_mean(rows,keys,lambda r:r['gain_ms'])
    return dict(n=len(rows),mean_ms=fmean(gains),lo=lo,hi=hi,median_ms=median(gains),
                positive=fmean(x>0 for x in gains),extra=fmean(r['extra'] for r in rows))


def counts(rows,keys):
    return dict(**stats(rows,keys),current_ms=fmean(r['round_cost'] for r in rows),
                future_ms=fmean(r['future_saved'] for r in rows),
                fewer=fmean(r['rounds_saved']>0 for r in rows),
                predicted=fmean(r['prediction_ms'] for r in rows))


def one_step(root,out):
    points=read(root/'trial/points.csv')
    for x in points:
        for k in ('gain_ms','round_cost','future_saved','q','prediction_ms','temp'):
            x[k]=float(x[k])
        for k in ('m','d','t','i','extra','rounds_saved','index'):
            x[k]=int(x[k])
    keys=sorted({x['index'] for x in points})
    if len(keys)!=48:
        raise ValueError('Lost a question')
    table=[]
    checks=[]
    for net in NETWORKS:
        group=[r for r in points if r['net']==net]
        subsets=defaultdict(list)
        for r in group:
            q=r['q']
            prob='<.25' if q<.25 else '.25-.6' if q<.6 else '.6-.8' if q<.8 else '.8-.95' if q<.95 else '>=.95'
            slices=['all',r['decision'],'pred+' if r['prediction_ms']>0 else 'pred-',
                    'd='+str(r['d']),'T='+str(r['temp']),'extra='+str(r['extra']),
                    'rounds_saved='+str(r['rounds_saved']),'q='+prob,
                    'early' if r['d']<3 else 'mid' if r['d']<6 else 'late']
            for tag in slices:
                subsets[tag].append(r)
        for key,rows in sorted(subsets.items()):
            table.append(dict(net=net,group=key,**counts(rows,keys)))
        def win(r):
            return (int(r['prediction_ms']>0)-int(r['decision']=='continue'))*r['gain_ms']
        lo,hi=paired_mean(group,keys,win)
        checks.append(dict(net=net,n=len(group),auc=auc((r['prediction_ms'],r['gain_ms']>0) for r in group),
                            sign_accuracy=fmean((r['gain_ms']>0)==(r['prediction_ms']>0) for r in group),
                            always_stop_accuracy=fmean(r['gain_ms']<=0 for r in group),
                            rmse=math.sqrt(fmean((r['prediction_ms']-r['gain_ms'])**2 for r in group)),
                            mean_abs_error=fmean(abs(r['prediction_ms']-r['gain_ms']) for r in group),
                            always_continue=fmean(r['gain_ms'] for r in group),
                            confidence_rule=fmean(r['gain_ms']*(r['decision']=='continue') for r in group),
                            value_rule=fmean(r['gain_ms']*(r['prediction_ms']>0) for r in group),
                            clairvoyant=fmean(max(0.,r['gain_ms']) for r in group),
                            advantage_ms=fmean(win(r) for r in group),lo=lo,hi=hi))
    to_csv(out/'margins.csv',table)
    to_csv(out/'prediction.csv',checks)
    # Hold the reference rule and deck at r50: only change the WAN propagation.
    anchor=[r for r in points if r['net']=='r50']
    same=[]
    for rtt in (10,50,150):
        groups=defaultdict(list)
        for r in anchor:
            y=dict(r,gain_ms=r['gain_ms']+(rtt-50)*r['rounds_saved'])
            for tag in ('all',r['decision'],'d='+str(r['d']),
                        'early' if r['d']<3 else 'mid' if r['d']<6 else 'late'):
                groups[tag].append(y)
        for tag,rows in sorted(groups.items()):
            same.append(dict(rtt=rtt,group=tag,**stats(rows,keys)))
    to_csv(out/'same_points.csv',same)


def waves(root,out):
    paths=load_paths(BASE,'test')
    models={(r['net'],r['users']):r for r in locked(root/'trial')}
    lookup={(p.index,p.temp):p for p in paths}
    keys=sorted({p.index for p in paths})
    prices=Prices(DEFAULT_LUT)
    src=read(root/'paired/pairs.csv')
    rows=[]
    for cell in CELLS:
        net,u=cell
        item=models[cell]
        policy=ValuePolicy(**item['model'])
        rule=Rule(**item['rule'])
        prices.configure(rule,OVERHEAD)
        group=[r for r in src if (r['net'],int(r['users']))==cell]
        if len(group)!=96 or {(int(r['index']),float(r['temp'])) for r in group}!=lookup.keys():
            raise ValueError('Not paired by path')
        for r in group:
            r['index']=int(r['index'])
            p=lookup[r['index'],float(r['temp'])]
            t,m=int(r['t']),int(r['m'])
            pt,=[x for x in labels(p,rule,prices,*NETWORKS[net]) if (x.t,x.m)==(t,m)]
            for k in ('gain_ms','batch_gain_ms','stop_ms','plus_ms'):
                r[k]=float(r[k])
            r['extra']=int(r['extra'])
            if (abs(r['stop_ms']-r['plus_ms']-r['gain_ms'])>1e-6 or r['extra']!=pt.extra
                    or r['decision']!=pt.decision or int(r['i'])!=pt.i or int(r['d'])!=m-pt.i-1
                    or (u==1 and abs(pt.gain-r['gain_ms'])>1e-6)):
                raise ValueError('Branch mismatch')
            r['pred']=policy.estimate(pt.l,pt.i,m,128-t,p.draft[t])
            r['isolated']=pt.gain
        for key,subset in [('all',group),('pred+',[r for r in group if r['pred']>0]),
                           ('pred-',[r for r in group if r['pred']<=0])]:
            if not subset:
                continue
            rows.append(dict(net=net,users=u,group=key,**stats(subset,keys),
                             batch_ms=fmean(r['batch_gain_ms'] for r in subset),
                             isolated_ms=fmean(r['isolated'] for r in subset)))
    to_csv(out/'waves.csv',rows)


def init_boot(root):
    global PATHS,MODELS,PRICES,DRAWS,OLD_POLICIES
    MODELS={(r['net'],r['users']):r for r in locked(root/'trial')}
    PATHS=load_paths(BASE,'test')
    assert [p.index for p in PATHS[:48]]==[p.index for p in PATHS[48:]]
    PRICES=Prices(DEFAULT_LUT)
    DRAWS={(r['net'],int(r['users']),int(r['draw'])):r for r in read(OLD/'audit/draws.csv')}
    OLD_POLICIES={(r['net'],r['users']):Policy(**r['best']['policy']) for r in
                  json.loads((OLD/'policies.json').read_bytes())['policies'] if r['arm']=='rl_send'}


def batch(job):
    cell,start=job
    net,u=cell
    item=MODELS[cell]
    PRICES.configure(Rule(**item['rule']),OVERHEAD)
    plans=[[rollout(p,ValuePolicy(**cfg)) for p in PATHS] for cfg in (item['model'],item['best']['model'])]
    rows=[]
    for j in range(start,start+10):
        ref=DRAWS[net,u,j]
        ids=cluster_indices(j)
        def tps(reps):
            return measure([reps[i] for i in ids],PRICES,net,u,44100+j,False)['system_tps']
        if j==0 and tps([rollout(p,OLD_POLICIES[cell]) for p in PATHS])!=float(ref['rl_send']):
            raise ValueError('Original draw no longer matches')
        rows.append(dict(net=net,users=u,draw=j,rl_send=float(ref['rl_send']),send=float(ref['send']),
                         value=tps(plans[0]),refined=tps(plans[1])))
    return rows


def policies(root,out,jobs):
    with ProcessPoolExecutor(jobs,initializer=init_boot,initargs=(root,)) as pool:
        rows=[r for group in pool.map(batch,[(c,k) for k in range(0,60,10) for c in CELLS]) for r in group]
    to_csv(out/'draws.csv',rows)
    runs=read(root/'reference/test.csv')+read(root/'trial/test.csv')
    raw={((r['net'],int(r['users'])),r['strategy'],int(r['seed']),float(r['fee'])):r for r in runs}
    def mean(cell,name,k,n=5,cost=.05):
        fee=0. if name in ('fixed','locked') else cost
        return fmean(float(raw[cell,name,s,fee][k]) for s in TEST_SEEDS[:n])
    summary=[]
    cells=[]
    for a,b in [('value','send'),('refined','send'),('value','rl_send'),('refined','rl_send'),
                ('refined','value'),('value','fixed'),('refined','fixed')]:
        subset=[]
        for c in CELLS:
            def diff(k,n=5,cost=.05):
                return 100*(mean(c,a,k,n,cost)/mean(c,b,k,n)-1)
            record=dict(net=c[0],users=c[1],strategy=a,ref=b,gain=diff('system_tps'),
                        p95=diff('p95_latency_ms'),rounds=diff('rounds128'),
                        fee05=diff('system_tps',2),fee15=diff('system_tps',2,.15))
            subset.append(record)
            cells.append(record)
        lo=hi=None
        if b!='fixed':
            lo,hi=interval([fmean(100*(r[a]/r[b]-1) for r in rows if r['draw']==j) for j in range(60)])
        summary.append(dict(strategy=a,ref=b,lo=lo,hi=hi,wins=sum(r['gain']>0 for r in subset),
                            **{k:fmean(r[k] for r in subset) for k in ('gain','p95','rounds','fee05','fee15')}))
    to_csv(out/'policy_cells.csv',cells)
    to_csv(out/'policies.csv',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=['steps','waves','policies'])
    p.add_argument('--jobs',type=int,default=8)
    opt=p.parse_args()
    out=opt.root/'results'
    out.mkdir(exist_ok=True)
    for name,sha in json.loads((opt.root/'trial/audit.json').read_bytes()).items():
        if digest(opt.root/'trial'/name)!=sha:
            raise ValueError('Changed evaluation input')
    if opt.stage=='steps':
        one_step(opt.root,out)
    elif opt.stage=='waves':
        waves(opt.root,out)
    else:
        policies(opt.root,out,opt.jobs)
    print('Finished',opt.stage)


if __name__=='__main__':
    main()
