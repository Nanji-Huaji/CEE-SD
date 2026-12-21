"""Paired shared-queue draws and separate temperature panels for locked policies."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean,quantiles

from simulator.arp_windows import OLD,paths
from simulator.headroom import Probe,causal
from simulator.window_rl import Policy,rollout
from simulator.windows import Rule,load_paths
from tools.arp_trial import chosen,config,online_measure,EXTRA
from tools.window_headroom import BASE,CELLS,inputs
from tools.window_resample import cluster_indices
from tools.window_sweep import Prices,DEFAULT_LUT,OVERHEAD,TEST_SEEDS,digest,measure,to_csv

DRAWS=60


def records(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def init(root,family):
    global DATA,OLD_DATA,PRICES,POLICIES,RULES,REF,DRAWS_OLD,OLD_PARAMS,FAMILY
    FAMILY=family
    DATA=paths(root,'test')
    OLD_DATA=load_paths(BASE,'test')
    if len(DATA)!=96 or [p.index for p in DATA[:48]]!=[p.index for p in DATA[48:]]:
        raise ValueError('Missing question pairs')
    PRICES=Prices(DEFAULT_LUT)
    POLICY_PATH=root/('rule.json' if family=='rule' else f'{family}/policies.json')
    POLICIES=json.loads(POLICY_PATH.read_bytes())['policies']
    RULES={(r['net'],r['users']):Rule(**r['rule']) for r in inputs(BASE) if r['policy']=='send'}
    REF=records(OLD/'rl.csv')
    DRAWS_OLD={(r['net'],int(r['users']),int(r['draw'])):r for r in records(OLD/'audit/draws.csv')}
    OLD_PARAMS=json.loads((OLD/'policies.json').read_bytes())['policies']


def check(job):
    cell,lo,hi=job
    net,u=cell
    def local(records):
        return [r for r in records if (r['net'],int(r['users']))==cell]
    controllers={}
    for r in local(POLICIES):
        if FAMILY=='rule':
            probe=Probe(**r['best'])
            controllers['arp_rule']=([causal(p,RULES[cell],probe) for p in DATA],bool(probe.end_budget))
        else:
            policy=chosen(r)
            pool=policy if FAMILY=='queue' else [rollout(p,policy) for p in DATA]
            controllers[FAMILY+'_'+r['arm']]=(pool,policy.dynamic_end)
    if lo==0:
        for r in local(OLD_PARAMS):
            policy=Policy(**r['best']['policy'])
            controllers[r['arm']]=([rollout(p,policy) for p in OLD_DATA],policy.dynamic_end)
    def perf(name,draw,seed):
        policy,dynamic=controllers[name]
        PRICES.configure(Rule(5,9,float(dynamic),1.),OVERHEAD)
        if not isinstance(policy,list):
            return online_measure([DATA[k] for k in draw],policy,config(net,u,seed,'test'),PRICES)['system_tps']
        return measure([policy[k] for k in draw],PRICES,net,u,seed,False)['system_tps']
    draws,panels=[],[]
    for b in range(lo,hi):
        ref=DRAWS_OLD[net,u,b]
        ids,seed=cluster_indices(b),44100+b
        row=dict(net=net,users=u,draw=b,rl_send=float(ref['rl_send']),rl_both=float(ref['rl_both']),
                 probe_both=float(ref['probe_both']))
        for name in controllers:
            if name.startswith('rl_'):
                if b==0 and perf(name,ids,seed)!=float(ref[name]):
                    raise ValueError('Paired baseline mismatch')
            else:
                row[name]=perf(name,ids,seed)
        draws.append(row)
    if lo==0:
        for name in controllers:
            if name.startswith('rl_'):
                reference=next(r for r in local(REF) if r['strategy']==name and int(r['seed'])==1234
                               and float(r['fee'])==OVERHEAD)
                if perf(name,range(96),1234)!=float(reference['system_tps']):
                    raise ValueError('Archived RL throughput mismatch')
            for j in (0,1):
                for seed in TEST_SEEDS[:2]:
                    score=perf(name,range(48*j,48*j+48),seed)
                    panels.append(dict(net=net,users=u,strategy=name,temp=j*.8,seed=seed,system_tps=score))
    return draws,panels


def bounds(samples,a,b):
    values={}
    for r in samples:
        values.setdefault(int(r['draw']),[]).append(100*(float(r[a])/float(r[b])-1))
    q=quantiles([fmean(x) for x in values.values()],n=20,method='inclusive')
    return dict(strategy=a,ref=b,p05=q[0],p50=q[9],p95=q[-1])


def all_bounds(root):
    rows={}
    for family in ('rule',*EXTRA):
        for r in records(root/f'draws_{family}.csv'):
            key=r['net'],int(r['users']),int(r['draw'])
            row=rows.setdefault(key,{})
            if any(row[k]!=v for k,v in r.items() if k in row):
                raise ValueError('Older draws do not match')
            row.update(r)
    if len(rows)!=16*DRAWS:
        raise ValueError('Missing paired samples')
    contrasts=[('arp_rule','probe_both')]
    for family in EXTRA:
        contrasts.extend([(family+'_send','rl_send'),(family+'_both','rl_both'),
                          (family+'_both','rl_send'),(family+'_send','arp_rule'),
                          (family+'_both',family+'_send')])
    contrasts.extend([('queue_send','dual_send'),('queue_both','dual_both')])
    out=[]
    for cell in [('all',0),*CELLS]:
        group=[x for k,x in rows.items() if cell[0]=='all' or k[:2]==cell]
        for a,b in contrasts:
            out.append(dict(net=cell[0],users=cell[1],**bounds(group,a,b)))
    to_csv(root/'bounds.csv',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('family',choices=['rule',*EXTRA,'aggregate'])
    p.add_argument('--jobs',type=int,default=4)
    opt=p.parse_args()
    root,family=opt.root,opt.family
    if family=='aggregate':
        all_bounds(root)
        return
    src=root/('rule.json' if family=='rule' else f'{family}/policies.json')
    if family!='rule' and json.loads((src.parent/'audit.json').read_bytes())['frozen']!=digest(src):
        raise ValueError('Changed model')
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(root,family)) as pool:
        jobs=[(cell,k,k+15) for k in range(0,DRAWS,15) for cell in CELLS]
        draws,panels=zip(*pool.map(check,jobs))
    to_csv(root/f'draws_{family}.csv',[r for group in draws for r in group])
    to_csv(root/f'temp_{family}.csv',[r for group in panels for r in group])
    print(family,len(jobs)*15,'paired draws, temperature panels checked')


if __name__=='__main__':
    main()
