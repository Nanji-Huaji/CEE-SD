"""Train an edge marginal-latency regressor, then PGPE on its decision boundary."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
from statistics import fmean

from simulator.engine import Config,Engine
from simulator.headroom import pack
from simulator.send_value import ValuePolicy,labels,features,ridge,replay_actions
from simulator.windows import LIMIT,Rule,load_paths,replay
from simulator.window_rl import rollout,pgpe
from tools.window_headroom import BASE,CELLS,inputs
from tools.window_rl import TRAIN_SEEDS,STEPS,write,load_train,metadata
from tools.window_sweep import DEFAULT_LUT,NETWORKS,OVERHEAD,TEST_SEEDS,VALID_SEEDS,Prices,digest,measure,to_csv

OLD=Path('experiments/exp/rl_headroom_20261217')


def init(split):
    global DATA,PRICES,RULES
    RULES={(r['net'],r['users']):Rule(**r['rule']) for r in inputs(BASE) if r['policy']=='send'}
    DATA=load_train(OLD/'train',BASE) if split=='train' else load_paths(BASE,split)
    PRICES=Prices(DEFAULT_LUT)


def fit(cell):
    net,u=cell
    bw,rtt=NETWORKS[net]
    rule=RULES[cell]
    PRICES.configure(rule,OVERHEAD)
    def samples():
        for path in DATA:
            for pt in labels(path,rule,PRICES,bw,rtt,visited=False):
                yield features(pt.l,pt.i,pt.m,LIMIT-pt.t,path.draft[pt.t]),pt.gain
    w,n=ridge(samples())
    reg=ValuePolicy(rule.little,w,10+rtt*.12)
    return dict(net=net,users=u,rule=asdict(rule),n=n,model=asdict(reg))


def train(job):
    item,seed=job
    net,u=item['net'],item['users']
    bw,rtt=NETWORKS[net]
    value=ValuePolicy(**item['model'])
    PRICES.configure(RULES[net,u],OVERHEAD)
    def reward(adjust,order):
        policy=replace(value,adjust=adjust)
        plans=[rollout(p,policy).plan for p in DATA]
        cfg=Config(users=u,warmup=48,requests=72,seed=order,batch=16,cloud_kv=24576,
                   wan_mbps=bw,wan_rtt=rtt)
        res=Engine(plans,cfg,PRICES).run()
        return math.log(1000*res.tokens_in_window/(res.stop-res.start))
    params,history=pgpe((0.,)*9,False,reward,seed)
    return dict(net=net,users=u,seed=seed,params=params,history=history)


def validation(job):
    item,runs=job
    net,u=item['net'],item['users']
    rule=RULES[net,u]
    if [r['seed'] for r in runs]!=list(TRAIN_SEEDS) or rule!=Rule(**item['rule']):
        raise ValueError('Unmatched training')
    PRICES.configure(rule,OVERHEAD)
    trials=[]
    for step in STEPS:
        average=tuple(map(fmean,zip(*(r['params'][step-1] for r in runs),strict=True)))
        policy=replace(ValuePolicy(**item['model']),adjust=average)
        reps=[rollout(p,policy) for p in DATA]
        scores=[measure(reps,PRICES,net,u,s,True)['system_tps'] for s in VALID_SEEDS]
        trials.append(dict(step=step,model=asdict(policy),scores=scores))
    return dict(**item,trials=trials,best=max(trials,key=lambda r:fmean(r['scores'])))


def point_table(item):
    net,u=item['net'],item['users']
    if u!=1:
        raise ValueError('No-contention diagnostic only')
    rule=Rule(**item['rule'])
    PRICES.configure(rule,OVERHEAD)
    bw,rtt=NETWORKS[net]
    model=ValuePolicy(**item['model'])
    points=[]
    cfg=Config(users=1,requests=1,wan_mbps=bw,wan_rtt=rtt,batch=16,cloud_kv=24576)
    def direct(path,t,m):
        plan=pack(path,replay_actions(path,rule,(t,m)),'one').plan
        return Engine([plan],cfg,PRICES).run().completed[0].latency
    for path in DATA:
        pts=labels(path,rule,PRICES,bw,rtt)
        for j,pt in enumerate(pts):
            draft=path.draft[pt.t]
            estimate=model.estimate(pt.l,pt.i,pt.m,LIMIT-pt.t,draft)
            checked=j in (0,len(pts)//2,len(pts)-1)
            if checked:
                gain=direct(path,pt.t,pt.m)-direct(path,pt.t,pt.m+1)
                if abs(gain-pt.gain)>1e-6:
                    raise ValueError('Cost mismatch',pt,gain)
            points.append(dict(net=net,users=u,index=path.index,temp=path.temp,**asdict(pt),
                               d=pt.m-pt.i-1,q=draft[pt.m-1][1],gain_ms=pt.gain,
                               prediction_ms=estimate,checked=int(checked)))
    return points


def test(item):
    net,u=item['net'],item['users']
    rule=RULES[net,u]
    rows=[]
    for strategy,policy in [('send',None),('value',ValuePolicy(**item['model'])),
                            ('refined',ValuePolicy(**item['best']['model']))]:
        plans=[replay(p,rule) if policy is None else rollout(p,policy) for p in DATA]
        for fee in ([OVERHEAD] if policy is None else [OVERHEAD,.15]):
            PRICES.configure(rule,fee)
            for s in TEST_SEEDS if fee==OVERHEAD else TEST_SEEDS[:2]:
                rows.append(dict(net=net,strategy=strategy,seed=s,fee=fee,
                                 **measure(plans,PRICES,net,u,s,False)))
    return rows


def check_source(root):
    train=json.loads((root/'train.json').read_bytes())
    if train['meta']!=metadata(OLD,BASE):
        raise ValueError('Changed inputs')
    return train


def locked(root):
    check_source(root)
    config=json.loads((root/'frozen.json').read_bytes())
    if digest(root/'train.json')!=config['source']:
        raise ValueError('Changed training')
    return config['policies']


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('root',type=Path)
    a.add_argument('stage',choices=['train','valid','test'])
    a.add_argument('--jobs',type=int,default=8)
    opt=a.parse_args()
    root=opt.root
    if opt.stage=='train':
        root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(opt.stage,)) as pool:
        if opt.stage=='train':
            fits=list(pool.map(fit,CELLS))
            print('Training counts',[r['n'] for r in fits],flush=True)
            records=list(pool.map(train,[(r,s) for r in fits for s in TRAIN_SEEDS]))
            write(root/'train.json',dict(meta=metadata(OLD,BASE),models=fits,training=records))
            print('Trained',len(records),'runs')
        elif opt.stage=='valid':
            data=check_source(root)
            jobs=[(item,[r for r in data['training'] if (r['net'],r['users'])==(item['net'],item['users'])])
                  for item in data['models']]
            chosen=list(pool.map(validation,jobs))
            write(root/'frozen.json',dict(source=digest(root/'train.json'),policies=chosen))
            print('Frozen',len(chosen))
        else:
            chosen=locked(root)
            selected=[r for r in chosen if r['users']==1]
            points=[pt for group in pool.map(point_table,selected) for pt in group]
            rows=[row for group in pool.map(test,chosen) for row in group]
            to_csv(root/'points.csv',points)
            to_csv(root/'test.csv',rows)
            write(root/'audit.json',{f:digest(root/f) for f in ('train.json','frozen.json','points.csv','test.csv')})
            print('Observed',len(points),'decision states,',sum(r['checked'] for r in points),'DES checks,',len(rows),'full runs')


if __name__=='__main__':
    main()
