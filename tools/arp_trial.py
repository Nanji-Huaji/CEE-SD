"""Feature-controlled PGPE comparisons. Collect, train, select, test are separate."""
import argparse
import json
import math
import struct
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from simulator.arp_windows import HEAD,controller,paths
from simulator.engine import Config,Engine
from simulator.experiment import summarize
from simulator.window_rl import pgpe,rollout
from simulator.windows import Rule
from tools.window_headroom import BASE,CELLS,inputs
from tools.window_rl import TRAIN_SEEDS,STEPS,write
from tools.window_sweep import (DEFAULT_LUT,NETWORKS,OVERHEAD,TEST_SEEDS,VALID_SEEDS,
                                Prices,digest,measure,to_csv)

ARMS=('send','both')
EXTRA={'swap':(), 'dual':(.5,0.,.5), 'queue':(.5,0.,.5,0.,0.)}


def init(root,split):
    global DATA,CAPS,PRICES
    CAPS={(r['net'],r['users']):r['rule']['little'] for r in inputs(BASE) if r['policy']=='send'}
    DATA=paths(root,split)
    PRICES=Prices(DEFAULT_LUT)


def config(net,u,seed,split):
    bw,rtt=NETWORKS[net]
    return Config(users=u,warmup=48 if split=='train' else 96,
                  requests={'train':72,'valid':144,'test':288}[split],
                  seed=seed,batch=16,cloud_kv=24576,wan_mbps=bw,wan_rtt=rtt)


def live(data,policy,cfg,prices,feedback_bytes=4):
    from simulator.arp_live import simulate
    def feedback(rem,little,draft,prev,edge,cloud):
        # A 4-byte float is piggybacked on the preceding WAN reply.
        cloud=struct.unpack('<f',struct.pack('<f',cloud))[0] if feedback_bytes else 0.
        return policy.act(rem,little,draft,prev,edge,cloud)
    return simulate(data,cfg,prices,feedback,feedback_bytes=feedback_bytes)


def train(job):
    family,net,u,arm,seed=job
    joint=arm=='both'
    cap=CAPS[net,u]
    rtt=NETWORKS[net][1]
    initial=(.55 if rtt<=10 else 1.3 if rtt>=150 else .8,0.,0.,0.,0.,
             (.1,.48,.78,.95,1.1)[cap-1],0.,-.4,0.)+EXTRA[family]
    PRICES.configure(Rule(5,9,float(joint),1.),OVERHEAD)
    def reward(coeff,order):
        policy=controller(cap,coeff,joint)
        cfg=config(net,u,order,'train')
        if family=='queue':
            result,_=live(DATA,policy,cfg,PRICES)
        else:
            result=Engine([rollout(p,policy).plan for p in DATA],cfg,PRICES).run()
        return math.log(1000*result.tokens_in_window/(result.stop-result.start))
    params,history=pgpe(initial,joint,reward,seed,extra_end=(11,) if family!='swap' else ())
    return dict(net=net,users=u,arm=arm,seed=seed,cap=cap,initial=initial,params=params,history=history)


def online_measure(data,policy,cfg,prices):
    result,stats=live(data,policy,cfg,prices)
    m,_=summarize(result,cfg,10000.)
    rounds=stats['rounds']
    wan=sum(req.wan_bytes for req in result.completed)
    prompts=sum(8*(r.plan.reserve-144)+8*bool(r.plan.temp) for r in result.completed)
    if wan!=prompts+stats['sent']*8+16*rounds:
        raise ValueError('Queue feedback byte count differs')
    per128=128/m['completed_tokens']
    m.update(rounds128=rounds*per128,wan_bytes128=wan*per128,mean_l=stats['little']/rounds,
             mean_d=stats['tail']/rounds,mean_sent=stats['sent']/rounds,
             immediate=stats['immediate']/rounds,mean_inner=stats['inner']/rounds)
    return m


def evaluate(net,u,family,arm,policy,split,seeds,fee=OVERHEAD):
    dynamic=len(policy.weights)==14
    PRICES.configure(Rule(5,9,float(policy.dynamic_end),1.),fee)
    if not dynamic:
        plans=[rollout(p,policy) for p in DATA]
    rows=[]
    for seed in seeds:
        if dynamic:
            m=online_measure(DATA,policy,config(net,u,seed,split),PRICES)
        else:
            m=measure(plans,PRICES,net,u,seed,split=='valid')
        rows.append(dict(net=net,strategy=family+'_'+arm,seed=seed,fee=fee,**m))
    return rows


def select(job):
    family,net,u,arm,group=job
    if ([x['seed'] for x in group]!=list(TRAIN_SEEDS) or any(x['cap']!=CAPS[net,u] for x in group)):
        raise ValueError('Missing training seed or cap changed')
    trials=[]
    for step in STEPS:
        coeff=tuple(map(fmean,zip(*(r['params'][step-1] for r in group),strict=True)))
        policy=controller(CAPS[net,u],coeff,arm=='both')
        val=evaluate(net,u,family,arm,policy,'valid',VALID_SEEDS)
        trials.append(dict(step=step,weights=coeff,scores=[r['system_tps'] for r in val]))
    best=max(trials,key=lambda x:fmean(x['scores']))
    return dict(family=family,net=net,users=u,arm=arm,cap=CAPS[net,u],trials=trials,best=best)


def chosen(item):
    return controller(item['cap'],item['best']['weights'],item['arm']=='both')


def test(item):
    family,net,u,arm=(item[k] for k in ('family','net','users','arm'))
    policy=chosen(item)
    def run(ctrl,tag,fee=OVERHEAD):
        seeds=TEST_SEEDS if fee==OVERHEAD else TEST_SEEDS[:2]
        return evaluate(net,u,family,tag,ctrl,'test',seeds,fee)
    rows=run(policy,arm)
    if policy.dynamic_end:
        rows+=run(replace(policy,dynamic_end=False),'end_off')
    if family=='queue':
        # Remove both load signals and their wire overhead; other weights fixed.
        rows+=run(replace(policy,weights=policy.weights[:12]),arm+'_no_load')
    if family=='dual':
        w=list(policy.weights)
        w[9:12]=[0.]*3
        rows+=run(replace(policy,weights=tuple(w)),arm+'_no_arp')
    for fee in (.10,.15,.50):
        rows+=run(policy,arm,fee)
    return rows


def provenance(root,parts):
    return {p:digest(root/'paths'/p/'receipt.json') for p in parts}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('family',choices=list(EXTRA))
    parser.add_argument('stage',choices=['train','valid','test'])
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    root,family,stage=args.root,args.family,args.stage
    dest=root/family
    meta=dict(train=provenance(root,['train']),head=digest(HEAD),old=digest(BASE/'validation/frozen.json'),
              lut=digest(DEFAULT_LUT),family=family,fee=OVERHEAD,seeds=list(TRAIN_SEEDS))
    inputs(BASE)
    if stage=='train':
        dest.mkdir(parents=True,exist_ok=False)
    trained,frozen=dest/'training.json',dest/'policies.json'
    jobs=[(family,n,u,a) for n,u in CELLS for a in ARMS]
    if stage!='train':
        shards=provenance(root,['greedy','sampled'])
        run=json.loads(trained.read_bytes())
        if run['meta']!=meta:
            raise ValueError('Changed training inputs')
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(root,stage)) as pool:
        if stage=='train':
            records=[]
            for i,record in enumerate(pool.map(train,[(*j,s) for j in jobs for s in TRAIN_SEEDS]),1):
                records.append(record)
                if i%16==0:
                    print(family,'trained',i,'of',len(jobs)*len(TRAIN_SEEDS),flush=True)
            write(trained,dict(meta=meta,records=records))
        elif stage=='valid':
            grouped=[(*job,[x for x in run['records'] if (x['net'],x['users'],x['arm'])==job[1:]]) for job in jobs]
            data=list(pool.map(select,grouped))
            write(frozen,dict(meta=meta,shards=shards,training=digest(trained),policies=data))
            print('Frozen',family,len(data))
        else:
            data=json.loads(frozen.read_bytes())
            if (data['shards']!=shards or data['meta']!=meta or data['training']!=digest(trained)
                    or [(r['family'],r['net'],r['users'],r['arm']) for r in data['policies']]!=jobs):
                raise ValueError('Selection mismatch')
            rows=[r for block in pool.map(test,data['policies']) for r in block]
            to_csv(dest/'test.csv',rows)
            write(dest/'audit.json',dict(frozen=digest(frozen),table=digest(dest/'test.csv'),runs=len(rows)))
            print('Evaluated',family,len(rows))


if __name__=='__main__':
    main()
