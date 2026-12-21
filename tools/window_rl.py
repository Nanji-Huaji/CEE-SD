"""PGPE window pilot: separate train, validation and locked evaluation commands."""
import argparse
import hashlib
import json
import math
import struct
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
from statistics import fmean

from simulator.engine import Config, Engine
from simulator.window_rl import Policy,pgpe,rollout
from simulator.windows import Paths, Rule, _expand, load_paths, EOS, LIMIT
from tools.window_headroom import BASE, CELLS, inputs
from tools.window_sweep import (DEFAULT_LUT, NETWORKS, OVERHEAD, TEST_SEEDS, VALID_SEEDS,
                                Prices, digest, measure, to_csv)

TRAIN_SEEDS = (141,142,143)
STEPS = (2,4,6,8)
ARMS = ('rl_send','rl_both')


def load_train(root,base):
    held = {r['prompt_id'] for r in json.loads((base/'inputs.json').read_bytes())}
    xs = json.loads((root/'inputs.json').read_bytes())
    manifest = {r['prompt_id']:r for r in xs}
    if len(xs)!=24 or len(manifest)!=24 or held.intersection(manifest):
        raise ValueError('Expected 24 new, disjoint training prompts')
    data = []
    def records(name):
        return map(json.loads,(root/'greedy'/f'{name}.jsonl').read_text().splitlines())
    for a,b in zip(records('little'),records('draft'),strict=True):
        r = manifest.pop(a['prompt_id'])
        y = r['greedy']
        n = len(r['prompt'])
        pid = hashlib.sha256(struct.pack(f'<{n}q',*r['prompt'])).hexdigest()
        if (r['split']!='train' or pid!=r['prompt_id'] or not 0<len(y)<=LIMIT or EOS in y[:-1]
                or (len(y)<LIMIT and y[-1]!=EOS)
                or any((v['prompt_id'],v['index'],v['prompt_len'],v['temp'],v['split'],v['target'])
                       != (pid,r['index'],n,0.,'train',y) for v in (a,b))):
            raise ValueError('Invalid training trajectory')
        data.append(Paths(r['index'],n,0.,tuple(y),_expand(a,5),_expand(b,15)))
    if manifest or len(set(p.index for p in data))!=24:
        raise ValueError('Incomplete training set')
    return data


def init(root,base,split):
    global DATA,PRICES,CAPS
    PRICES = Prices(DEFAULT_LUT)
    CAPS = {(r['net'],r['users']):r['rule']['little'] for r in inputs(base) if r['policy']=='send'}
    DATA = load_train(root/'train',base) if split=='train' else load_paths(base,split)


def train(job):
    net,u,arm,seed = job
    bw,rtt = NETWORKS[net]
    joint = arm=='rl_both'
    cap = CAPS[net,u]
    # Start with a short end window under light load. The PGPE perturbations
    # always span all four end parameters for the joint policy.
    initial = (.55 if rtt<=10 else 1.3 if rtt>=150 else .8, 0.,0.,0.,0.,
               (.1,.48,.78,.95,1.1)[cap-1],0.,-.4,0.)
    PRICES.configure(Rule(5,9,float(joint),1.),OVERHEAD)
    def reward(weights,order):
        policy = Policy(cap,weights,joint)
        plans = [rollout(path,policy).plan for path in DATA]
        cfg = Config(users=u,warmup=48,requests=72,seed=order,batch=16,cloud_kv=24576,
                     wan_mbps=bw,wan_rtt=rtt)
        result = Engine(plans,cfg,PRICES).run()
        return math.log(1000*result.tokens_in_window/(result.stop-result.start))
    params,history = pgpe(initial,joint,reward,seed)
    return dict(net=net,users=u,arm=arm,seed=seed,initial=initial,params=params,history=history)


def evaluate(net,u,name,policy,seeds,valid,fee=OVERHEAD):
    paths = [rollout(x,policy) for x in DATA]
    PRICES.configure(Rule(5,9,float(policy.dynamic_end),1.),fee)
    return [dict(net=net,strategy=name,seed=s,fee=fee,
                 **measure(paths,PRICES,net,u,s,valid)) for s in seeds]


def validate(job):
    net,u,arm,trained = job
    if [r['seed'] for r in trained]!=list(TRAIN_SEEDS):
        raise ValueError('Missing training seed')
    trials = []
    for step in STEPS:
        coeff = tuple(map(fmean,zip(*(r['params'][step-1] for r in trained),strict=True)))
        policy = Policy(CAPS[net,u],coeff,arm=='rl_both')
        scores = [r['system_tps'] for r in evaluate(net,u,arm,policy,VALID_SEEDS,True)]
        trials.append(dict(step=step,policy=asdict(policy),scores=scores))
    best = max(trials,key=lambda t:fmean(t['scores']))
    return dict(net=net,users=u,arm=arm,trials=trials,best=best)


def test(entry):
    net,u,arm = entry['net'],entry['users'],entry['arm']
    policy = Policy(**entry['best']['policy'])
    rows = evaluate(net,u,arm,policy,TEST_SEEDS,False)
    if policy.dynamic_end:
        # Same learned edge weights but pin Little to the previous send-only cap.
        rows += evaluate(net,u,'end_off',replace(policy,dynamic_end=False),TEST_SEEDS,False)
    for cost in (.15,.5):
        rows += evaluate(net,u,arm,policy,TEST_SEEDS[:2],False,cost)
    return rows


def write(dest,record):
    with dest.open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False)


def metadata(root,base):
    return dict(train={name:digest(root/'train'/name) for name in
                       ('inputs.json','greedy/little.jsonl','greedy/draft.jsonl')},
                base=digest(base/'validation/frozen.json'),lut=digest(DEFAULT_LUT),
                seeds=list(TRAIN_SEEDS),overhead=OVERHEAD)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=['train','valid','test'])
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--jobs',type=int,default=4)
    opt = p.parse_args()
    root = opt.root
    meta = metadata(root,opt.base)
    trained,frozen = root/'training.json',root/'policies.json'
    inputs(opt.base)
    arms = [(n,u,a) for n,u in CELLS for a in ARMS]
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(root,opt.base,opt.stage)) as pool:
        if opt.stage=='train':
            jobs = [(*x,s) for x in arms for s in TRAIN_SEEDS]
            records = []
            for i,row in enumerate(pool.map(train,jobs),1):
                records.append(row)
                if i%12==0:
                    print('Trained',i,'/',len(jobs),flush=True)
            write(trained,dict(meta=meta,records=records))
        elif opt.stage=='valid':
            data = json.loads(trained.read_bytes())
            if data['meta']!=meta:
                raise ValueError('Training manifest changed')
            jobs = [(*x,[r for r in data['records'] if (r['net'],r['users'],r['arm'])==x]) for x in arms]
            results = list(pool.map(validate,jobs))
            write(frozen,dict(meta=meta,sha256=digest(trained),policies=results))
            print('Frozen',len(results),'policies')
        else:
            data = json.loads(frozen.read_bytes())
            if data['meta']!=meta or data['sha256']!=digest(trained):
                raise ValueError('Manifest changed after validation')
            if [(v['net'],v['users'],v['arm']) for v in data['policies']]!=arms:
                raise ValueError('Missing policy')
            rows = [r for block in pool.map(test,data['policies']) for r in block]
            to_csv(root/'rl.csv',rows)
            write(root/'audit.json',dict(frozen=digest(frozen),runs=len(rows),csv=digest(root/'rl.csv')))
            print('Evaluated',len(rows),'episodes')


if __name__=='__main__':
    main()
