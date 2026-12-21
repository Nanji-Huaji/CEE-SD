"""Paired question draws; re-run the whole shared queue for each controller."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import fmean,quantiles

from simulator.headroom import Probe,causal
from simulator.window_rl import Policy,rollout
from simulator.windows import Rule,load_paths,replay
from tools.window_headroom import BASE,CELLS,inputs
from tools.window_resample import cluster_indices
from tools.window_sweep import DEFAULT_LUT,OVERHEAD,Prices,digest,measure,to_csv

ARMS = ('send','probe_both','rl_send','rl_both','end_off')
CONTRASTS = [('rl_send','send'),('rl_both','send'),('rl_send','probe_both'),
             ('rl_both','probe_both'),('rl_both','rl_send'),('rl_both','end_off'),
             ('val_gate','rl_send')]


def init(root,base):
    global DATA,PRICES,RULES,MODELS,RISKS,GATE,TRAINED
    DATA = load_paths(base,'test')
    assert len(DATA)==96 and [r.index for r in DATA[:48]]==[r.index for r in DATA[48:]]
    PRICES = Prices(DEFAULT_LUT)
    RULES = {(v['net'],v['users']):Rule(**v['rule']) for v in inputs(base) if v['policy']=='send'}
    models = json.loads((root/'policies.json').read_bytes())['policies']
    MODELS = {(v['net'],v['users'],v['arm']):v['best'] for v in models}
    GATE = {c:max(('rl_send','rl_both'),key=lambda a:fmean(MODELS[c+(a,)]['scores'])) for c in CELLS}
    RISKS = {(v['net'],v['users']):Probe(**v['chosen']['probe_both'])
             for v in json.loads((root/'selection/frozen.json').read_bytes())['settings']}
    TRAINED = json.loads((root/'training.json').read_bytes())['records']


def paths(cell):
    rule,probe = RULES[cell],RISKS[cell]
    send = Policy(**MODELS[cell+('rl_send',)]['policy'])
    joint = Policy(**MODELS[cell+('rl_both',)]['policy'])
    off = replace(joint,dynamic_end=False)
    return {'send':([replay(p,rule) for p in DATA],False),
            'probe_both':([causal(p,rule,probe) for p in DATA],bool(probe.end_budget)),
            'rl_send':([rollout(p,send) for p in DATA],False),
            'rl_both':([rollout(p,joint) for p in DATA],True),
            'end_off':([rollout(p,off) for p in DATA],False)}


def check(cell):
    net,u = cell
    plans = paths(cell)
    rows = []
    for draw in range(100):
        ids = cluster_indices(draw)
        vals = {}
        for name,(pool,dynamic) in plans.items():
            PRICES.configure(Rule(5,9,float(dynamic),1.),OVERHEAD)
            vals[name] = measure([pool[i] for i in ids],PRICES,net,u,44100+draw,False)['system_tps']
        vals['val_gate'] = vals[GATE[cell]]
        rows.append(dict(net=net,users=u,draw=draw,gate=GATE[cell],**vals))
    extra = []
    for name,(pool,dynamic) in plans.items():
        PRICES.configure(Rule(5,9,float(dynamic),1.),OVERHEAD)
        for j in (0,1):
            sub = pool[48*j:48*(j+1)]
            for seed in (1234,1235):
                extra.append(dict(net=net,users=u,arm=name,train_seed='mean',temp=.8*j,seed=seed,
                                  tps=measure(sub,PRICES,net,u,seed,False)['system_tps']))
    for x in TRAINED:
        if (x['net'],x['users'])!=cell:
            continue
        best = MODELS[cell+(x['arm'],)]
        policy = replace(Policy(**best['policy']),weights=x['params'][best['step']-1])
        PRICES.configure(Rule(5,9,float(policy.dynamic_end),1.),OVERHEAD)
        pool = [rollout(p,policy) for p in DATA]
        for seed in (1234,1235):
            extra.append(dict(net=net,users=u,arm=x['arm'],train_seed=x['seed'],temp='mix',seed=seed,
                              tps=measure(pool,PRICES,net,u,seed,False)['system_tps']))
    return rows,extra


def bounds(rows):
    for cell in [*CELLS,('all',0)]:
        batches = rows if cell[0]=='all' else [r for r in rows if (r['net'],r['users'])==cell]
        for a,b in CONTRASTS:
            by_id = [[] for _ in range(100)]
            for r in batches:
                by_id[r['draw']].append(100*(r[a]/r[b]-1))
            q = quantiles([fmean(v) for v in by_id],n=20,method='inclusive')
            yield dict(net=cell[0],users=cell[1],arm=a,reference=b,p05=q[0],median=q[9],p95=q[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--jobs',type=int,default=4)
    opt = p.parse_args()
    root = opt.root
    if (json.loads((root/'audit.json').read_bytes())['frozen']!=digest(root/'policies.json')
            or json.loads((root/'eval/audit.json').read_bytes())['frozen_sha256']!=digest(root/'selection/frozen.json')
            or json.loads((root/'policies.json').read_bytes())['sha256']!=digest(root/'training.json')):
        raise ValueError('Changed inputs')
    out = root/'audit'
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(root,opt.base)) as pool:
        blocks,other = zip(*pool.map(check,CELLS))
    rows = [x for r in blocks for x in r]
    to_csv(out/'draws.csv',rows)
    to_csv(out/'bounds.csv',list(bounds(rows)))
    to_csv(out/'slices.csv',[x for r in other for x in r])
    print(len(rows),'paired question draws across',len(CELLS),'settings')


if __name__=='__main__':
    main()
