"""Fit disaggregated marginal gains, select cost weights on validation only."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from simulator.send_components import Parts, fit
from simulator.send_value import labels, ValuePolicy
from simulator.window_rl import rollout
from simulator.windows import LIMIT, Rule, load_paths
from tools.send_value import OLD, locked
from tools.window_headroom import BASE, CELLS, inputs
from tools.window_rl import write, load_train, metadata
from tools.window_sweep import DEFAULT_LUT, NETWORKS, OVERHEAD, TEST_SEEDS, VALID_SEEDS, Prices, measure, to_csv, digest

PREV = Path('experiments/exp/send_value_20261217')
SCALES = (1., .8, 1.2, 1.5)


def init(split):
    global DATA, RULES, PRICES, DIRECT
    RULES = {(r['net'],r['users']):Rule(**r['rule']) for r in inputs(BASE) if r['policy']=='send'}
    DATA = load_train(OLD/'train',BASE) if split=='train' else load_paths(BASE,split)
    PRICES = Prices(DEFAULT_LUT)
    DIRECT = {(r['net'],r['users']):ValuePolicy(**r['model']) for r in locked(PREV/'trial')}
    decks.cache_clear()


def train(cell):
    rule = RULES[cell]
    bw,rtt = NETWORKS[cell[0]]
    PRICES.configure(rule,OVERHEAD)
    data = [(pt,p.draft[pt.t]) for p in DATA for pt in labels(p,rule,PRICES,bw,rtt,visited=False)]
    heads = [asdict(fit(data, rule.little, rtt, lex)) for lex in (False,True)]
    return dict(net=cell[0],users=cell[1],rule=asdict(rule),heads=heads,n=len(data),
                extra=sum(pt.extra for pt,_ in data),fewer=sum(pt.rounds_saved for pt,_ in data))


def validation(record):
    net,u = record['net'],record['users']
    PRICES.configure(RULES[net,u],OVERHEAD)
    trials = []
    for head in record['heads']:
        for scale in SCALES:
            model = replace(Parts(**head),cost_scale=scale)
            paths = [rollout(p,model) for p in DATA]
            scores = [measure(paths,PRICES,net,u,s,True)['system_tps'] for s in VALID_SEEDS]
            trials.append(dict(lexical=model.lexical,scale=scale,scores=scores))
    best = max(trials,key=lambda r:fmean(r['scores']))
    return dict(**record,trials=trials,best=best)


def models(item):
    a,b = map(lambda d:Parts(**d),item['heads'])
    selected = item['best']
    return {'parts_raw':a, 'parts_tokens':b,
            'parts':replace(b if selected['lexical'] else a,cost_scale=selected['scale'])}


def observe(cell,policies):
    net,u = cell
    prices = PRICES
    prices.configure(RULES[cell],OVERHEAD)
    pairs = []
    if u == 1:
        for p in DATA:
            for pt in labels(p,RULES[cell],prices,*NETWORKS[net]):
                a = (pt.l,pt.i,pt.m,LIMIT-pt.t,p.draft[pt.t])
                row = dict(net=net,index=p.index,temp=p.temp,t=pt.t,m=pt.m,gain=pt.gain,
                           extra=pt.extra,fewer=pt.rounds_saved,direct=DIRECT[cell].estimate(*a))
                if not 0 <= pt.rounds_saved <= pt.extra <= 1:
                    raise ValueError('Event nesting violated on evaluation')
                for name,model in policies.items():
                    p1,p2,score = model.predict(*a)
                    row[name] = score
                    row[name+'_extra'] = p1
                    row[name+'_fewer'] = p2
                pairs.append(row)
    return pairs


def test(item):
    net,u = cell = item['net'],item['users']
    options = models(item)
    points = observe(cell,options)
    rows = []
    for name,model in options.items():
        paths = [rollout(p,model) for p in DATA]
        for fee,seeds in [(OVERHEAD,TEST_SEEDS)]+([(.15,TEST_SEEDS[:2])] if name=='parts' else []):
            PRICES.configure(RULES[cell],fee)
            for seed in seeds:
                rows.append(dict(net=net,strategy=name,seed=seed,fee=fee,
                                 **measure(paths,PRICES,net,u,seed,False)))
    return rows,points


def init_replay(folder):
    global BEST
    init('test')
    settings = json.loads((folder/'frozen.json').read_bytes())
    if settings['meta']!=metadata(OLD,BASE):
        raise ValueError('Changed data')
    BEST = {(r['net'],r['users']):models(r)['parts'] for r in settings['policies']}


@lru_cache(maxsize=2)
def decks(net,u):
    return [rollout(p,BEST[net,u]) for p in DATA]


def tps(net,u,ids,seed):
    PRICES.configure(RULES[net,u],OVERHEAD)
    paths = decks(net,u)
    return measure([paths[i] for i in ids],PRICES,net,u,seed,False)['system_tps']


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('root',type=Path)
    a.add_argument('--jobs',type=int,default=8)
    opt = a.parse_args()
    root = opt.root
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=('train',)) as pool:
        trained = list(pool.map(train,CELLS))
    print('Fitted',len(trained),'scenarios')
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=('valid',)) as pool:
        selected = list(pool.map(validation,trained))
    frozen = root/'frozen.json'
    write(frozen,dict(meta=metadata(OLD,BASE),policies=selected))
    sha = digest(frozen)
    print('Locked',sha)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=('test',)) as pool:
        results = list(pool.map(test,json.loads(frozen.read_bytes())['policies']))
    if digest(frozen)!=sha:
        raise ValueError('Modified after freezing')
    rows = [r for batch,_ in results for r in batch]
    points = [p for _,group in results for p in group]
    to_csv(root/'test.csv',rows)
    to_csv(root/'points.csv',points)
    write(root/'audit.json',{p:digest(root/p) for p in ('test.csv','points.csv','frozen.json')})
    print(len(rows),'test runs;',len(points),'paired positions')


if __name__=='__main__':
    main()
