"""Choose a proposer tier per serving scenario; no mid-request path changes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from simulator.send_shortcut import single
from simulator.window_rl import Policy, rollout
from simulator.windows import Rule, load_paths
from tools.send_reference import sources
from tools.window_headroom import BASE, CELLS
from tools.window_rl import write
from tools.window_sweep import (DEFAULT_LUT, OVERHEAD, TEST_SEEDS, VALID_SEEDS,
                                Prices, measure, to_csv, digest)

BUDGETS = (.05,.15,.25,.4,.55,.7,.85,1.,1.25,1.6,2.,3.)
MARGIN = .01


def choose(trials, margin=MARGIN):
    anchor, = [r for r in trials if r['arm']=='E']
    picks = {'anchor':anchor}
    for arm in ('C','F'):
        for active in (False,True):
            subset = [r for r in trials if r['arm']==arm and (r['threshold'] is not None)==active]
            picks[arm+('_risk' if active else '_fixed')] = max(subset,key=lambda x:fmean(x['scores']))
    # Switch only if BOTH validation orders improve by more than one percent.
    # Restrict the main router to risk policies so fixed vs dynamic is controlled.
    for key,style in [('route','risk'),('route_static','fixed')]:
        choices = [anchor]
        for arm in ('C','F'):
            alt = picks[arm+'_'+style]
            if all(a > b*(1+margin) for a,b in zip(alt['scores'],anchor['scores'],strict=True)):
                choices.append(alt)
        picks[key] = max(choices,key=lambda x:fmean(x['scores']))
    return picks


def init(split):
    global PATHS, PRICES, SETTINGS
    PATHS = load_paths(BASE,split)
    PRICES = Prices(DEFAULT_LUT)
    SETTINGS = {(r['net'],r['users']):r for r in sources()['settings']}
    cached.cache_clear()


def deck(cell,trial):
    arm = trial['arm']
    if arm=='E':
        pi = Policy(**SETTINGS[cell]['rl_send']['policy'])
        return [rollout(p,pi) for p in PATHS]
    return [single(p,arm,trial['cap'],trial['threshold']) for p in PATHS]


def configure(trial,fee):
    # C performs the stopping check on the end; F and E only on the edge.
    active = trial['arm']=='E' or trial['threshold'] is not None
    end = trial['arm']=='C'
    PRICES.configure(Rule(1,9,float(end),float(not end)),fee if active else 0.)
    return fee if active else 0.


def validate(cell):
    net,u = cell
    trials = [dict(arm='E',cap=SETTINGS[cell]['cap'],threshold=None)]
    for arm,bound in [('C',5),('F',10)]:
        trials.extend(dict(arm=arm,cap=m,threshold=None) for m in range(1,bound+1))
        trials.extend(dict(arm=arm,cap=bound,threshold=t) for t in BUDGETS)
    for trial in trials:
        configure(trial,OVERHEAD)
        paths = deck(cell,trial)
        trial['scores'] = [measure(paths,PRICES,net,u,s,True)['system_tps'] for s in VALID_SEEDS]
    if trials[0]['scores'] != SETTINGS[cell]['rl_send']['scores']:
        raise ValueError('Original RL validation scores changed')
    return dict(net=net,users=u,trials=trials,picks=choose(trials))


def test(record):
    cell = record['net'],record['users']
    rows = []
    for name,trial in record['picks'].items():
        paths = deck(cell,trial)
        fees = [OVERHEAD]+([.15] if name=='route' else [])
        for fee in fees:
            paid = configure(trial,fee)
            for s in TEST_SEEDS if fee==OVERHEAD else TEST_SEEDS[:2]:
                metrics = measure(paths,PRICES,*cell,s,False)
                rows.append(dict(net=cell[0],strategy=name,arm=trial['arm'],cap=trial['cap'],
                                 threshold=trial['threshold'],seed=s,fee=paid,**metrics))
    return rows


def init_replay(folder):
    global PICKS
    init('test')
    frozen = json.loads((folder/'frozen.json').read_bytes())
    if frozen['sources'] != sources()['inputs_sha256']:
        raise ValueError('Replaying under changed inputs')
    PICKS = {(r['net'],r['users']):r['picks'] for r in frozen['policies']}


@lru_cache(maxsize=6)
def cached(net,u,option):
    return deck((net,u),PICKS[net,u][option])


def evaluate(net,u,option,ids,seed,fee=OVERHEAD,end_scale=1.):
    configure(PICKS[net,u][option],fee)
    PRICES.end_ms += PRICES.base_end*(end_scale-1.)
    paths = cached(net,u,option)
    return measure([paths[i] for i in ids],PRICES,net,u,seed,False)


def tps(net,u,ids,seed):
    return evaluate(net,u,'route',ids,seed)['system_tps']


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('root',type=Path)
    a.add_argument('--jobs',type=int,default=8)
    opt = a.parse_args()
    root = opt.root
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=('valid',)) as pool:
        selected = list(pool.map(validate,CELLS))
    file = root/'frozen.json'
    write(file,dict(margin=MARGIN,sources=sources()['inputs_sha256'],policies=selected))
    sha = digest(file)
    print('Locked paths',[(r['net'],r['users'],r['picks']['route']['arm']) for r in selected],sha)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=('test',)) as pool:
        rows = [r for block in pool.map(test,json.loads(file.read_bytes())['policies']) for r in block]
    if digest(file)!=sha:
        raise ValueError('Modified after freezing')
    to_csv(root/'test.csv',rows)
    write(root/'audit.json',{p:digest(root/p) for p in ('test.csv','frozen.json')})
    print(len(rows),'test replays')


if __name__=='__main__':
    main()
