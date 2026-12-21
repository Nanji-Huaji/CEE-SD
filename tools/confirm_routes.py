"""Locked E/F comparison on disjoint prompts. Standard library; run from repo root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random

from simulator.engine import Config, Engine
from simulator.experiment import summarize
from simulator.protocol import Packet
from simulator.send_pressure import prepare
from simulator.send_shortcut import single
from simulator.send_value import ridge
from simulator.window_rl import Policy, rollout
from simulator.windows import load_paths
from tools.send_reference import sources
from tools.window_headroom import BASE, CELLS
from tools.window_rl import write
from tools.window_sweep import (DEFAULT_LUT, OVERHEAD, NETWORKS, TEST_SEEDS, VALID_SEEDS,
                                Prices, SLO, digest, manifest, measure, to_csv)

ROOT = Path('experiments/exp/confirm_routes_20261218')
PREV = ROOT.parent/'marginal_routes_20261218/shortcut/frozen.json'
PREV_SHA = 'daa7a2587f11828bab7422b13565b38e21e5e8316f33b6d29a604e0246939393'
PANEL_SHA = '6ce49d4e8241a057db49cf32fda483e3467aca652b6f496045f16f3f2e7d215a'
ORIGINAL = {('r10',1):.15, ('r10',8):.55, ('r50',1):.7, ('slow',1):.55}
SCALES = (.75,1.,1.25)
DRAWS = 80
METRICS = ('system_tps','p95_ttft_ms','p95_latency_ms')


def get(p):
    return json.loads(p.read_bytes())


def parameters():
    old = sources()
    data = get(PREV)
    if digest(PREV)!=PREV_SHA or old['inputs_sha256']!=data['sources']:
        raise ValueError('Original policies or prices changed')
    picks = {(r['net'],r['users']):r['picks'] for r in data['policies']}
    if {c:v['route']['threshold'] for c,v in picks.items() if v['route']['arm']=='F'}!=ORIGINAL:
        raise ValueError('Route mismatch')
    settings = []
    for r in old['settings']:
        c = r['net'],r['users']
        arm = picks[c]['F_risk']
        if arm['cap']!=10 or picks[c]['route']!=picks[c]['F_risk' if c in ORIGINAL else 'anchor']:
            raise ValueError('Unknown path')
        settings.append(dict(net=c[0],users=c[1],rl=r['rl_send']['policy'],
                             threshold=arm['threshold'],validation=r['rl_send']['scores']))
    return dict(settings=settings,history=old['inputs_sha256'],previous=PREV_SHA,
                protocol=digest(ROOT/'ops/design.md'),panel=PANEL_SHA,scales=list(SCALES),
                draws=DRAWS,fee=OVERHEAD,seeds=list(TEST_SEEDS),warmup=128,measured=384)


def guard(e,ff):
    if len(e)!=2 or len(ff)!=2:
        raise ValueError('Two paired validation orders required')
    return all(b['system_tps']>1.01*a['system_tps'] and all(b[k]<=1.02*a[k] for k in METRICS[1:])
               for a,b in zip(e,ff,strict=True))


def features(prompt_len,temp):
    return (1.,float(temp>0),(prompt_len-350)/50)


def sample(draw,n=64):
    rng = random.Random(861800+draw)
    ids = [rng.randrange(n) for _ in range(n)]
    return ids+[i+n for i in ids]


def verify_data(data):
    fresh = get(data/'requests.json')
    meta = get(data/'panel.json')
    audit = get(data/'audit.json')
    if (digest(data/'requests.json')!=PANEL_SHA or meta['requests']!=PANEL_SHA
            or audit['inputs']!=digest(data/'inputs.json') or audit['sampled']!=digest(data/'target.jsonl')
            or len(audit['checks'])!=16 or any(row['mismatches'] for row in audit['checks'])):
        raise ValueError('Unexpected source or AR conditional audit failure')
    old = get(BASE/'inputs.json')+get(ROOT.parent/'rl_headroom_20261217/train/inputs.json')
    if [r['prompt_id'] for r in old]!=meta['previous'] or len(fresh)!=64:
        raise ValueError('Missing split provenance')
    for a,b in zip(fresh,get(data/'inputs.json'),strict=True):
        if (a!={k:b[k] for k in a} or a['index'] in meta['excluded']
                or a['prompt_id'] in meta['previous'] or not 256<=len(a['prompt'])<=432):
            raise ValueError('Prompt changed or pre-exposed')
    paths = load_paths(data,'test')
    if len(paths)!=128 or [p.index for p in paths[:64]]!=[p.index for p in paths[64:]]:
        raise ValueError('Incomplete pair')
    return dict(files=manifest(data),tokens=sum(len(p.target) for p in paths),
                n=len(paths),requests=digest(data/'requests.json'),audit=digest(data/'audit.json'),
                metadata=digest(data/'panel.json'))


def init(root,split,params):
    global DATA, PRICES, SETTINGS
    DATA = load_paths(root,split)
    PRICES = Prices(DEFAULT_LUT)
    PRICES.edge_extra = OVERHEAD
    SETTINGS = {(r['net'],r['users']):r for r in params['settings']}
    decks.cache_clear()


@lru_cache(maxsize=6)
def decks(cell,arm):
    s = SETTINGS[cell]
    if arm=='E':
        return [rollout(p,Policy(**s['rl'])) for p in DATA]
    if arm=='E0':
        return [prepare(p,Policy(**s['rl'])).early for p in DATA]
    if arm not in ('F','FF'):
        raise ValueError(arm)
    runs = [single(p,'F',10,s['threshold'],send_first=arm=='FF') for p in DATA]
    if arm=='FF':
        for r,p in zip(runs,DATA,strict=True):
            first_up = next(op for op in r.plan.steps if isinstance(op,Packet) and op.link=='wan_up')
            if first_up.size!=p.prompt_len*8+(8 if p.temp else 0)+8 or r.plan.tokens!=len(p.target):
                raise ValueError('Not exactly one candidate')
    return runs


def price(scale):
    PRICES.end_ms = PRICES.base_end*scale
    return PRICES


def config(cell,seed,**kw):
    bw,rtt = NETWORKS[cell[0]]
    return Config(users=cell[1],wan_mbps=bw,wan_rtt=rtt,batch=16,cloud_kv=24576,seed=seed,**kw)


def isolated(cell,scale):
    if cell[1]!=1:
        raise ValueError('No queue assumption requires a single user')
    cfg = config(cell,0,requests=1)
    rows = []
    for idx,(p,e,ff) in enumerate(zip(DATA,decks(cell,'E'),decks(cell,'FF'),strict=True)):
        r = dict(net=cell[0],scale=scale,position=idx,index=p.index,temp=p.temp,prompt_len=p.prompt_len,tokens=len(p.target))
        for name,item in [('E',e),('FF',ff)]:
            req, = Engine([item.plan],cfg,price(scale)).run().completed
            if req.delivered!=len(p.target) or req.edge_wait or req.cloud_wait or req.link_wait:
                raise ValueError('Invalid isolated run')
            r[name] = req.latency
            r[name+'_ttft'] = req.first-req.arrival
        rows.append(r)
    return rows


def validate(cell):
    rows = []
    for scale in SCALES:
        scores = {}
        for arm in ('E','FF'):
            runs = [measure(decks(cell,arm),price(scale),*cell,seed,True) for seed in VALID_SEEDS]
            scores[arm] = [{k:r[k] for k in METRICS} for r in runs]
        if scale==1. and [r['system_tps'] for r in scores['E']]!=SETTINGS[cell]['validation']:
            raise ValueError('Original RL validation mismatch')
        context = None
        if cell[1]==1:
            w,n = ridge(((features(r['prompt_len'],r['temp']),r['E']-r['FF']) for r in isolated(cell,scale)),penalty=.1)
            if n!=24:
                raise ValueError('Context fit needs the 12 old prompts only')
            context = list(w)
        rows.append(dict(net=cell[0],users=cell[1],scale=scale,ff=guard(scores['E'],scores['FF']),
                         context=context,scores=scores))
    return rows


def simulate(cell,arm,scale,ids,seed):
    bank = decks(cell,arm)
    cfg = config(cell,seed,warmup=128,requests=384)
    res = Engine([bank[i].plan for i in ids],cfg,price(scale)).run()
    stats,_ = summarize(res,cfg,SLO)
    info = {id(r.plan):r for r in bank}
    rounds = 0
    for req in res.completed:
        r = info[id(req.plan)]
        prompt = (req.plan.reserve-144)*8+(8 if req.plan.temp else 0)
        if req.wan_bytes!=prompt+8*r.sent+12*r.rounds:
            raise ValueError('Packet mismatch')
        rounds += r.rounds
    stats.update(rounds128=128*rounds/stats['completed_tokens'])
    return stats


def evaluate(cell):
    rows,details = [],[]
    arms = ('E','FF','F','E0') if cell in ORIGINAL else ('E','FF','E0')
    groups = {'all':range(128)}
    if cell in ORIGINAL:
        groups.update(greedy=range(64),sampled=range(64,128))
    independent = {}
    for scale in SCALES:
        if cell[1]==1:
            details.extend(isolated(cell,scale))
        for group,ids in groups.items():
            for arm in arms:
                for seed in TEST_SEEDS:
                    # F never touches the private device; reuse exact same observation.
                    key = (group,arm,seed)
                    if key not in independent:
                        stats = simulate(cell,arm,scale,ids,seed)
                        if arm.startswith('F'):
                            independent[key] = stats
                    else:
                        stats = independent[key]
                    rows.append(dict(net=cell[0],scale=scale,arm=arm,group=group,seed=seed,**stats))
    return rows,details


def boot(job):
    cell,first,scales = job
    rows = []
    arms = ('E','FF','F','E0') if cell in ORIGINAL else ('E','FF')
    for draw in range(first,first+5):
        ids = sample(draw)
        shared = {}
        for scale in scales:
            for arm in arms:
                if arm not in shared:
                    stats = simulate(cell,arm,scale,ids,53100+draw)
                    if arm.startswith('F'):
                        shared[arm] = stats
                else:
                    stats = shared[arm]
                rows.append(dict(net=cell[0],users=cell[1],scale=scale,draw=draw,arm=arm,
                                 **{k:stats[k] for k in METRICS}))
    return rows


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=['freeze','test'])
    a.add_argument('out',type=Path)
    a.add_argument('--data',type=Path,default=ROOT/'fresh')
    a.add_argument('--jobs',type=int,default=8)
    opt = a.parse_args()
    root = opt.out
    params = parameters()
    frozen = root/'frozen.json'
    if opt.stage=='freeze':
        root.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(BASE,'valid',params)) as pool:
            choices = [r for block in pool.map(validate,CELLS) for r in block]
        write(frozen,dict(params=params,choices=choices))
        print('Frozen',digest(frozen),[(r['net'],r['users'],r['scale']) for r in choices if r['ff']])
        return
    sha = digest(frozen)
    record = get(frozen)
    if (sha!='a9843c74446ab83a9d1b51e00a51bd7d6df78f0fae7506c93106a262a901a482'
            or record['params']!=params):
        raise ValueError('Changed plan after validation')
    checks = verify_data(opt.data)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(opt.data,'test',params)) as pool:
        results = list(pool.map(evaluate,CELLS))
        rows = [r for block,_ in results for r in block]
        singles = [r for _,block in results for r in block]
        to_csv(root/'test.csv',rows)
        to_csv(root/'single.csv',singles)
        print('New panel:',checks['n'],checks['tokens'],'test rows:',len(rows),'individual pairs:',len(singles))
        jobs = []
        for c in CELLS:
            scales = [r['scale'] for r in record['choices'] if (r['net'],r['users'])==c and (r['ff'] or c in ORIGINAL)]
            if scales:
                jobs.extend((c,j,scales) for j in range(0,DRAWS,5))
        draws = [r for group in pool.map(boot,jobs) for r in group]
        to_csv(root/'bootstrap.csv',draws)
    if digest(frozen)!=sha or verify_data(opt.data)!=checks:
        raise ValueError('Changed frozen parameters or input data')
    write(root/'audit.json',dict(frozen=sha,inputs=checks,outputs={f:digest(root/f) for f in ('test.csv','single.csv','bootstrap.csv')}))
    print('Paired draw rows:',len(draws))


if __name__=='__main__':
    main()
