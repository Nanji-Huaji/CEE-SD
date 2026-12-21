"""Frozen old-validation scheduling values, paired concurrent replays, and stress tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import random
from statistics import fmean

from simulator.engine import Config, Engine
from simulator.experiment import _p95
from simulator.little_race import LittleRace
from simulator.send_shortcut import single
from simulator.window_rl import Policy, rollout
from simulator.windows import load_paths
from tools.ce_arch_cost import COST
from tools.little_values import estimate
from tools.window_sweep import DEFAULT_LUT, NETWORKS, OVERHEAD, TEST_SEEDS, Prices, digest, manifest, to_csv

EXP = Path('experiments/exp')
ROOT = EXP/'little_race_20261218'
OLD = EXP/'confirm_routes_20261218'
BASE = EXP/'adaptive_windows_20261217'
PREV = OLD/'results/frozen.json'
FRESH = OLD/'fresh'
SCALES = (.75,1.,1.25)
CELLS = [(net,u) for net in NETWORKS for u in (1,8,32,64)]
MAIN = ('E','FF','async','full','cancel','take','value')
EXTRA = ('take-fixed','cancel-cap','take-cap','value-cap','full-kv','cancel-kv','take-kv','value-kv')
DRAWS = 32
METRICS = ('system_tps','p95_ttft_ms','p95_latency_ms')


def get(path):
    return json.loads(path.read_bytes())


def put(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def config(net,users,seed):
    mbps,rtt = NETWORKS[net]
    return Config(users=users,seed=seed,wan_mbps=mbps,wan_rtt=rtt,batch=16,
                  cloud_kv=24576,warmup=128,requests=384)


def prices():
    p = Prices(DEFAULT_LUT)
    p.edge_extra = OVERHEAD
    return p


def freeze(out):
    if digest(PREV)!='a9843c74446ab83a9d1b51e00a51bd7d6df78f0fae7506c93106a262a901a482':
        raise ValueError('Original route/threshold changed')
    old = get(PREV)
    validation = BASE/'validation/frozen.json'
    for f in (COST,DEFAULT_LUT,validation):
        if digest(f)!=old['params']['history'][str(f)]:
            raise ValueError('Cost input changed')
    records = load_paths(BASE,'valid')
    if len(records)!=24 or get(validation)['path_sha256']!=manifest(BASE):
        raise ValueError('Use only the old 12 calibration questions')
    p = prices()
    rows = []
    for s in old['params']['settings']:
        net,u = s['net'],s['users']
        cfg = config(net,u,0)
        values = estimate(records,Policy(**s['rl']),s['threshold'],cfg,p)
        choices = {str(r['scale']):('FF' if r['ff'] else 'E') for r in old['choices']
                   if (r['net'],r['users'])==(net,u)}
        rows.append(dict(**s,values=values,choices=choices))
    return dict(rows=rows,baseline=digest(PREV),old_data=manifest(BASE),draws=DRAWS,
                seeds=TEST_SEEDS,protocol=digest(ROOT/'ops/design.md'),
                sources={f:digest(Path(f)) for f in ('simulator/little_race.py','tools/little_race.py','tools/little_values.py')})


def init(frozen):
    global PRICES, DATA, SETTINGS
    PRICES = prices()
    DATA = load_paths(FRESH,'test')
    SETTINGS = {(s['net'],s['users']):s for s in frozen['rows']}
    if len(DATA)!=128 or [p.index for p in DATA[:64]]!=[p.index for p in DATA[64:]]:
        raise ValueError('Panel not paired')
    static.cache_clear()


@lru_cache(maxsize=4)
def static(net,u,arm):
    s = SETTINGS[net,u]
    policy = Policy(**s['rl'])
    return [rollout(p,policy) if arm=='E' else single(p,'F',10,s['threshold'],send_first=True) for p in DATA]


def run(net,u,scale,arm,seed,ids):
    s = SETTINGS[net,u]
    cfg = config(net,u,seed)
    PRICES.end_ms = PRICES.base_end*scale
    rule = Policy(**s['rl'])
    dynamic = arm not in ('E','FF')
    if dynamic:
        mode,_,test = arm.partition('-')
        values = {float(k):v for k,v in s['values'].items()}
        engine = LittleRace([DATA[i] for i in ids],cfg,PRICES,rule,s['threshold'],mode,
                            values=values,limit=rule.little if test=='cap' else 3,
                            fixed=test=='fixed',extra=float(test=='kv'))
    else:
        bank = static(net,u,arm)
        lookup = {id(item.plan):item for item in bank}
        engine = Engine([bank[i].plan for i in ids],cfg,PRICES)
    res = engine.run()
    group = res.completed
    span = res.stop-res.start
    completed = sum(r.delivered for r in group)
    if not all(r.delivered==r.plan.tokens and r.arrival<r.first<=r.finish for r in group):
        raise ValueError('Token conservation or timing error')
    if dynamic:
        for r in group:
            if (r.lan_bytes!=r.plan.prompt+8*r.delivered+4*(r.rounds+r.stops)+12*r.uploads
                    or r.wan_bytes!=r.plan.prompt+8*r.sent+12*r.rounds
                    or not r.matched<=r.used<=r.offered<=r.uploads<=r.calls
                    or not 0<=r.partial<=r.take<=r.available<=r.rounds-1
                    or abs(r.end_ms-PRICES.end_ms*(r.calls+engine.extra*r.extra_kv))>1e-6):
                raise ValueError('Billing or scheduling mismatch')
        rounds = sum(r.rounds for r in group)
    else:
        cohort = [lookup[id(r.plan)] for r in group]
        rounds = sum(r.rounds for r in cohort)
    def total(name):
        return sum(getattr(r,name) for r in group) if dynamic else 0
    calls = total('calls') if dynamic else sum(r.little for r in cohort)
    used = total('used') if dynamic else calls
    firsts = len(group)
    later = max(1,rounds-firsts)
    return dict(net=net,users=u,scale=scale,arm=arm,seed=seed,table=s['choices'][str(scale)],
                system_tps=1000*res.tokens_in_window/span,
                p95_ttft_ms=_p95([r.first-r.arrival for r in group]),
                p95_latency_ms=_p95([r.latency for r in group]),
                mean_latency_ms=fmean(r.latency for r in group),
                edge_util=res.busy_ms['edge0']/span,cloud_util=res.busy_ms['cloud']/span,
                span_ms=span,tokens=res.tokens_in_window,done=firsts,completed_tokens=completed,
                rounds128=128*rounds/completed,rounds=rounds,
                lan_bytes=fmean(r.lan_bytes for r in group),wan_bytes=fmean(r.wan_bytes for r in group),
                end_ms=fmean(r.end_ms for r in group),calls=calls,used=used,
                matched=total('matched') if dynamic else sum(r.inner for r in cohort),
                uploads=total('uploads') if dynamic else calls,
                offered=total('offered') if dynamic else used,
                available_pct=100*total('available')/later if dynamic else 100.*(arm=='E'),
                take_pct=100*total('take')/later if dynamic else 100.*(arm=='E'),
                partial_pct=100*total('partial')/later,used_pct=100*used/calls if calls else 0.,
                calls128=128*calls/completed,used128=128*used/completed,
                stops=total('stops'),cancelled_busy=total('cancelled_busy'),
                extra_kv=total('extra_kv'),waits=total('waits'),wait_ms=total('wait_ms')/later,
                queue_ms=total('queue_ms')/rounds,edge_wait_ms=fmean(r.edge_wait for r in group))


def draws(j):
    rng = random.Random(908300+j)
    ids = [rng.randrange(64) for _ in range(64)]
    return ids+[i+64 for i in ids]


def batch(job):
    net,u,scale,arms,seed,j = job
    ids = range(128) if j<0 else draws(j)
    group = []
    for arm in arms:
        row = run(net,u,scale,arm,seed,ids)
        if j>=0:
            row = dict(draw=j,**{k:row[k] for k in ('net','users','arm','table',*METRICS)})
        group.append(row)
    return group


def audit(rows):
    ref = OLD/'results/test.csv'
    if digest(ref)!=get(OLD/'results/audit.json')['outputs']['test.csv']:
        raise ValueError('Original test result changed')
    with ref.open() as f:
        expected = {(r['net'],int(r['users']),float(r['scale']),r['arm'],int(r['seed'])):r
                    for r in csv.DictReader(f) if r['group']=='all' and r['arm'] in ('E','FF')}
    count = len(expected)
    for row in rows:
        if row['arm'] not in ('E','FF'):
            continue
        old = expected.pop(tuple(row[k] for k in ('net','users','scale','arm','seed')))
        if any(row[k]!=float(old[k]) for k in (*METRICS,'tokens','completed_tokens')):
            raise ValueError('Original paired replay changed')
    if expected or count!=480:
        raise ValueError('Incomplete controls')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=12)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=False,parents=True)
    put(out/'frozen.json',freeze(out))
    frozen = get(out/'frozen.json')
    if digest(OLD/'results/audit.json')!='a9a84f277786a0910ca38ee3aa5b3c22abf1992ba64a308f15186f3ffdae13d0':
        raise ValueError('Panel provenance changed')
    data = manifest(FRESH)
    if (data!=get(OLD/'results/audit.json')['inputs']['files'] or
            {p['prompt_id'] for p in get(FRESH/'inputs.json')} & {p['prompt_id'] for p in get(BASE/'inputs.json')}):
        raise ValueError('Panel changed or old calibration overlap')
    print('Frozen',digest(out/'frozen.json'),flush=True)
    jobs = dict(main=[(n,u,s,MAIN,seed,-1) for s in SCALES for n,u in CELLS for seed in TEST_SEEDS],
                stress=[(n,u,1.,EXTRA,seed,-1) for n,u in CELLS for seed in TEST_SEEDS],
                boot=[(n,u,1.,MAIN,74200+j,j) for j in range(DRAWS) for n,u in CELLS])
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(frozen,)) as pool:
        for key,tasks in jobs.items():
            results = []
            for i,part in enumerate(pool.map(batch,tasks),1):
                results.extend(part)
                if i%80==0 or i==len(tasks):
                    print(key,i,'/',len(tasks),flush=True)
            if key=='main':
                exact = audit(results)
                print('Exact E/FF matches',exact,flush=True)
            to_csv(out/(key+'.csv'),results)
    put(out/'audit.json',dict(controls=exact,manifest=data,lock=digest(out/'frozen.json'),
        files={key:digest(out/(key+'.csv')) for key in jobs}))


if __name__=='__main__':
    main()
