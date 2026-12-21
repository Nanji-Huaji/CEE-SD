"""Joint checks and paired system replays; no test-time policy selection."""
import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from tools import send_components as parts, send_horizon as ahead, send_pressure as guard, send_shortcut as sc
from tools.send_analysis import auc, interval, read
from tools.window_headroom import CELLS
from tools.window_resample import cluster_indices
from tools.window_rl import write
from tools.window_sweep import NETWORKS, OVERHEAD, TEST_SEEDS, digest, to_csv

PREV = parts.PREV
BRANCHES = {'components':parts,'horizon':ahead,'pressure':guard,'shortcut':sc}
MAIN = ('parts','horizon','pressure','route')
DRAWS = 60
METRICS = ('system_tps','p95_latency_ms','mean_ttft_ms','p95_ttft_ms','rounds128','wan_bytes128',
           'mean_latency_ms','mean_end_ms','mean_edge_ms','mean_cloud_ms','mean_edge_wait_ms',
           'mean_cloud_wait_ms','mean_kv_wait_ms','edge_util','cloud_util','goodput_rps')


def key(r):
    return r['net'],int(r['users'])


def grid(root):
    data = {}
    for folder in [PREV/'reference',PREV/'trial']+[root/name for name in (*BRANCHES,'mix')]:
        for r in read(folder/'test.csv'):
            if float(r['fee'])>OVERHEAD:
                continue
            k = key(r),r['strategy'],int(r['seed'])
            if k in data:
                raise ValueError('Duplicate simulation')
            data[k] = r
    for c in CELLS:
        for s in TEST_SEEDS:
            for a,b in [('anchor','rl_send'),('pressure_off','rl_send'),('horizon_1','value'),
                        ('mix_control','route')]:
                for k in METRICS:
                    x,y = (float(data[c,arm,s][k]) for arm in (a,b))
                    # Round normalization uses (128 / tokens) * n vs 128*n / tokens.
                    if abs(x-y)>1e-9:
                        raise ValueError('Control mismatch',c,a,b,k,x,y)
    return data


def init(root):
    global REFS, CONTROLS
    for folder,m in BRANCHES.items():
        m.init_replay(root/folder)
    REFS = {(key(r),int(r['draw'])):r for r in read(PREV/'results/draws.csv')}
    CONTROLS = {(key(r),r['strategy']):float(r['system_tps']) for folder in BRANCHES
                for r in read(root/folder/'test.csv') if r['strategy'] in MAIN
                and int(r['seed'])==TEST_SEEDS[0] and float(r['fee'])==OVERHEAD}


def resample(job):
    c,start = job
    records = []
    if start == 0:
        for model,name in zip(BRANCHES.values(),MAIN,strict=True):
            if model.tps(*c,list(range(96)),TEST_SEEDS[0]) != CONTROLS[c,name]:
                raise ValueError('Model changed',c,name)
    for b in range(start,start+10):
        ids = cluster_indices(b)
        seed = 44100+b
        old = REFS[c,b]
        if b == 0 and sc.evaluate(*c,'anchor',ids,seed)['system_tps'] != float(old['rl_send']):
            raise ValueError('Anchor draw changed')
        scores = {name:model.tps(*c,ids,seed) for model,name in zip(BRANCHES.values(),MAIN,strict=True)}
        records.append(dict(net=c[0],users=c[1],draw=b,rl_send=float(old['rl_send']),
                            value=float(old['value']),refined=float(old['refined']),**scores))
    return records


def stress(c):
    rows = []
    for scale,fee in ((1.,.05),(1.,.15),(1.,.50),(.75,.05),(1.25,.05)):
        for option in ('anchor','route'):
            for s in TEST_SEEDS[:2]:
                # Charge the surcharge only for new paths, never for old-RL fallback.
                arm = sc.PICKS[c][option]['arm']
                actual = OVERHEAD if arm=='E' else fee
                stats = sc.evaluate(*c,option,range(96),s,fee=actual,end_scale=scale)
                rows.append(dict(net=c[0],users=c[1],arm=arm,strategy=option,seed=s,
                                 end_scale=scale,fee=fee,paid=actual,**{k:stats[k] for k in METRICS}))
    return rows


def estimates(root, out):
    pts = read(root/'components/points.csv')
    reference = read(PREV/'trial/points.csv')
    for a,b in zip(pts,reference,strict=True):
        if (any(a[k]!=b[k] for k in ('net','index','temp','t','m','extra')) or a['gain']!=b['gain_ms']
                or a['direct']!=b['prediction_ms'] or a['fewer']!=b['rounds_saved']):
            raise ValueError('Changed action values or ordering')
    rows = []
    for net in NETWORKS:
        group = [r for r in pts if r['net']==net]
        for name in ('direct','parts_raw','parts_tokens','parts'):
            def event(k):
                return auc((float(r[name+'_'+k]),int(r[k])) for r in group) if name!='direct' else None
            rows.append(dict(net=net,model=name,n=len(group),progress_auc=event('extra'),fewer_auc=event('fewer'),
                             gain_auc=auc((float(r[name]),float(r['gain'])>0) for r in group),
                             chosen_gain=fmean(float(r['gain'])*(float(r[name])>0) for r in group),
                             rmse=math.sqrt(fmean((float(r['gain'])-float(r[name]))**2 for r in group))))
    to_csv(out/'signals.csv',rows)
    config = json.loads((root/'pressure/frozen.json').read_bytes())
    modes = {key(r):'pressure_'+r['selected'] for r in config['settings']}
    by_req = defaultdict(dict)
    for r in read(root/'pressure/wave_events.csv'):
        by_req[key(r),r['seed'],r['rid']][r['strategy']] = r
    groups = defaultdict(list)
    for (c,_,_),v in by_req.items():
        a,b = v['pressure_off'],v[modes[c]]
        if (a['index'],a['temp'])!=(b['index'],b['temp']):
            raise ValueError('Different request')
        groups[float(a['kv_wait_ms'])>0,float(b['kv_wait_ms'])>0].append(float(a['latency_ms'])-float(b['latency_ms']))
    to_csv(out/'admission.csv',[dict(before=a,after=b,n=len(g),gain_ms=fmean(g)) for (a,b),g in sorted(groups.items())])


def compare(data,draws,out):
    summary,detail = [],[]
    arms = sorted({k[1] for k in data}-{'rl_send','anchor','pressure_off','mix_control','horizon_1','locked'})
    pairs = [(s,'rl_send') for s in arms]+[(s,'value') for s in (*MAIN,'horizon_2','horizon_4','horizon_9')]
    pairs += [('mix_forced','route'),('route','refined'),('F_risk','F_fixed'),('C_risk','C_fixed')]
    def mean(c,name,k):
        return fmean(float(data[c,name,s][k]) for s in TEST_SEEDS)
    for a,b in pairs:
        rows = []
        resampled = a in draws[0] and b in draws[0]
        by_draw = [[] for _ in range(DRAWS)]
        for c in CELLS:
            rec = dict(net=c[0],users=c[1],strategy=a,ref=b,arm=data[c,a,TEST_SEEDS[0]].get('arm'),
                       pattern=data[c,a,TEST_SEEDS[0]].get('pattern'),ref_tps=mean(c,b,'system_tps'),
                       tps=mean(c,a,'system_tps'),lo=None,hi=None)
            for k in METRICS:
                x,y = mean(c,a,k),mean(c,b,k)
                rec[k] = 100*(x/y-1) if k in METRICS[:7] else x-y
            if resampled:
                series = []
                for r in draws:
                    if key(r)==c:
                        diff = 100*(r[a]/r[b]-1)
                        series.append(diff)
                        by_draw[r['draw']].append(diff)
                rec['lo'],rec['hi'] = interval(series)
            rows.append(rec)
            detail.append(rec)
        lo,hi = interval(list(map(fmean,by_draw))) if resampled else (None,None)
        summary.append(dict(strategy=a,ref=b,wins=sum(r['system_tps']>0 for r in rows),
                            ties=sum(r['system_tps']==0 for r in rows),lo=lo,hi=hi,
                            **{k:fmean(r[k] for r in rows) for k in METRICS}))
    to_csv(out/'cells.csv',detail)
    to_csv(out/'summary.csv',summary)
    for r in summary:
        if r['strategy'] in MAIN:
            print(r['strategy'],r['ref'],r['wins'],r['ties'],*(round(r[k],4) for k in ('system_tps','lo','hi','p95_latency_ms')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=12)
    opt = p.parse_args()
    root = opt.root
    out = root/'analysis'
    data = grid(root)
    out.mkdir(exist_ok=False)
    estimates(root,out)
    print('Aligned controls + points')
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(root,)) as pool:
        rows = [r for block in pool.map(stress,CELLS) for r in block]
        to_csv(out/'sensitivity.csv',rows)
        jobs = [(c,b) for c in CELLS for b in range(0,DRAWS,10)]
        draws = [r for block in pool.map(resample,jobs) for r in block]
    to_csv(out/'draws.csv',draws)
    compare(data,draws,out)
    names = [root/d/n for d in (*BRANCHES,'mix') for n in ('frozen.json','test.csv')]
    write(out/'audit.json',dict(controls=4*len(CELLS)*len(TEST_SEEDS),draws=DRAWS,
                                sources={str(f.relative_to(root)):digest(f) for f in names}))


if __name__=='__main__':
    main()
