"""Paired contrasts and routing opportunity diagnostics, never used for selection."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean, quantiles

from simulator.experiment import _p95
from simulator.send_value import dot
from tools.confirm_routes import (CELLS, ORIGINAL, SCALES, NETWORKS, DRAWS, TEST_SEEDS,
                                  METRICS, get, sample, features, parameters)
from tools.window_rl import write
from tools.window_sweep import to_csv, digest


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def interval(xs):
    q = quantiles(xs,n=20,method='inclusive')
    return q[0],q[-1]


def change(a,b):
    return 100*(a/b-1)


def summary(name,estimate,draws,**kwargs):
    row = dict(**kwargs,comparison=name)
    for k in METRICS:
        row[k] = estimate[k]
        row[k+'_lo'],row[k+'_hi'] = interval([r[k] for r in draws]) if draws else (None,None)
    return row


def inputs(root):
    audit = get(root/'audit.json')
    if digest(root/'frozen.json')!=audit['frozen'] or any(digest(root/file)!=h for file,h in audit['outputs'].items()):
        raise ValueError('Results have changed')
    config = get(root/'frozen.json')
    if config['params']!=parameters():
        raise ValueError('Unrecognized experiment')
    rules = {(x['scale'],(x['net'],x['users'])):x for x in config['choices']}
    if len(rules)!=48:
        raise ValueError('Missing speed table entries')
    test = defaultdict(dict)
    boot = {}
    for r in read(root/'test.csv'):
        key = float(r['scale']),(r['net'],int(r['users'])),r['group'],r['arm']
        seed = int(r['seed'])
        if seed in test[key] or int(r['requests'])<384:
            raise ValueError('Duplicate or short run')
        test[key][seed] = {k:float(r[k]) for k in METRICS}
    means = {}
    for key,block in test.items():
        if sorted(block)!=list(TEST_SEEDS):
            raise ValueError('Changed order list')
        means[key] = {k:fmean(r[k] for r in block.values()) for k in METRICS}
    for r in read(root/'bootstrap.csv'):
        key = float(r['scale']),(r['net'],int(r['users'])),int(r['draw']),r['arm']
        if key in boot:
            raise ValueError('Duplicate draw')
        boot[key] = {k:float(r[k]) for k in METRICS}
    return rules,means,boot


def pick(policy,cell,rule):
    if policy=='table':
        return 'FF' if rule['ff'] else 'E'
    if policy=='locked':
        return 'FF' if cell in ORIGINAL else 'E'
    if policy=='risk':
        return 'F' if cell in ORIGINAL else 'E'
    return policy


def contrasts(root,rules,means,boot):
    rows,detail = [],[]
    for speed in SCALES:
        def row(c,name,group='all',draw=None):
            a = pick(name,c,rules[speed,c])
            return means[speed,c,group,a] if draw is None else boot[speed,c,draw,a]
        def relative(c,a,b,group,draw):
            if pick(a,c,rules[speed,c])==pick(b,c,rules[speed,c]):
                return dict.fromkeys(METRICS,0.)
            x = row(c,a,group,draw)
            y = row(c,b,group,draw)
            return {k:change(x[k],y[k]) for k in METRICS}
        def report(cells,a,b,scope,group='all',paired=True):
            def avg(draw):
                parts = [relative(c,a,b,group,draw) for c in cells]
                return {k:fmean(r[k] for r in parts) for k in METRICS}
            draws = [avg(j) for j in range(DRAWS)] if paired and group=='all' else []
            return summary(a+' vs '+b,avg(None),draws,scale=speed,scope=scope,group=group,n=len(cells))
        for c in CELLS:
            best = max(('E','FF'),key=lambda a:row(c,a)['system_tps'])
            rule = rules[speed,c]
            base,ff = row(c,'E'),row(c,'FF')
            s = report([c],'FF','E','cell',paired=(rule['ff'] or c in ORIGINAL))
            s.update(net=c[0],users=c[1],locked=c in ORIGINAL,table=rule['ff'],best=best,
                     missed_vs_table=change(row(c,best)['system_tps'],row(c,'table')['system_tps']))
            for k in METRICS:
                s['E_'+k],s['FF_'+k] = base[k],ff[k]
                s['F_'+k] = row(c,'F')[k] if c in ORIGINAL else None
                s['E0_'+k] = row(c,'E0')[k]
            detail.append(s)
        for a,b in [('locked','E'),('risk','E'),('table','E'),('table','locked'),('E0','E'),('FF','E')]:
            rows.append(report(CELLS,a,b,'all',paired=a not in ('E0','FF')))
        for group in ('all','greedy','sampled'):
            for a,b in [('FF','E'),('F','E'),('FF','F'),('E0','E'),('FF','E0')]:
                rows.append(report(list(ORIGINAL),a,b,'four',group))
        misses = [r['missed_vs_table'] for r in detail if r['scale']==speed]
        print('Scale',speed,'hindsight tps over table, mean/max',round(fmean(misses),3),round(max(misses),3))
        for r in rows:
            if r['scale']==speed and r['group']=='all':
                print(r['scope'],r['comparison'],*(round(r[k],3) for k in METRICS))
    to_csv(root/'summary.csv',rows)
    to_csv(root/'cells.csv',detail)
    return rows


def aggregate(data,choices):
    if not data or len(data)!=len(choices):
        raise ValueError('Incomplete paired costs')
    lat = [r[a] for r,a in zip(data,choices,strict=True)]
    ttft = [r[a+'_ttft'] for r,a in zip(data,choices,strict=True)]
    return dict(system_tps=1000*sum(r['tokens'] for r in data)/sum(lat),
                p95_ttft_ms=_p95(ttft),p95_latency_ms=_p95(lat))


def score(data,choices):
    # At each draw re-estimate the best *constant* in hindsight, not the context coefficients.
    e = aggregate(data,['E']*len(data))
    ff = aggregate(data,['FF']*len(data))
    best = max((e,ff),key=lambda x:x['system_tps'])
    oracle = ['FF' if r['E']>r['FF'] else 'E' for r in data]
    return dict(E=e,FF=ff,best=best,context=aggregate(data,choices),
                oracle=aggregate(data,oracle))


def context(root,rules,means):
    groups = defaultdict(list)
    for r in read(root/'single.csv'):
        key = float(r['scale']),(r['net'],1)
        if len(groups[key])!=int(r['position']):
            raise ValueError('Broken isolated pairing')
        groups[key].append({k:float(v) for k,v in r.items() if k!='net'})
    if len(groups)!=12:
        raise ValueError('Missing single-user conditions')
    all_scores = defaultdict(list)
    rows = []
    max_error = 0.
    for (speed,c),data in groups.items():
        if len(data)!=128 or any(a['index']!=b['index'] or a['temp']!=0. or b['temp']!=.8
               for a,b in zip(data[:64],data[64:],strict=True)):
            raise ValueError('Broken request pair')
        w = rules[speed,c]['context']
        choices = ['FF' if dot(w,features(r['prompt_len'],r['temp']))>0 else 'E' for r in data]
        base = score(data,choices)
        for a in ('E','FF'):
            for k in METRICS:
                max_error = max(max_error,abs(base[a][k]-means[speed,c,'all',a][k]))
        for j in range(-1,DRAWS):
            ids = sample(j) if j>=0 else range(128)
            group = base if j<0 else score([data[i] for i in ids],[choices[i] for i in ids])
            for a in ('oracle','context'):
                changes = {k:change(group[a][k],group['best'][k]) for k in METRICS}
                all_scores[j,a].append(changes)
                if j==-1:
                    rows.append(dict(net=c[0],scale=speed,policy=a,best='E' if base['E']==base['best'] else 'FF',
                                     best_tps=base['best']['system_tps'],arm_tps=base[a]['system_tps'],
                                     ff_count=choices.count('FF') if a=='context' else sum(r['E']>r['FF'] for r in data),**changes))
    if max_error>1e-5:
        raise ValueError('Isolated costs disagree with full DES: '+str(max_error))
    total = []
    for a in ('oracle','context'):
        def avg(draw):
            return {k:fmean(x[k] for x in all_scores[draw,a]) for k in METRICS}
        total.append(summary(a+' vs best constant',avg(-1),[avg(j) for j in range(DRAWS)]))
    print('Single user, max DES difference',max_error,'routing gains',total)
    to_csv(root/'context.csv',rows)
    to_csv(root/'context_summary.csv',total)
    return total,max_error


def invest(oracle,causal):
    return (oracle['system_tps']>=2. and causal['system_tps']>=1. and causal['system_tps_lo']>0.
            and all(causal[k]<=2. for k in METRICS[1:]))


def stopping(root,probe):
    audit = get(probe/'audit.json')
    if (audit['test_sha256']!=get(root/'audit.json')['inputs']['files'] or audit['historical']
            or audit['engine_replays']!=1536 or any(digest(probe/k)!=v for k,v in audit['sha256'].items())):
        raise ValueError('Stopping probe not paired to new trajectories')
    costs = {(r['net'],int(r['index']),float(r['temp'])):r for r in read(root/'single.csv') if float(r['scale'])==1.}
    paths = defaultdict(dict)
    for r in read(probe/'test.csv'):
        key = r['net'],int(r['index']),float(r['temp'])
        if (float(r['base_ms'])!=float(costs[key]['FF']) or float(r['ttft_ms'])!=float(costs[key]['FF_ttft'])
                or int(r['tokens'])!=int(costs[key]['tokens'])):
            raise ValueError('Baseline differs across experiments')
        row = paths[key]
        a = r['strategy']
        row.update({a:float(r['ms']),a+'_ttft':float(r['ttft_ms']),'tokens':int(r['tokens'])})
    rows = []
    for arm in ('oracle','ridge'):
        data = {net:[paths[key] for key in sorted(costs,key=lambda x:(x[2],x[1])) if key[0]==net] for net in NETWORKS}
        def avg(j):
            ids = sample(j) if j>=0 else range(128)
            gains = []
            for group in data.values():
                pts = [group[i] for i in ids]
                baseline = aggregate(pts,['risk']*len(pts))
                alternative = aggregate(pts,[arm]*len(pts))
                gains.append({k:change(alternative[k],baseline[k]) for k in METRICS})
            return {k:fmean(r[k] for r in gains) for k in METRICS}
        rows.append(summary(arm+' vs risk',avg(-1),[avg(j) for j in range(DRAWS)]))
    to_csv(root/'stopping_summary.csv',rows)
    print('Within-F stopping gains',rows)
    return rows


def break_even(root):
    # Descriptive only. No concurrency: E is affine in end price and FF is independent of it.
    from tools.window_sweep import Prices, DEFAULT_LUT
    ref = Prices(DEFAULT_LUT).base_end
    groups = defaultdict(dict)
    for r in read(root/'single.csv'):
        groups[r['net'],int(r['position'])][float(r['scale'])] = r
    output = []
    for net in NETWORKS:
        times = []
        for pos in range(128):
            group = groups[net,pos]
            fast,mid,slow = [float(group[s]['E']) for s in SCALES]
            if len({v['FF'] for v in group.values()})!=1 or abs(fast+slow-2*mid)>1e-6:
                raise ValueError('Nonlinear single-user price')
            calls = (slow-fast)/(.5*ref)
            if calls<=0 or abs(calls-round(calls))>1e-6:
                raise ValueError('Fractional private work')
            times.append((float(group[1.]['FF'])-mid,round(calls)))
        def crossing(ids):
            return ref+sum(times[i][0] for i in ids)/sum(times[i][1] for i in ids)
        lo,hi = interval([crossing(sample(j)) for j in range(DRAWS)])
        output.append(dict(net=net,end_ms=crossing(range(128)),lo=lo,hi=hi))
    to_csv(root/'break_even.csv',output)
    print('Single-user break-even',output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('probe',type=Path)
    opt = p.parse_args()
    root = opt.root
    rules,means,boot = inputs(root)
    contrasts_table = contrasts(root,rules,means,boot)
    ctx,err = context(root,rules,means)
    check, = [r for r in contrasts_table if (r['scale'],r['group'],r['scope'],r['comparison'])==(1.,'all','four','FF vs E')]
    confirmed = check['system_tps_lo']>0 and all(check[k+'_hi']<=0 for k in METRICS[1:])
    stop = stopping(root,opt.probe)
    break_even(root)
    write(root/'decision.json',dict(replication_pass=confirmed,context_go=invest(*ctx),stopping_go=invest(*stop),
                                    isolated_max_abs_error=err,primary=check,context=ctx,stopping=stop))


if __name__=='__main__':
    main()
