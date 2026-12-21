"""Replay audit, ex-post finite-policy envelope and paired seed resampling."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import fmean

from simulator.drift import ARMS, STATIC
from simulator.experiment import _p95
from tools.drift import CASES, SEEDS, PANEL, get, put, digest, to_csv

ALL = PANEL+('best_static','envelope')
PAIR = [('edge','edge0'),('both','lock'),('both','edge'),('both','wait'),('edge','live'),
        ('refresh','static'),('refresh','nominal'),('live','hold'),('take','live'),('wait','live'),
        ('gate','take'),('gate','live'),('wait','take'),('envelope','best_static')]
METRICS = ('tps','ttft','p95','mean')


def load(folder):
    audit = get(folder/'audit.json')
    for name,sha in audit['hashes'].items():
        if digest(folder/name)!=sha:
            raise ValueError(name)
    expected = {(c,i,w) for c,(n,*_) in CASES.items() for i in SEEDS for w in range(128//n)}
    panel = defaultdict(dict)
    with (folder/'waves.csv').open() as f:
        for r in csv.DictReader(f):
            c,i,w,a = r['case'],int(r['seed']),int(r['wave']),r['arm']
            cell = panel[c,i,w]
            if a in cell or int(r['n'])!=CASES[c][0] or (c,i,w) not in expected:
                raise ValueError('Duplicate or unplanned wave')
            cell[a] = r
    if set(panel)!=expected or len(panel)*len(PANEL)!=audit['rows']:
        raise ValueError('Incomplete panel')
    choices = []
    grouped = defaultdict(list)
    for (c,i,w),cell in panel.items():
        if set(cell)!=set(PANEL) or len({(r['tokens'],r['trace']) for r in cell.values()})!=1:
            raise ValueError('Unpaired wave')
        for name,pool in [('best_static',STATIC),('envelope',ARMS)]:
            win = min(pool,key=lambda a:float(cell[a]['span_ms']))
            cell[name] = cell[win]
            choices.append(dict(case=c,seed=i,wave=w,pool=name,winner=win,span_ms=cell[win]['span_ms']))
        for a,row in cell.items():
            grouped[c,i,a].append(row)
    return grouped,choices


def summarize(key,rows):
    case,seed,arm = key
    def total(field):
        return sum(float(r[field]) for r in rows)
    def flatten(field):
        return [x for r in rows for x in json.loads(r[field])]
    span,tokens = total('span_ms'),total('tokens')
    ttft,lat,accept = map(flatten,('firsts','latencies','acceptance'))
    if not (tokens==16275 and total('n')==len(ttft)==len(lat)==len(accept)==128
            and all(0<x<=y for x,y in zip(ttft,lat)) and all(0<=p<=1 for p in accept)):
        raise ValueError('Changed population or invalid timing')
    rounds = total('rounds')
    r = dict(case=case,seed=seed,arm=arm,tps=1000*tokens/span,ttft=_p95(ttft),p95=_p95(lat),
             mean=fmean(lat),span=span,edge_busy=100*total('edge_ms')/span,
             cloud_busy=100*total('cloud_ms')/span,edge_block=100*total('edge_block')/span,
             cloud_block=100*total('cloud_block')/span,mean_m=total('sent')/rounds,
             accept_pct=100*total('accepts')/total('sent'),p05_accept=100*sorted(accept)[6],
             p95_accept=100*_p95(accept),wait_per_round=total('wait_ms')/(rounds-128),
             use_pct=100*total('used')/max(1,total('calls')),
             available_pct=100*total('available')/(rounds-128))
    for k in ('end_ms','wan_bytes','lan_bytes','edge_wait','cloud_wait','kv_wait','changes','net_changes','speed_changes'):
        r[k] = total(k)/128
    for k in ('calls','used','matched','rounds','waits','extra_kv','marginal','continues','uploads','stops','sent'):
        r[k+'128'] = 128*total(k)/tokens
    return r


def interval(x,y,draws):
    samples = sorted(100*(sum(x[j] for j in ids)/sum(y[j] for j in ids)-1) for ids in draws)
    return samples[199],samples[3799]


def aggregate(raw):
    counts = {}
    for c in CASES:
        for a in ALL:
            rows = [raw[c,i,a] for i in SEEDS]
            counts[c,a] = dict(case=c,arm=a,**{k:fmean(r[k] for r in rows) for k in rows[0]
                                                if k not in ('case','arm','seed')})
    rng = random.Random(181219)
    draws = [rng.choices(range(len(SEEDS)),k=len(SEEDS)) for _ in range(4000)]
    changes = []
    for c in CASES:
        for a,b in [(a,'risk') for a in ALL if a!='risk']+PAIR:
            row = dict(case=c,arm=a,base=b)
            for k in METRICS:
                x,y = [[raw[c,i,arm][k] for i in SEEDS] for arm in (a,b)]
                row[k] = 100*(fmean(x)/fmean(y)-1)
                if k=='tps':
                    row['wins'] = sum(xx>yy for xx,yy in zip(x,y))
                lo,hi = interval(x,y,draws) if c=='mix' else (None,None)
                row[k+'_lo'],row[k+'_hi'] = lo,hi
            changes.append(row)
    return counts,changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    folder = parser.parse_args().out
    grouped,choices = load(folder)
    raw = {key:summarize(key,rows) for key,rows in grouped.items()}
    counts,changes = aggregate(raw)
    for seed in SEEDS:
        for c in ('still','end','wan','cloud','edge','mix'):
            q = raw[c,seed,'envelope']['tps']
            assert all(q>=raw[c,seed,a]['tps']-1e-8 for a in ARMS)
        for a in ('fixed4','risk','hold','live','edge0','edge','clair'):
            assert raw['still',seed,a]['span']==raw['end',seed,a]['span']
        for a in ('risk','live','edge','hold','edge0','fixed4','clair'):
            for c in ('free','dear'):
                assert raw[c,seed,a]['span']==raw['mix',seed,a]['span']
    names = ('per_seed.csv','means.csv','comparison.csv','winners.csv')
    for name,rows in zip(names,(list(raw.values()),list(counts.values()),changes,choices)):
        to_csv(folder/name,rows)
    put(folder/'checks.json',dict(waves=len(choices)//2,seeds=len(SEEDS),draws=4000,
        hashes={name:digest(folder/name) for name in names}))
    print('Main: TPS%, P5, P95, TTFT%, latency%, mean%, wins')
    for r in changes:
        if r['case']=='mix':
            print(r['arm'],r['base'],*[round(r[k],3) for k in ('tps','tps_lo','tps_hi','ttft','p95','mean','wins')])
    print('Envelope picks',Counter(r['winner'] for r in choices if r['case']=='mix' and r['pool']=='envelope'))


if __name__=='__main__':
    main()
