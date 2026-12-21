"""Summarize complete, paired replay cells and paired prompt resamples."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean

from tools.little_race import (CELLS, DRAWS, EXTRA, MAIN, METRICS, SCALES, TEST_SEEDS,
                               digest, get, put, to_csv)

PIG = ('F','take-bit','value-bit','take-kv-bit','value-kv-bit')
EARLY = ('take@10-bit','take@25-bit','take@50-bit','take-kv@10-bit')
COMPARISONS = [(a,b) for a in MAIN for b in ('E','FF','table','async','full') if a!=b]
COMPARISONS.extend([('take','cancel'),('value','take')])


def pct(a,b):
    return 100*(a/b-1.)


def interval(values):
    a = sorted(values)
    def point(p):
        i = p*(len(a)-1)
        return a[int(i)]+(i-int(i))*(a[int(i)+1]-a[int(i)])
    return point(.05),point(.95)


def read(path,arms,scales,boot=False):
    seeds = range(DRAWS) if boot else TEST_SEEDS
    spec = {(n,u,s,a,i) for n,u in CELLS for s in scales for a in arms for i in seeds}
    rows = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            key = r['net'],int(r['users']),float(r.get('scale',1.)),r['arm'],int(r['draw' if boot else 'seed'])
            spec.remove(key)
            rows[key] = {k:float(v) for k,v in r.items() if k not in ('net','users','scale','arm','draw','seed','table')}
            if r['arm']==r['table']:
                rows[(*key[:3],'table',key[4])] = rows[key]
    if spec:
        raise ValueError(f'Incomplete cells in {path}')
    return rows


def means(rows):
    blocks = defaultdict(list)
    for key,r in rows.items():
        blocks[key[:4]].append(r)
    out = {}
    for key,group in blocks.items():
        if len(group)!=len(TEST_SEEDS):
            raise ValueError('Missing paired seed')
        data = {k:fmean(r[k] for r in group) for k in group[0]}
        if 'rounds' in data:
            rounds = data['rounds']-data['done']
            dynamic = key[3] not in ('E','table')
            data.update(used_per_round=data['used']/(rounds if dynamic else data['rounds']),
                        arrived_per_round=data['offered']/(rounds if dynamic else data['rounds']),
                        waits_per_round=data['waits']/rounds,
                        stopped_pct=100*data['stops']/data['rounds'],
                        unused128=data['calls128']-data['used128'],
                        match_pct=100*data['matched']/data['used'] if data['used'] else 0.,
                        extra128=128*data['extra_kv']/data['completed_tokens'])
        out[key] = data
    return out


def compare(m,boot,cells,s,a,b,scope):
    result = dict(scope=scope,scale=s,arm=a,baseline=b)
    for metric in METRICS:
        x = [pct(m[n,u,s,a][metric],m[n,u,s,b][metric]) for n,u in cells]
        result[metric] = fmean(x)
        result[metric+'_min'] = min(x)
        result[metric+'_max'] = max(x)
        if metric=='system_tps':
            result['wins'] = sum(g>1e-8 for g in x)
            result['over1'] = sum(g>=1. for g in x)
        lo = hi = None
        if boot and s==1. and (a,b) in COMPARISONS:
            values = [fmean(pct(boot[n,u,s,a,i][metric],boot[n,u,s,b,i][metric]) for n,u in cells)
                      for i in range(DRAWS)]
            lo,hi = interval(values)
        result[metric+'_p05'],result[metric+'_p95'] = lo,hi
    return result


def long(m):
    keys = list(dict.fromkeys(k for row in m.values() for k in row))
    return [dict(net=n,users=u,scale=s,arm=a,**{k:r.get(k) for k in keys}) for (n,u,s,a),r in sorted(m.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    out = parser.parse_args().out
    audit = get(out/'audit.json')
    if audit['controls']!=480 or digest(out/'frozen.json')!=audit['lock']:
        raise ValueError('Missing baseline reconciliation')
    for k,v in audit['files'].items():
        if digest(out/(k+'.csv'))!=v:
            raise ValueError(k)
    raw = read(out/'main.csv',MAIN,SCALES)
    raw.update(read(out/'stress.csv',EXTRA,[1.]))
    raw.update(read(out/'piggyback.csv',PIG,[1.]))
    raw.update(read(out/'early.csv',EARLY,[1.]))
    boot = read(out/'boot.csv',MAIN,[1.],True)
    m = means(raw)
    scopes = {'all':CELLS,**{str(u):[c for c in CELLS if c[1]==u] for u in (1,8,32,64)}}
    more = [(a,'async') for a in (*EXTRA,*PIG)]+[(a,a.split('-')[0]) for a in (*EXTRA,*PIG) if a!='F']
    more += [('take-kv-bit','take-kv'),('value-kv-bit','value-kv'),('FF','F')]
    more += [(a,b) for a in EARLY for b in ('async',a.split('@')[0])]
    summary = [compare(m,boot,cells,s,a,b,scope) for s in SCALES for scope,cells in scopes.items()
               for a,b in (COMPARISONS+more if s==1. else COMPARISONS)]
    percell = [compare(m,boot,[(n,u)],1.,a,b,n+'/'+str(u)) for n,u in CELLS for a,b in COMPARISONS]
    to_csv(out/'averages.csv',long(m))
    to_csv(out/'summary.csv',summary)
    to_csv(out/'cells.csv',percell)
    for r in summary:
        if r['scope']=='all' and r['scale']==1. and r['baseline']=='async':
            print(r['arm'],*(round(r[k],4) for k in METRICS),r['over1'])
    put(out/'checks.json',dict(rows=len(raw),paired=len(boot),draws=DRAWS,
                               files={k:digest(out/(k+'.csv')) for k in ('averages','summary','cells','piggyback','early')}))


if __name__=='__main__':
    main()
