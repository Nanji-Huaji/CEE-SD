"""Locked slot/renewal replay: python -B -S -m tools.slots NEW_DIRECTORY --jobs 24."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from pathlib import Path
from statistics import fmean

from simulator.drift import Drift,arrivals,shocks
from simulator.experiment import _p95
from simulator.slots import RENEW,Rule,Slots
from tools.drift import BASE,FRESH,LOCK,DEFAULT_LUT,COST,settings,prices,groups,digest,manifest,get,put,to_csv,load_paths
from tools.slot_summary import summarize


ROOT = Path('experiments/exp/slots_20261219')
OLD = ROOT.parent/'edge_next_20261218/run'
SEEDS = tuple(range(31000,31024))
CASES = {**{k:(64,k,.5,1.) for k in ('mix','still','edge','wan','cloud')},
         **{f'mix{n}':(n,'mix',.5,1.) for n in (1,8,32)},'dear':(64,'mix',2.,1.),
         'fast_end':(64,'mix',.5,.5),'slow_end':(64,'mix',.5,2.)}
GRID = [Rule('batch','three',b,d) for b in (0.,.1,.25) for d in (.15,.3,.5)]
REFERENCE = .2621167161226508  # old-validation rate match, not tuned on this panel
FIELDS = ('nonfirst','long_cap','initial_long','eligible','grants','long_rows','fifth','extensions',
          'ext_matches','wide_batches','pad_ms','checks','earlier','later','prefill_extra',
          'check0','check1','check2','more0','more1','more2','elapsed0','elapsed1','elapsed2')
REQ = ('rounds','calls','uploads','stops','used','matched','sent','extra_kv','lan_bytes','wan_bytes',
       'end_ms','edge_wait','cloud_wait','kv_wait')


def variants(best,end):
    b,d = best.bonus,best.discount
    return {'take':Rule(),'batch':best,'renew':Rule(end=end),'both':Rule('batch',end,b,d),
            'one':Rule(end='one'),'four':Rule(end='four'),'five':Rule(end='five'),
            'clip':Rule(end='clip'),'early':Rule(end='early'),'batch5':Rule('batch','five',b,d),
            'tight':Rule('batch','three',0,d),'loose':Rule('batch','three',b,0),
            'smooth':Rule('smooth','three',b,d),'ref':Rule('reference'),
            'ref_renew':Rule('reference',end),'ref5':Rule('reference','five')}


def contrasts(arms):
    return [(a,'take') for a in arms if a!='take']+[
        ('both','batch'),('both','renew'),('both','batch5'),('both','ref'),('both','five'),
        ('batch','smooth'),('batch','tight'),('batch','loose'),('batch','ref'),
        ('renew','five'),('renew','early'),('renew','ref'),('five','clip'),('five','four'),
        ('batch5','five'),('ref_renew','ref'),('ref5','ref'),('ref_renew','ref5')]


def choose(seed):
    paths,seq = next(groups(load_paths(BASE,'valid')*3,64,seed))
    p,s,clock = prices(),settings(),shocks('mix',seq)
    base = max(r.finish for r in Drift(paths,p,s,None,clock,'take').run())
    rows = []
    for i,rule in enumerate(GRID+[Rule(end=e) for e in RENEW]):
        e = Slots(paths,p,s,clock,rule)
        r = e.run()
        span = max(x.finish for x in r)
        rows.append(dict(seed=seed,i=i,**asdict(rule),span=span,ref=base,ratio=base/span,
                         end_ms=fmean(x.end_ms for x in r),earlier=e.tally['earlier'],later=e.tally['later']))
    return rows


def lock(out,jobs):
    if (manifest(BASE)!=get(LOCK)['old_data'] or len(load_paths(BASE,'valid'))!=24 or
            digest(OLD/'model.json')!='9e9c4299affe40222f8c8bbbe6d85e60ab6f1328c6567b2249c08db1e9b4cedb' or
            digest(OLD/'audit.json')!='27532a68754cfe012a13c11e704f7f63828a776bd6b6fc7aa38e9ce0e466da8c'):
        raise ValueError('Archived calibration inputs changed')
    with ProcessPoolExecutor(min(jobs,16)) as pool:
        rows = [r for group in pool.map(choose,range(1341,1357)) for r in group]
    to_csv(out/'tune.csv',rows)
    score = [fmean(x['ratio'] for x in rows if x['i']==i) for i in range(len(GRID)+len(RENEW))]
    b = max(range(len(GRID)),key=score.__getitem__)
    e = max(range(len(RENEW)),key=lambda i:score[len(GRID)+i])
    arms = variants(GRID[b],RENEW[e])
    print('validation',score,'locked',arms['both'],flush=True)
    files = (ROOT/'ops/design.md',Path('simulator/slots.py'),Path('simulator/drift.py'),
             Path('simulator/little_race.py'),Path('simulator/engine.py'),Path('simulator/edge_next.py'),
             Path('tools/slots.py'),Path('tools/slot_summary.py'),OLD/'model.json',LOCK,DEFAULT_LUT,COST)
    obj = dict(arms={k:asdict(v) for k,v in arms.items()},reference=REFERENCE,score=score,
               cases=CASES,seeds=SEEDS,validation=manifest(BASE),pairs=contrasts(arms),
               inputs={str(f):digest(f) for f in files})
    put(out/'lock.json',obj)
    return get(out/'lock.json')


def init(lock):
    global P,S,PATHS,REF,ARMS,BASE_END
    P,S,PATHS = prices(),settings(),load_paths(FRESH,'test')
    BASE_END = P.base_end
    REF = get(OLD/'model.json')['bins'],lock['reference']
    ARMS = {a:Rule(**rule) for a,rule in lock['arms'].items()}


def audit(e,rows,paths):
    billed = 0
    span = max(r.finish for r in rows)
    for r,p,at in zip(rows,paths,arrivals(len(paths)),strict=True):
        if not (r.plan.path is p and r.arrival==at<r.first<=r.finish and r.delivered==len(p.target)
                and r.wan_bytes==r.plan.prompt+8*r.sent+12*r.rounds
                and r.lan_bytes==r.plan.prompt+8*r.delivered+4*(r.rounds+r.stops+e.bills[r.rid])+12*r.uploads
                and 0<=r.matched<=r.used<=r.offered<=r.uploads<=r.calls<=5*(r.rounds-1)
                and r.sent>=r.rounds>=1 and r.take<=r.available<=r.rounds-1 and not r.waits):
            raise ValueError('Wrong output, request or traffic bill')
        billed += r.sent-r.matched
    if any(v.scheduled+e.vacation[k]>span+1e-6 for k,v in e.devices.items()):
        raise ValueError('GPU oversubscribed')
    physical = sum(n*b for n,b in e.devices['edge0'].histogram.items())
    cloud = sum(n*b for n,b in e.devices['cloud'].histogram.items())
    t = e.tally
    if not (billed==physical==cloud+sum(t['more'+str(i)] for i in range(3))
            and cloud==sum(x.rounds for x in rows)==len(paths)+t['nonfirst']
            and t['ext_matches']<=t['extensions']==t['long_rows']+t['fifth']
            and sum(e.bills)==t['grants']<=t['eligible'] and t['long_cap']==t['grants']+t['initial_long']
            and t['long_rows']<=t['long_cap'] and e.peak==len(paths) and e.tokens==sum(len(p.target) for p in paths)):
        raise ValueError('Incomplete cohort or forward bill')


def run(job):
    case,seed,arm = job
    n,kind,fee,scale = CASES[case]
    P.base_end = BASE_END*scale
    requests,waves = [],[]
    for w,(paths,seq) in enumerate(groups(PATHS,n,seed)):
        clock = shocks(kind,seq)
        e = Slots(paths,P,S,clock,ARMS[arm],reference=REF,fee=fee)
        rows = e.run()
        audit(e,rows,paths)
        if case=='mix' and arm=='take':
            baseline = Drift(paths,P,S,None,clock,'take',fee=fee).run()
            if [(r.finish,r.first,r.calls,r.sent,r.rounds) for r in rows]!=[
                    (r.finish,r.first,r.calls,r.sent,r.rounds) for r in baseline]:
                raise ValueError('Baseline instrument perturbation')
        requests.extend(rows)
        tag = repr((seq,clock,arrivals(n),fee,scale,[(x.index,x.temp) for x in paths]))
        row = dict(case=case,seed=seed,arm=arm,wave=w,n=n,trace=hashlib.sha256(tag.encode()).hexdigest()[:20],
                   span=max(x.finish for x in rows),tokens=e.tokens,edge_ms=e.devices['edge0'].scheduled,
                   cloud_ms=e.devices['cloud'].scheduled,edge_batches=e.launches,
                   cloud_batches=sum(e.devices['cloud'].histogram.values()),accepts=sum(x.accepts for x in e.states))
        row.update({k:sum(getattr(r,k) for r in rows) for k in REQ})
        row.update({k:e.tally[k] for k in FIELDS})
        waves.append(row)
    def total(k):
        return sum(w[k] for w in waves)
    t = total('tokens')
    if t!=16275 or len(requests)!=128:
        raise ValueError('Invalid panel size')
    summary = dict(case=case,seed=seed,arm=arm,tps=1000*t/total('span'),
                   ttft=_p95([x.first-x.arrival for x in requests]),p95=_p95([x.latency for x in requests]),
                   mean=fmean(x.latency for x in requests),edge_forwards128=128*(total('sent')-total('matched'))/t,
                   accept=100*total('accepts')/total('sent'),more_length=total('sent')/total('rounds'),
                   reach=100*total('long_rows')/total('nonfirst'),more=100*(total('sent')-total('matched')-total('rounds'))/total('checks'))
    for k in REQ+FIELDS+('edge_ms','cloud_ms','edge_batches','cloud_batches'):
        if k.endswith(('_ms','_wait','_bytes')):
            summary[k] = total(k)/128
        else:
            summary[k+'128'] = 128*total(k)/t
    return summary,waves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=16)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    lockfile = lock(out,args.jobs)
    if manifest(FRESH)!=get(OLD/'audit.json')['test']:
        raise ValueError('Archived evaluation panel changed')
    old = {r['prompt_id'] for r in get(BASE/'inputs.json')}
    if old.intersection(r['prompt_id'] for r in get(FRESH/'inputs.json')):
        raise ValueError('Prompt overlap')
    arms = lockfile['arms']
    jobs = [(c,s,a) for c in CASES for s in SEEDS for a in arms]
    per,seen = [],{}
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(lockfile,)) as pool:
        with (out/'waves.csv').open('x',newline='') as f:
            import csv
            for i,(agg,waves) in enumerate(pool.map(run,jobs),1):
                if i==1:
                    writer = csv.DictWriter(f,fieldnames=list(waves[0]))
                    writer.writeheader()
                for row in waves:
                    k = row['case'],row['seed'],row['wave']
                    sig,methods = seen.setdefault(k,(row['trace'],set()))
                    if sig!=row['trace'] or row['arm'] in methods:
                        raise ValueError('Unpaired run')
                    methods.add(row['arm'])
                writer.writerows(waves)
                per.append(agg)
                if i%(len(arms)*len(SEEDS))==0:
                    print('done',agg['case'],i,len(jobs),flush=True)
    if not all(methods==set(arms) for _,methods in seen.values()):
        raise ValueError('Incomplete comparison')
    to_csv(out/'per_seed.csv',per)
    means,changes = summarize(per,lockfile['pairs'])
    to_csv(out/'means.csv',means)
    to_csv(out/'comparison.csv',changes)
    for r in changes:
        if r['case']=='mix':
            print(r['arm'],r['base'],*[round(r[k],3) for k in ('tps','lo','hi','wins','ttft','p95','end_ms')])
    files = ('tune.csv','lock.json','per_seed.csv','waves.csv','means.csv','comparison.csv')
    put(out/'audit.json',dict(hashes={k:digest(out/k) for k in files},panel=manifest(FRESH),
        jobs=len(jobs),paired=len(seen),waves=len(seen)*len(arms),draws=4000))


if __name__=='__main__':
    main()
