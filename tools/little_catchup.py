"""Exploratory KV sensitivity between the flat and token-serial stress cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from tools import little_race as study
from tools.little_piggyback import Piggyback, init
from simulator.little_race import LittleRace
from simulator.experiment import _p95


FEES = (0.,.1,.5,1.,2.,5.,10.4906191)


def simulate(job):
    net,u,seed,arm,fee = job
    cfg = study.config(net,u,seed)
    s = study.SETTINGS[net,u]
    prices = study.PRICES
    cls = Piggyback if arm=='early' else LittleRace
    engine = cls(study.DATA,cfg,prices,study.Policy(**s['rl']),s['threshold'],
                 'take' if arm=='early' else arm,values={float(k):v for k,v in s['values'].items()},
                 extra=fee/prices.end_ms)
    if arm=='early':
        engine.guard = .1
    res = engine.run()
    group = res.completed
    for r in group:
        if abs(r.end_ms-prices.end_ms*r.calls-fee*r.extra_kv)>1e-6:
            raise ValueError('Catch-up bill changed')
    tokens = sum(r.delivered for r in group)
    def norm(field):
        return 128*sum(getattr(r,field) for r in group)/tokens
    return dict(net=net,users=u,arm=arm,seed=seed,fee=fee,system_tps=1000*res.tokens_in_window/(res.stop-res.start),
                p95_latency_ms=_p95([r.latency for r in group]),p95_ttft_ms=_p95([r.first-r.arrival for r in group]),
                calls128=norm('calls'),used128=norm('used'),extra128=norm('extra_kv'),
                end_ms=fmean(r.end_ms for r in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=12)
    args = parser.parse_args()
    from tools.little_report import EARLY, MAIN, EXTRA, read, pct
    out = args.out
    lock = study.get(out/'frozen.json')
    raw = read(out/'main.csv',MAIN,study.SCALES)
    raw.update(read(out/'stress.csv',EXTRA,[1.]))
    raw.update(read(out/'early.csv',EARLY,[1.]))
    rows,summary = [],[]
    jobs = [(n,u,i,a,x) for x in FEES[1:-1] for a in ('take','early','value')
            for n,u in study.CELLS for i in study.TEST_SEEDS]
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(lock,)) as pool:
        for row in pool.map(simulate,jobs):
            rows.append(row)
            raw[row['net'],row['users'],1.,(row['arm'],row['fee']),row['seed']] = row
    study.to_csv(out/'catchup.csv',rows)
    for fee in FEES:
        for arm in ('take','early','value'):
            key = (arm,fee)
            if fee in (0.,FEES[-1]):
                key = (('take' if arm=='early' else arm)+('-kv' if fee else '')
                       +('@10-bit' if arm=='early' else ''))
            def mean(n,u,a,k):
                return fmean(raw[n,u,1.,a,i][k] for i in study.TEST_SEEDS)
            result = dict(fee=fee,arm=arm)
            for k in study.METRICS:
                result[k] = fmean(pct(mean(n,u,key,k),mean(n,u,'async',k)) for n,u in study.CELLS)
            for k in ('calls128','used128','end_ms'):
                result[k] = fmean(mean(n,u,key,k) for n,u in study.CELLS)
            summary.append(result)
            print(fee,arm,*[round(result[k],3) for k in ('system_tps','calls128','used128','end_ms')])
    study.to_csv(out/'catchup_summary.csv',summary)


if __name__=='__main__':
    main()
