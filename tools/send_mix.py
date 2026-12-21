"""Exploratory follow-up: split arrivals across two preselected drafting paths."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from simulator.engine import Config,Engine
from simulator.experiment import summarize
from tools import send_shortcut as sc
from tools.window_headroom import CELLS
from tools.window_rl import write
from tools.window_sweep import NETWORKS, OVERHEAD, SLO, TEST_SEEDS, VALID_SEEDS, digest, to_csv


class Split(Engine):
    """Set protocol at arrival, before any forward or packet, solely from rid."""
    def __init__(self, groups, config, prices, pattern, fee):
        if not pattern or any(arm not in groups for arm in pattern):
            raise ValueError('Missing path')
        base = groups[pattern[0]]
        self.pattern = pattern
        self.fee = fee
        self.bank = {}
        self.replays = {}
        for j,rep in enumerate(base):
            a = rep.plan
            forks = {arm:g[j] for arm,g in groups.items()}
            for arm,item in forks.items():
                b = item.plan
                if (b.index,b.temp,b.tokens,b.reserve,b.arm)!=(a.index,a.temp,a.tokens,a.reserve,arm):
                    raise ValueError('Unpaired requests')
                self.replays[id(b)] = item
            self.bank[id(a)] = forks
        super().__init__([r.plan for r in base],config,prices)

    def advance(self,req):
        if req.pos == 0:
            choice = self.pattern[req.rid % len(self.pattern)]
            req.plan = self.bank[id(req.plan)][choice].plan
        # C pays at each end forward. Both F/E pay the edge batch fee, E uses
        # fixed Little length. Changing the price here affects this dispatch only.
        self.prices.end_ms = self.prices.base_end + (self.fee if req.plan.arm=='C' else 0.)
        super().advance(req)


def init(folder, split):
    global PICKS
    sc.init(split)
    state = json.loads((folder/'frozen.json').read_bytes())
    if state['sources']!=sc.sources()['inputs_sha256']:
        raise ValueError('Changed route inputs')
    PICKS = {(r['net'],r['users']):r['picks'] for r in state['policies']}
    paths.cache_clear()


@lru_cache(maxsize=4)
def paths(cell,arm):
    return sc.deck(cell,PICKS[cell][{'E':'anchor','F':'F_risk','C':'C_risk'}[arm]])


def measure(cell,pattern,ids,seed,valid=False,fee=OVERHEAD):
    net,u = cell
    bw,rtt = NETWORKS[net]
    cfg = Config(users=u,batch=16,cloud_kv=24576,wan_mbps=bw,wan_rtt=rtt,seed=seed,
                 requests=144 if valid else 288,warmup=96)
    prices = sc.PRICES
    prices.edge_extra = fee
    programs = {arm:[paths(cell,arm)[j] for j in ids] for arm in sorted(set(pattern))}
    engine = Split(programs,cfg,prices,pattern,fee)
    result = engine.run()
    stats,_ = summarize(result,cfg,SLO)
    cohort = [engine.replays[id(r.plan)] for r in result.completed]
    rounds = sum(x.rounds for x in cohort)
    for r,x in zip(result.completed,cohort,strict=True):
        prompt = (r.plan.reserve-144)*8+(8 if r.plan.temp else 0)
        lan = prompt+x.little*8+(12*x.rounds if r.plan.arm=='C' else 4*x.rounds+8*r.delivered)
        if (r.plan.arm!=pattern[r.rid%len(pattern)] or r.wan_bytes!=prompt+8*x.sent+12*x.rounds
                or r.lan_bytes!=lan):
            raise ValueError('Bad path or accounting')
    stats.update(rounds128=128*rounds/stats['completed_tokens'],
                 wan_bytes128=128*sum(r.wan_bytes for r in result.completed)/stats['completed_tokens'],
                 mean_sent=sum(x.sent for x in cohort)/rounds)
    return stats


def validate(cell):
    baseline = PICKS[cell]['route']
    base = baseline['arm']
    trials = []
    for a,b in ('EF','EC','FC'):
        for pattern in (a+a+a+b, a+b, a+b+b+b):
            scores = [measure(cell,pattern,range(24),s,True)['system_tps'] for s in VALID_SEEDS]
            trials.append(dict(pattern=pattern,scores=scores))
    controls = [measure(cell,base,range(24),s,True)['system_tps'] for s in VALID_SEEDS]
    if controls!=baseline['scores']:
        raise ValueError('Single-path control mismatch')
    eligible = [r for r in trials if all(x>y*(1+sc.MARGIN) for x,y in zip(r['scores'],controls,strict=True))]
    selected = max(eligible,key=lambda q:fmean(q['scores']))['pattern'] if eligible else base
    return dict(net=cell[0],users=cell[1],base=base,controls=controls,trials=trials,selected=selected)


def init_replay(folder):
    global SELECTED
    init(folder.parent/'shortcut','test')
    frozen = json.loads((folder/'frozen.json').read_bytes())
    if frozen['source']!=digest(folder.parent/'shortcut/frozen.json'):
        raise ValueError('Changed route inputs')
    SELECTED = {(item['net'],item['users']):item for item in frozen['settings']}


def tps(net,u,ids,seed):
    pattern = SELECTED[net,u]['selected']
    return measure((net,u),pattern,ids,seed)['system_tps']


def test(cell):
    record = SELECTED[cell]
    top = max(record['trials'],key=lambda x:fmean(x['scores']))['pattern']
    options = [('mix_control',record['base']),('mix',record['selected']),('mix_forced',top)]
    return [dict(net=cell[0],strategy=label,pattern=pattern,seed=s,fee=OVERHEAD,
                 **measure(cell,pattern,range(96),s)) for label,pattern in options for s in TEST_SEEDS]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('root',type=Path)
    a.add_argument('--jobs',type=int,default=8)
    opt = a.parse_args()
    folder = opt.root/'mix'
    folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(opt.jobs,initializer=init,initargs=(opt.root/'shortcut','valid')) as pool:
        records = list(pool.map(validate,CELLS))
    write(folder/'frozen.json',dict(source=digest(opt.root/'shortcut/frozen.json'),settings=records))
    print([(r['net'],r['users'],r['selected']) for r in records])
    sha = digest(folder/'frozen.json')
    with ProcessPoolExecutor(opt.jobs,initializer=init_replay,initargs=(folder,)) as pool:
        rows = [r for group in pool.map(test,CELLS) for r in group]
    if sha!=digest(folder/'frozen.json'):
        raise ValueError('Changed selection')
    to_csv(folder/'test.csv',rows)


if __name__=='__main__':
    main()
