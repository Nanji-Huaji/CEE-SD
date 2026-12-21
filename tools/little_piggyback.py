"""Supplement: SKIP bit on a prior confirmation if the idle GPU guarantees dispatch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from simulator.experiment import _p95
from simulator.little_race import LittleRace, Offer, select
from tools import little_race as study


@dataclass(slots=True)
class Marked(Offer):
    suppressed: bool = False


class Predictor(study.Prices):
    def latency(self,first,batch,kv,q):
        # Estimate at launch using only the submitted shape, not dev.until.
        if first.device=='edge':
            self.predicted = self.lookup('edge','cached' if kv else first.kind,batch,kv,q)+self.edge_extra
        return super().latency(first,batch,kv,q)


def init(lock):
    study.init(lock)
    study.PRICES = Predictor(study.DEFAULT_LUT)
    study.PRICES.edge_extra = study.OVERHEAD


class Piggyback(LittleRace):
    guard = None

    def dispatch(self,name):
        dev = self.devices[name]
        starting = self.guard is not None and name=='edge0' and not dev.busy
        super().dispatch(name)
        if starting and dev.busy:
            self.deadline = self.now+self.prices.predicted*(1+self.guard)

    def new_slot(self,t):
        s = super().new_slot(t)
        return Marked(t,s.cap,s.opened)

    def tagged(self,r,link,size,callback,tag):
        if link=='lan_down':
            if size==4:
                if tag.suppressed:
                    # SKIP was already encoded on the downlink. No second packet.
                    assert tag.picked==0 and tag.started==0
                    r.stops -= 1
                    return
            else:
                _,nxt,_ = tag
                dev = self.devices[f'edge{r.edge}']
                if nxt and not dev.busy and not dev.queue:
                    # A resident about to become FIFO head, before any new event.
                    period = self.prices.end_ms
                    nxt.suppressed = select(self.mode,0,nxt.cap,self.values[r.plan.path.temp],
                                            self.cfg.lan_rtt+period,period)==0
                elif (nxt and self.guard is not None and dev.busy and len(dev.queue)<self.cfg.batch
                      and all(other.edge_kv for other in dev.queue)):
                    # FIFO + full token budget: this resident is in the NEXT batch.
                    assert self.mode=='take' and self.cfg.edges==1
                    nxt.suppressed = self.deadline-self.now < self.cfg.lan_rtt+self.prices.end_ms
        super().tagged(r,link,size,callback,tag)

    def little(self,r,s):
        if not s.suppressed:
            super().little(r,s)


def simulate(job):
    net,u,seed,arm = job
    cfg = study.config(net,u,seed)
    s = study.SETTINGS[net,u]
    prices = study.PRICES
    if arm=='F':
        plans = [study.single(p,'F',10,s['threshold']).plan for p in study.DATA]
        engine = study.Engine(plans,cfg,prices)
    else:
        label,_,guard = arm.partition('@')
        mode,_,extra = label.partition('-')
        engine = Piggyback(study.DATA,cfg,prices,study.Policy(**s['rl']),s['threshold'],mode,
                           values={float(k):v for k,v in s['values'].items()},extra=float(extra=='kv'))
        if guard:
            engine.guard = int(guard)/100
    res = engine.run()
    group = res.completed
    if arm!='F':
        for r in group:
            if (r.lan_bytes!=r.plan.prompt+8*r.delivered+4*(r.rounds+r.stops)+12*r.uploads
                    or r.wan_bytes!=r.plan.prompt+8*r.sent+12*r.rounds
                    or not r.used<=r.uploads<=r.calls):
                raise ValueError('Piggyback accounting error')
    tokens = sum(r.delivered for r in group)
    def norm(field):
        return 128*sum(getattr(r,field) for r in group)/tokens if arm!='F' else 0.
    return dict(net=net,users=u,scale=1.,arm=arm if arm=='F' else arm+'-bit',seed=seed,
                table=s['choices']['1.0'],system_tps=res.tokens_in_window*1000/(res.stop-res.start),
                p95_latency_ms=_p95([r.latency for r in group]),p95_ttft_ms=_p95([r.first-r.arrival for r in group]),
                calls128=norm('calls'),used128=norm('used'),extra128=norm('extra_kv'),
                end_ms=fmean(r.end_ms for r in group),lan_bytes=fmean(r.lan_bytes for r in group),
                wan_bytes=fmean(r.wan_bytes for r in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=12)
    args = parser.parse_args()
    lock = args.out/'frozen.json'
    if study.digest(lock)!='a3493d2978f67f1ce78e46fccf70bab08dcba583d3e7fa4d7aca3b88560c1b49':
        raise ValueError('Race calibration changed')
    with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(study.get(lock),)) as pool:
        for name,arms in [('piggyback',('F','take','value','take-kv','value-kv')),
                          ('early',('take@10','take@25','take@50','take-kv@10'))]:
            dest = args.out/(name+'.csv')
            if dest.exists():
                raise FileExistsError(dest)
            jobs = [(net,u,seed,arm) for net,u in study.CELLS for seed in study.TEST_SEEDS for arm in arms]
            rows = list(pool.map(simulate,jobs))
            study.to_csv(dest,rows)
            print(name,len(rows),flush=True)


if __name__=='__main__':
    main()
