"""Price one more paid Edge forward. Replay labels stay outside the policy."""
from dataclasses import dataclass
from functools import lru_cache
from math import prod

from .drift import Drift, LINKS
from .edge_commit import label, predict
from .windows import EOS, LIMIT


FAMILIES = ('prob','wan','queue','bucket','history')
ARMS = ('take','fixed','gate','wait',*FAMILIES,'frozen','quick','patient','peek')


def bins(paths):
    """A strong probability reference with a bucket per 0.1 cumulative risk and temperature."""
    hist = {str(v):[[0,0] for _ in range(31)] for v in (0.,.8)}
    for p in paths:
        for t in range(1,len(p.target)):
            risk = 0.
            for m in range(1,min(10,LIMIT-t-1)):
                risk += 1-p.draft[t][m-1][1]
                pair = hist[str(float(p.temp))][min(30,int(10*risk))]
                pair[0] += label(p,t,m)
                pair[1] += 1
    return {temp:[(hits+.5)/(n+1) for hits,n in vec] for temp,vec in hist.items()}


class Scores:
    def __init__(self,model):
        self.model = model
        self.cached = lru_cache(maxsize=65536)(self._compute)

    def evaluate(self,prefix,remaining,temp):
        # JSON replays retain list pairs inside an immutable outer tuple.
        return self.cached(tuple(map(tuple,prefix)),remaining,temp)

    def _compute(self,prefix,remaining,temp):
        risk = sum(1-q for _,q in prefix)
        bucket = self.model['bins'][str(float(temp))][min(30,int(risk*10))]
        if any(token==EOS for token,_ in prefix):
            bucket = 0.
        return (predict(self.model['logit'],prefix,remaining,temp),bucket,
                prod(q for _,q in prefix))


def cost(net,edge_history,cloud_history,queued,*,wan_only=False):
    """Relative cost of the next Edge step in units of expected time per token.

    Reference: 11 ms/Edge, 95 ms/WAN+Cloud, four calls / four tokens.
    Scale only the threshold, never the marginal probability itself.
    """
    rtt = LINKS[net][1]
    if wan_only:
        edge,cloud = 11.,45.
    else:
        # Smooth batch boundaries, retaining 25% weight on recent sojourn time.
        pressure = min(2.,queued/16.)
        edge = .75*10*(1+pressure)+.25*min(50.,edge_history)
        cloud = cloud_history
    ratio = (4+95/11)/(4+(cloud+rtt)/edge)
    return max(.60,min(1.55,ratio)),edge,cloud+rtt


@dataclass(frozen=True,slots=True)
class Point:
    rid: int
    t: int
    m: int
    time: float
    temp: float
    net: str
    users: int
    queued: int
    risk: float
    p: float
    bucket: float
    product: float
    adapted: float
    pressure: float
    edge: float
    round_ms: float
    old: bool
    new: bool


class Next(Drift):
    """All policies except peek are functions of paid history only.

    With observe_points, record the decisions visited by TAKE. A fork locates a
    fixed state on that same path before forcing SEND or MORE-THEN-SEND.
    """
    def __init__(self,paths,prices,settings,scores,shock,arm,cutoffs,*,lag=100.,
                 observe_points=False,fork=None,record=False):
        if arm not in ARMS or ((observe_points or fork is not None) and arm!='take'):
            raise ValueError('Unplanned arm or fork')
        base = {'gate':'gate','quick':'gate','wait':'wait'}.get(arm,'take')
        super().__init__(paths,prices,settings,None,shock,base,lag=lag,record=record)
        self.rule,self.scores,self.cutoffs = arm,scores,cutoffs
        self.observe_points,self.fork = observe_points or fork is not None,fork
        self.points = []
        self.moment = self.outcome = None
        self.force_end = None
        self.request_bias = [0.]*len(paths)
        self.pending = [[] for _ in paths]
        self.patient = [False]*len(paths)
        self.checked = self.continued = 0

    def tagged(self,r,link,size,callback,tag):
        if self.rule=='patient' and link=='lan_down' and size>4:
            self.patient[r.rid] = self.active>48
            if self.patient[r.rid]:
                # Use the old WAIT quota at confirmation, not a future arrival.
                self.arm = 'wait'
                try:
                    return super().tagged(r,link,size,callback,tag)
                finally:
                    self.arm = 'take'
        return super().tagged(r,link,size,callback,tag)

    def choose(self,r):
        if self.rule=='patient' and self.patient[r.rid] and self.active>48:
            self.arm = 'wait'
            try:
                return super().choose(r)
            finally:
                self.arm = 'take'
        return super().choose(r)

    def confirmed(self,r,n):
        if self.rule=='history' or self.observe_points:
            # Only supervised if the extra token was actually paid and sent.
            # k > m+1 iff that opportunity yielded an extra committed token.
            buf = self.pending[r.rid]
            if buf:
                residual = sum(int(r.k>m+1)-p for m,p in buf)/len(buf)
                self.request_bias[r.rid] = .8*self.request_bias[r.rid]+.2*residual
                buf.clear()
        if self.fork is not None:
            point,action = self.fork
            if (r.rid,r.slot.t)==(point.rid,point.t):
                if self.moment is None or self.outcome is not None or r.m!=point.m+int(action):
                    raise ValueError('Bad branch length or unmatched intervention')
                self.outcome = (r.m,r.k,self.now)
        super().confirmed(r,n)

    def more(self,r,prefix,remaining):
        t,m = r.slot.t,len(prefix)
        if self.force_end==(r.rid,t,m):
            self.force_end = None
            return False
        if not t or m>=min(10,remaining-1):
            return False
        self.checked += 1
        act = self.decide(r,prefix,remaining)
        self.continued += act
        return act

    def decide(self,r,prefix,remaining):
        st = self.states[r.rid]
        t,m = r.slot.t,len(prefix)
        if self.rule=='fixed':
            return st.risk<.55
        if self.rule=='peek':  # information sensitivity only
            return bool(label(r.plan.path,t,m))
        net,users,_ = self.observe(r)
        original = st.risk<self.settings[net,users].threshold
        match = self.fork is not None and (r.rid,t,m)==(self.fork[0].rid,self.fork[0].t,self.fork[0].m)
        if self.rule in ('gate','wait','take') and (not self.observe_points or self.moment is not None) and not match:
            return original
        temp = r.plan.path.temp
        p,bucket,product = self.scores.evaluate(prefix,remaining,temp)
        adjusted = min(1.,max(0.,p+.5*self.request_bias[r.rid])) if p else 0.
        queued = len(self.devices['edge0'].queue)
        pressure,e,c = cost(net,self.ecost,self.ccost,queued,wan_only=self.rule=='wan')
        if self.observe_points or match:
            point = Point(r.rid,t,m,self.now,temp,net,users,queued,st.risk,p,bucket,product,adjusted,
                          pressure,e,c,original,p>pressure*self.cutoffs['queue'])
            if match:
                expected,action = self.fork
                # Replay includes identical revealed residuals through this decision.
                if self.moment is not None or point!=expected:
                    raise ValueError('Divergent decision state')
                self.moment = point
                if action:
                    self.force_end = (r.rid,t,m+1)
                return action
            self.points.append(point)
            if original:
                self.pending[r.rid].append((m,p))
            return original
        family = 'queue' if self.rule in ('quick','patient','frozen') else self.rule
        if self.rule in ('frozen','prob'):
            pressure = 1.
        score = bucket if family=='bucket' else adjusted if family=='history' else p
        result = score>self.cutoffs[family]*pressure
        if result and family=='history':
            self.pending[r.rid].append((m,p))
        return result
