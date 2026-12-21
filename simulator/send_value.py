"""One further edge decode, not the best future length. Times in milliseconds.

For a fixed causal continuation rule, V[t,h] is the remaining service time
before Little starts a round at t, with h tokens missing from the edge KV.
The action delta uses V under that same rule for both successor states.
Only label construction can access Target. Controllers take local inputs only.
"""
import math
from dataclasses import dataclass

from .windows import LIMIT, EOS, decide


def committed(path,t,m):
    a=0
    while a<m and t+a<len(path.target) and path.draft[t][a][0]==path.target[t+a]:
        a+=1
    return min(a+1,len(path.target)-t)


def edges(path,rule):
    return [decide(rule,LIMIT-t,path.little[t],path.draft[t]) for t in range(len(path.target))]


def replay_actions(path,rule,at=None):
    """Reference actions, optionally intervening at a single visited round."""
    t=0
    actions=[]
    while t<len(path.target):
        l,i,m=decide(rule,LIMIT-t,path.little[t],path.draft[t])
        if at is not None and t==at[0]:
            m=at[1]
            if not i+1<=m<=max(i+1,min(i+10,LIMIT-t-1)):
                raise ValueError('Impossible intervention')
            at=None
        actions.append((l,i,m))
        t+=committed(path,t,m)
    if at is not None:
        raise ValueError('Round not reached')
    return actions


@dataclass(frozen=True,slots=True)
class Point:
    t: int
    l: int
    i: int
    m: int
    decision: str
    extra: int
    round_cost: float
    future_saved: float
    rounds_saved: int

    @property
    def gain(self):
        return self.future_saved-self.round_cost


def labels(path,rule,prices,bw,rtt,*,visited=True):
    """Exact no-contention labels; `visited=False` also covers off-rule states.

    m ranges from i+1 to the last position with *both* legal actions. On the
    observed panel, the current token may already trigger the baseline stop.
    If m+1 is affordable we force its computation even when it will be rejected.
    """
    n=len(path.target)
    acts=edges(path,rule)
    if rule.little_threshold:
        raise ValueError('Expected fixed end')
    reached=set()
    u=0
    while u<n:
        reached.add(u)
        u+=committed(path,u,acts[u][2])
    cost=[[0.]*3 for _ in range(n+1)]
    rounds=[0]*(n+1)
    lan,wan=.008/563,.008/bw
    points=[]
    for t in range(n-1,-1,-1):
        prefix=path.prompt_len+t
        l,i,ref=acts[t]
        need=(not visited or t in reached)
        bound=max(i+1,min(i+10,LIMIT-t-1))
        limit=(min(bound,ref+1) if visited else bound) if need else ref
        # Account for the fixed start of the round separately. Setup and
        # prompt bytes are common to both choices and cancel in their delta.
        first=l*(prices.end_ms+8*lan)+.317+rtt
        tail=0.
        prev=None
        for m in range(i+1,limit+1):
            if m>i+1:
                tail+=prices.lookup('edge','cached',1,prefix+m-2,1)+prices.edge_extra
            cloud=prices.lookup('cloud','cached' if t else 'verify',1,
                                prefix-1 if t else 0,m+1 if t else prefix+m)
            k=committed(path,t,m)
            h=2 if k==m+1 else 1
            now=tail+cloud+(8*m+12)*wan+(4+8*k)*lan
            future=cost[t+k][h]
            if m==ref:
                rounds[t]=1+rounds[t+k]
                for gap in ((1,2) if t else (0,)):
                    verify=prices.lookup('edge','cached' if t else 'verify',1,
                                         prefix-gap if t else 0,gap+l if t else prefix+l)
                    cost[t][gap]=first+verify+prices.edge_extra+now+future
            if prev is not None and need:
                old_k,old_now,old_future=prev
                action='stop' if m-1==ref else 'continue' if m-1<ref else 'off'
                points.append(Point(t,l,i,m-1,action,k-old_k,now-old_now,
                                    old_future-future,rounds[t+old_k]-rounds[t+k]))
            prev=k,now,future
    return points


def features(l,i,m,remaining,draft):
    """Only Draft's first m local draws are available before proposing m+1."""
    survival=1.
    risk=0.
    minimum=1.
    end=0.
    for j in range(m):
        token,q=draft[j]
        minimum=min(minimum,q)
        survival*=q
        risk+=1-q
        if token==EOS:
            end=1.
    width=m/10
    miss=float(i<l)
    near=min(1.,(remaining-m-1)/10)
    return (1.,survival,survival**2,q,minimum,risk,width,miss,near,end,
            survival*q,survival*width,survival*miss,survival*near,
            float(m==i+1),float(m==i+1)*miss,q*minimum)


def dot(w,x):
    return math.fsum(a*b for a,b in zip(w,x,strict=True))


def ridge(samples,penalty=.001):
    """Solve mean squared error + penalty * ||w[1:]||² via Cholesky."""
    if penalty<=0:
        raise ValueError('Expected positive penalty')
    count=0
    for x,y in samples:
        if not count:
            size=len(x)
            gram=[[0.]*size for _ in x]
            rhs=[0.]*size
        if len(x)!=size or x[0]!=1 or not math.isfinite(y):
            raise ValueError('Invalid value sample')
        for a,v in enumerate(x):
            row=gram[a]
            rhs[a]+=v*y
            for b in range(a+1):
                row[b]+=v*x[b]
        count+=1
    if count==0:
        raise ValueError('Empty fit')
    for a in range(size):
        if a:
            gram[a][a]+=penalty*count
        for b in range(a+1):
            v=gram[a][b]-sum(gram[a][k]*gram[b][k] for k in range(b))
            gram[a][b]=math.sqrt(v) if b==a else v/gram[b][b]
        rhs[a]=(rhs[a]-sum(gram[a][b]*rhs[b] for b in range(a)))/gram[a][a]
    for a in reversed(range(size)):
        rhs[a]=(rhs[a]-sum(gram[b][a]*rhs[b] for b in range(a+1,size)))/gram[a][a]
    return tuple(rhs),count


@dataclass(frozen=True,slots=True)
class ValuePolicy:
    cap: int
    coef: tuple
    scale: float
    adjust: tuple=(0.,)*9

    def __post_init__(self):
        if (not 1<=self.cap<=5 or len(self.coef)!=17 or len(self.adjust)!=9
                or not self.scale>0 or not all(math.isfinite(v) for v in (*self.coef,*self.adjust,self.scale))):
            raise ValueError('Invalid value policy')

    def estimate(self,l,i,m,remaining,draft):
        return dot(self.coef,features(l,i,m,remaining,draft))

    def act(self,remaining,little,draft,feedback):
        l=min(self.cap,max(1,remaining-2))
        i=0
        while i<l and little[i][0]==draft[i][0]:
            i+=1
        m=i+1
        while m<min(remaining-1,i+10):
            x=features(l,i,m,remaining,draft)
            w=self.adjust
            # Only the unadjusted regressor is interpreted as milliseconds.
            score=(dot(self.coef,x)/self.scale+w[0]+w[1]*(1-x[3])+w[2]*x[7]
                   +w[3]*(m-2)/6+w[4]*(feedback-.6))
            if score<=0:
                break
            m+=1
        return l,i,m
