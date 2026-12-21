"""Wall-clock counterfactuals with a fixed finite arrival schedule, not closed-loop TPS."""
from dataclasses import dataclass
import heapq
import random

from .engine import Config
from .little_race import LittleRace, select
from .protocol import Forward, Packet
from .windows import LIMIT
from .drift_value import gain

LINKS = {'r10':(20,10), 'r50':(20,50), 'r150':(20,150), 'slow':(1,50)}
STATIC = ('fixed4','risk','static','hold','lock','edge0','nominal')
ONLINE = ('refresh','live','take','wait','edge','both','gate')
ARMS = STATIC+ONLINE
EDGE_ONLY = ('fixed4','risk','hold','live','edge','edge0','clair')
MODEL = ('lock','edge','edge0','both')
TABLE = ('static','refresh','nominal')
WAIT = ('wait','both','lock')


def arrivals(n):
    return tuple(0. if i==0 else 250. if i<8 else 550. if i<32 else 950. for i in range(n))


@dataclass(frozen=True)
class Shock:
    kind: str
    net: tuple
    speed: tuple
    offsets: tuple
    epoch: float = 800.

    def network(self,ms):
        if self.kind not in ('wan','mix'):
            return 'r50'
        return self.net[int((ms+self.offsets[0])//self.epoch)%len(self.net)]

    def scale(self,ms,user):
        if self.kind not in ('end','mix'):
            return 1.
        return self.speed[int((ms+self.offsets[1]+137*user)//(1.25*self.epoch))%len(self.speed)]

    def blocked(self,ms,device):
        cloud = device=='cloud'
        if self.kind not in ('mix','cloud' if cloud else 'edge'):
            return 0.
        # Non-preemptive external reservations: service in flight never stops.
        elapsed = (ms+self.offsets[3 if cloud else 2])%(740. if cloud else 590.)
        return max(0.,(140. if cloud else 110.)-elapsed)


def shocks(kind,seed,epoch=800.):
    if kind not in ('still','edge','cloud','end','wan','mix'):
        raise ValueError(kind)
    g = random.Random(seed)
    net = list(LINKS)
    speed = [.75,1.,1.25]
    g.shuffle(net)
    g.shuffle(speed)
    return Shock(kind,tuple(net),tuple(speed),tuple(g.randrange(500) for _ in range(4)),epoch)


@dataclass(slots=True)
class State:
    initial: tuple | None = None
    route: tuple | None = None
    risk: float = 0.
    sent_at: float = 0.
    sent_rtt: float = 0.
    changes: int = 0
    net_changes: int = 0
    speed_changes: int = 0
    delay: float = 0.
    marginal: int = 0
    continues: int = 0
    bonus: int = 0
    accepts: int = 0
    inner: int = 0


def cell(net,scale,active):
    u = 1 if active<=4 else 8 if active<=20 else 32 if active<=48 else 64
    return net,u,scale


class Drift(LittleRace):
    """Separate environment clock from the delayed telemetry available to decisions.

    Every user owns one request. Known future arrivals are only in the event heap;
    decisions see edge-resident and queued users after their LAN handshakes.
    """
    def __init__(self,paths,prices,settings,model,shock,arm,*,fee=.5,lag=100.,
                 threshold=.7,record=False):
        if arm not in ARMS+('clair',) or lag<0 or fee<0:
            raise ValueError('Invalid drift experiment')
        cfg = Config(users=len(paths),requests=len(paths),batch=16,cloud_kv=24576)
        super().__init__(paths,cfg,prices,settings['r50',1].policy,threshold,'take',record=record)
        self.deck = list(reversed(paths))
        self.arm,self.shock,self.settings,self.model = arm,shock,settings,model
        self.lag,self.fee = lag,fee
        self.active = self.peak = 0
        self.states = [State() for _ in paths]
        self.ecost,self.ccost = 9.,15.
        self.park = {}
        self.vacation = {'cloud':0.,'edge0':0.}
        self.actions = [] if record else None

    def new_slot(self,t):
        s = super().new_slot(t)
        # Client and edge agree before setup that first send is always one ID.
        if not t or t==LIMIT-1:
            s.cap = 0
        return s

    def little(self,r,s):
        if not s.cap:
            return
        self.prices.end_ms = self.prices.base_end*self.shock.scale(self.now,r.user)
        self.extra = self.fee/self.prices.end_ms
        super().little(r,s)

    def observe(self,r):
        time = max(0.,self.now-self.lag)
        return cell(self.shock.network(time),self.shock.scale(time,r.user),self.active)

    def setup(self,r,_):
        self.active += 1
        self.peak = max(self.peak,self.active)
        st = self.states[r.rid]
        st.initial = st.route = (cell('r50',1.,self.cfg.users) if self.arm=='nominal'
                                 else self.observe(r))
        super().setup(r,_)

    def send(self,r,packet,callback):
        if packet.link.startswith('lan'):
            return super().send(r,packet,callback)
        # Snapshot actual link at submission. In-flight work is not retimed.
        bw,rtt = LINKS[self.shock.network(self.now)]
        begin = max(self.now,self.lanes.get(packet.link,0.))
        serial = packet.size*.008/bw
        delay = rtt*packet.delay
        self.lanes[packet.link] = begin+serial
        r.wan_bytes += packet.size
        r.link_wait += begin-self.now
        r.wire_ms += serial+delay
        if packet.link=='wan_up':
            st = self.states[r.rid]
            st.sent_at = self.now
            st.sent_rtt = LINKS[self.shock.network(max(0.,self.now-self.lag))][1]
        self.schedule(begin+serial+delay,callback,r,packet.deliver)

    def wake(self,name):
        del self.park[name]
        self.dirty.add(name)

    def dispatch(self,name):
        dev = self.devices[name]
        if not dev.busy and dev.queue:
            if name in self.park:
                return
            blocked = self.shock.blocked(self.now,name)
            if blocked>1e-7:
                self.park[name] = self.now+blocked
                self.vacation[name] += blocked
                self.schedule(self.now+blocked,self.wake,name)
                return
        starting = name=='edge0' and not dev.busy
        super().dispatch(name)
        if starting and dev.busy:
            self.launched,self.predicted = self.now,self.ecost

    def confirmed(self,r,_):
        st = self.states[r.rid]
        st.accepts += r.a
        st.bonus += int(r.k==r.m+1)
        if r.slot.t:
            # Past end-to-end response residual; no instantaneous cloud queue read.
            residual = self.now-st.sent_at-st.sent_rtt
            self.ccost = .9*self.ccost+.1*max(10.,min(125.,residual))
        if r.slot.t+r.k==r.plan.tokens:
            self.active -= 1
        super().confirmed(r,_)

    def tagged(self,r,link,size,callback,tag):
        if link=='lan_down' and size>4:
            old,nxt,k = tag
            if nxt:
                st = self.states[r.rid]
                # The cap/skip bit is inside the 4-byte confirmation control word.
                live = self.observe(r)
                new = st.initial if self.arm in STATIC else live
                st.changes += new!=st.route
                st.net_changes += new[0]!=st.route[0]
                st.speed_changes += new[2]!=st.route[2]
                st.route = new
                net,u,scale = new
                rule = self.settings[net,u]
                if self.arm in EDGE_ONLY or (self.arm in TABLE and rule.route[scale]=='FF'):
                    nxt.cap = 0
                elif self.arm in TABLE or self.arm in WAIT:
                    nxt.cap = min(nxt.cap,rule.policy.little)
                # The correction count k is known to the edge, not terminal state.
                st.delay = self.fee*max(0,k-1)
                if self.arm=='gate':
                    dev = self.devices['edge0']
                    free = self.cfg.batch-len(dev.queue)
                    if free>0 and all(other.edge_kv for other in dev.queue):
                        eta = (max(0.,self.launched+1.25*self.predicted-self.now) if dev.busy else 0.)
                        if eta<self.prices.base_end*scale+self.cfg.lan_rtt+st.delay:
                            nxt.cap = 0
        super().tagged(r,link,size,callback,tag)

    def enqueue(self,r,op):
        # Committed to an entire Little block? Do not join the GPU queue early.
        if op is None and self.arm in TABLE and r.slot.arrived<r.slot.cap:
            r.slot.waiting = True
            r.ready = self.now
            return
        super().enqueue(r,op)

    def choose(self,r):
        s = r.slot
        if self.arm not in WAIT or not s.cap:
            return s.arrived
        st = self.states[r.rid]
        net,u,scale = st.initial if self.arm=='lock' else self.observe(r)
        period = self.prices.base_end*scale
        start = s.latest if s.arrived else s.opened+self.cfg.lan_rtt+st.delay
        gains = self.settings[net,u].values[r.plan.path.temp]
        # Extra forward pressure makes saved edge calls more valuable. Bound
        # the correction: individual queue waits are shared across a batch.
        factor = 1. if self.arm=='lock' else min(1.6,self.ecost/9.)
        return select('value',s.arrived,s.cap,gains,max(0.,start+period-self.now)/factor,period/factor)

    def more(self,r,prefix,remaining):
        st = self.states[r.rid]
        m = len(prefix)
        if not r.slot.t or m>=min(10,remaining-1):
            return False
        if self.arm=='fixed4':
            return m<4
        if self.arm=='risk':
            return st.risk<self.threshold
        if self.arm=='clair':
            # This is the ONLY controller that can see future target agreement.
            p,t = r.plan.path,r.slot.t
            return t+m<len(p.target) and all(p.draft[t][i][0]==p.target[t+i] for i in range(m+1))
        net,u,_ = st.initial if self.arm in STATIC else self.observe(r)
        if self.arm not in MODEL:
            return st.risk<self.settings[net,u].threshold
        bw,rtt = LINKS[net]
        edge,cloud = (9.,15.) if self.arm in STATIC else (self.ecost,self.ccost)
        # Edge price is an observed service+queue estimate, WAN uses delayed RTT.
        value = gain(self.model,prefix,remaining,r.plan.path.temp,edge,cloud+rtt+(8*m+12)*.008/bw)
        st.marginal += 1
        st.continues += value>0
        return value>0

    def advance(self,r):
        if r.op.device=='cloud':
            self.send(r,Packet('wan_down',12),self.confirmed)
            return
        s,p = r.slot,r.plan.path
        t,l = s.t,s.picked
        base = p.prompt_len+t
        st = self.states[r.rid]
        if r.op.kv:
            self.ecost = .9*self.ecost+.1*min(80.,self.now-r.ready)
        local = p.draft[t]
        if r.edge_kv<base:
            i = 0
            while i<l and p.little[t][i][0]==local[i][0]:
                i += 1
            r.matched += i
            r.m = i+1
            st.risk = sum(1-local[j][1] for j in range(r.m))
            st.inner = i
        else:
            r.m += 1
            st.risk += 1-local[r.m-1][1]
        r.edge_kv = base+r.m-1
        if self.arm in TABLE:
            rule = self.settings[st.route[:2]]
            if l:
                # One iteration of Policy.act, after that forward has been paid.
                w = rule.policy.weights
                score = (w[0]-st.risk+w[1]*(1-local[r.m-1][1])+w[2]*(st.inner<l)
                         +w[3]*(r.m-2)/6+w[4]*(r.feedback-.6))
                again = r.m<min(st.inner+10,LIMIT-t-1) and score>0
            else:
                again = bool(t and r.m<min(10,LIMIT-t-1) and st.risk<rule.threshold)
        else:
            again = self.more(r,local[:r.m],LIMIT-t)
        if self.actions is not None:
            self.actions.append((r.rid,t,r.m,again,self.now))
        if again:
            self.enqueue(r,Forward('edge','decode',r.edge_kv,1))
        else:
            r.sent += r.m
            r.rounds += 1
            self.send(r,Packet('wan_up',8*r.m+(0 if t else r.plan.prompt)),self.verify)

    def run(self):
        if self.sent:
            raise RuntimeError('Single-use simulation')
        for user,at in enumerate(arrivals(len(self.plans))):
            self.schedule(at,self.arrive,user)
        while self.events:
            self.now = self.events[0][0]
            while self.events and self.events[0][0]==self.now:
                _,_,cb,args = heapq.heappop(self.events)
                cb(*args)
            for name in sorted(self.dirty):
                self.dispatch(name)
            self.dirty.clear()
        if (self.active or len(self.finished)!=len(self.plans) or self.park
                or any(d.used or d.queue or d.admission or d.busy for d in self.devices.values())):
            raise RuntimeError('Incomplete drain or KV leak')
        return sorted(self.finished,key=lambda r:r.rid)
