"""Round-level Little cancellation on the existing closed-loop queue and link DES.

Only the terminal owns speculative Little state. The edge sees physically delivered
packets; the target path is used for verification, never for slot selection.
"""
from dataclasses import dataclass, replace

from .engine import Engine, Request
from .protocol import Forward, Packet
from .send_shortcut import width
from .windows import LIMIT


@dataclass(slots=True)
class Offer:
    # The object identity acts as (request id, round id), even for stale callbacks.
    t: int
    cap: int
    opened: float
    started: int = 0
    arrived: int = 0
    latest: float = 0.
    cancelled: bool = False   # terminal has received the cancellation
    picked: int = -1          # irrevocably selected by the edge
    waiting: bool = False


@dataclass(slots=True)
class Live(Request):
    op: Forward | None = None
    slot: Offer | None = None
    edge_kv: int = 0
    end_kv: int = 0
    feedback: float = .6
    m: int = 0
    k: int = 0
    a: int = 0
    rounds: int = 0
    sent: int = 0
    offered: int = 0
    used: int = 0
    matched: int = 0
    take: int = 0
    partial: int = 0
    available: int = 0
    waits: int = 0
    wait_ms: float = 0.
    calls: int = 0
    uploads: int = 0
    stops: int = 0
    cancelled_busy: int = 0
    extra_kv: int = 0
    queue_ms: float = 0.


def select(mode, n, cap, gains=None, until_next=0., period=0.):
    """Length, zero for skip, -1 to yield this slot and retry on next packet."""
    if mode=='cancel':
        return n if n==cap else 0
    if mode=='take':
        return n
    if mode!='value':
        raise ValueError(mode)
    best = max(range(n+1), key=gains.__getitem__)
    for future in range(n+1,cap+1):
        delay = until_next+(future-n-1)*period
        if gains[future]-delay>gains[best]:
            return -1
    return best


class LittleRace(Engine):
    """Reuse Engine's event loop, lanes, batching, admission and private users.

    `plans` are Paths rather than programs: which forward to bill cannot be
    known before executing a queue. Only closed-loop loads are supported.
    """
    def __init__(self, plans, cfg, prices, policy, threshold, mode, *, values=None,
                 limit=3, extra=0., fixed=False, record=False):
        if (cfg.rate or policy.dynamic_end or not 1<=limit<=3 or extra<0
                or mode not in ('async','full','take','cancel','value')
                or (mode=='value' and values is None) or cfg.batch_tokens<cfg.batch*6):
            raise ValueError('Invalid race configuration')
        super().__init__(plans,cfg,prices,record=record)
        self.mode = mode
        self.limit = policy.little if mode=='full' else limit
        self.values = values
        self.rules = [None]+[replace(policy,little=l) for l in range(1,self.limit+1)]
        self.threshold, self.extra, self.fixed = threshold, extra, fixed
        self.private_until = [0.]*cfg.users
        self.decisions = [] if record else None

    def arrive(self,user):
        if not self.deck:
            self.deck = self.plans.copy()
            self.order.shuffle(self.deck)
        p = self.deck.pop()
        r = Live(self.sent,user,user%self.cfg.edges,Plan(p),self.now)
        self.sent += 1
        self.last_arrival = self.now
        r.slot = self.new_slot(0)
        self.send(r,Packet('lan_up',r.plan.prompt,1),self.setup)
        if self.mode!='async':
            self.little(r,r.slot)

    def new_slot(self,t):
        return Offer(t,min(self.limit,max(1,LIMIT-t-2)),self.now)

    def setup(self,r,_):
        # Initial LAN handshake has the same price as in the static E/F controls.
        self.enqueue(r,None)

    def enqueue(self,r,op):
        r.ready, r.op = self.now, op
        key = 'cloud' if op and op.device=='cloud' else f'edge{r.edge}'
        dev = self.devices[key]
        if not (op.kv if op else r.edge_kv):
            if r.plan.reserve>dev.capacity:
                raise ValueError('KV pool too small')
            dev.admission.append(r)
            dev.admit(self.now)
        else:
            dev.queue.append(r)
        self.dirty.add(key)

    def little(self,r,s):
        if s.cancelled:
            return
        if self.private_until[r.user]>self.now:
            self.schedule(self.private_until[r.user],self.little,r,s)
            return
        # A call may finish after cancellation. Reserve its entire duration,
        # including across a request boundary, and do not start another early.
        extra = 0
        if not s.started:
            prefix = r.plan.path.prompt_len+s.t
            if s.t:
                # If still cold, the regular first-call fee covers the prompt.
                extra = max(0,prefix-max(r.plan.path.prompt_len,r.end_kv)-1)
                r.extra_kv += extra
            # The next terminal call cannot consume this KV until this one ends.
            r.end_kv = prefix
        duration = self.prices.end_ms*(1+self.extra*extra)
        s.started += 1
        r.calls += 1
        r.end_ms += duration
        self.private_until[r.user] = self.now+duration
        self.schedule(self.now+duration,self.little_done,r,s)

    def tagged(self,r,link,size,callback,tag):
        # Carry the request-local round handle without overloading token counts.
        self.send(r,Packet(link,size),lambda req,_:callback(req,tag))

    def little_done(self,r,s):
        if s.cancelled:
            return
        r.uploads += 1
        # 4 B tag (ordinal/round within request), 8 B ID. One FIFO per direction.
        self.tagged(r,'lan_up',12,self.proposal,s)
        if s.started<s.cap:
            self.little(r,s)

    def proposal(self,r,s):
        if r.slot is not s or s.picked>=0:
            return
        s.arrived += 1
        s.latest = self.now
        if s.waiting and (self.mode!='full' or s.arrived==s.cap):
            s.waiting = False
            r.wait_ms += self.now-r.ready
            self.enqueue(r,None)

    def cancel(self,r,s):
        s.cancelled = True
        if s.started and self.private_until[r.user]>self.now:
            r.cancelled_busy += 1

    def choose(self,r):
        s = r.slot
        if not s.t or self.mode=='async':
            return 0
        if self.mode=='full':
            assert s.arrived==s.cap
            return s.cap
        if self.mode!='value':
            return select(self.mode,s.arrived,s.cap)
        # Estimate from the last received token, or the last downlink. Do not
        # inspect the terminal GPU, unrevealed IDs or future event timestamps.
        period = self.prices.end_ms
        start = s.latest if s.arrived else s.opened+self.cfg.lan_rtt
        return select('value',s.arrived,s.cap,self.values[r.plan.path.temp],
                      max(0.,start+period-self.now),period)

    def dispatch(self,name):
        dev = self.devices[name]
        if name=='cloud' or dev.busy or not dev.queue:
            return super().dispatch(name)
        # Resolve only members which will actually fit THIS batch. All cached
        # edge queries have width <= 2+3. Isolated prefill must stay isolated.
        batch = []
        while dev.queue and len(batch)<self.cfg.batch:
            r = dev.queue[0]
            if batch and not r.edge_kv:
                break
            dev.queue.popleft()
            if r.op is None:
                s = r.slot
                l = self.choose(r)
                if self.decisions is not None:
                    self.decisions.append((r.rid,s.t,self.now,s.arrived,l))
                r.queue_ms += self.now-r.ready
                if l<0:
                    # Relinquish the batch slot; no head-of-line blocking.
                    assert s.arrived<s.cap and s.t
                    r.edge_wait += self.now-r.ready
                    r.waits += 1
                    r.ready = self.now
                    s.waiting = True
                    continue
                self.pick(r,l)
            batch.append(r)
            if not r.edge_kv:
                break
        # Hide the unresolved prefill behind this batch: it has no op yet.
        if batch:
            pending = dev.queue
            dev.queue = type(pending)(batch)
            super().dispatch(name)
            assert not dev.queue
            dev.queue = pending

    def pick(self,r,l):
        s = r.slot
        assert 0<=l<=s.arrived<=s.cap and s.picked<0
        s.picked = l
        if s.t:  # first send is fixed even if prefill queuing hid a whole block
            r.offered += s.arrived
            r.available += int(s.arrived>0)
        r.take += int(l>0)
        r.partial += int(0<l<s.cap)
        r.used += l
        if self.mode!='async' and s.arrived<s.cap:
            r.stops += 1
            self.tagged(r,'lan_down',4,self.cancel,s)
        prefix = r.plan.path.prompt_len+s.t
        r.op = Forward('edge','verify' if l else 'decode',r.edge_kv,prefix+l-r.edge_kv)

    def advance(self,r):
        # Called by the inherited gpu_done only after the billed forward.
        if r.op.device=='cloud':
            self.send(r,Packet('wan_down',12),self.confirmed)
            return
        s = r.slot
        p = r.plan.path
        t = s.t
        prefix = p.prompt_len+t
        if r.edge_kv<prefix:
            l = s.picked
            if l:
                _,i,m = self.rules[l].act(LIMIT-t,p.little[t][:l],p.draft[t],r.feedback)
                r.matched += i
            else:
                i = 0
            if not l or self.fixed:
                m = width(p.draft[t],LIMIT-t,10,self.threshold) if t else 1
            # m compiles a prefix-only stopping loop. Its length cannot affect
            # scheduling before the corresponding forwards have been paid.
            r.m = m
            r.edge_kv = prefix+min(i,m-1)
        else:
            r.edge_kv += 1
        if r.edge_kv<prefix+r.m-1:
            self.enqueue(r,Forward('edge','decode',r.edge_kv,1))
        else:
            assert r.edge_kv==prefix+r.m-1
            r.sent += r.m
            r.rounds += 1
            self.send(r,Packet('wan_up',8*r.m+(0 if t else r.plan.prompt)),self.verify)

    def verify(self,r,_):
        p = r.plan.path
        t = r.slot.t
        a = 0
        while a<r.m and t+a<len(p.target) and p.draft[t][a][0]==p.target[t+a]:
            a += 1
        r.a = a
        r.k = min(a+1,len(p.target)-t)
        prefix = p.prompt_len+t
        kv = prefix-1 if t else 0
        self.enqueue(r,Forward('cloud','verify',kv,prefix+r.m-kv,t+r.k==len(p.target)))

    def confirmed(self,r,_):
        old = r.slot
        t = old.t+r.k
        r.feedback = .7*r.feedback+.3*r.a/r.m
        r.edge_kv = min(r.edge_kv,r.plan.path.prompt_len+t-1)
        nxt = self.new_slot(t) if t<r.plan.tokens else None
        r.slot = nxt
        self.tagged(r,'lan_down',4+8*r.k,self.commit,(old,nxt,r.k))
        if nxt is None:
            name = f'edge{r.edge}'
            dev = self.devices[name]
            dev.release(r)
            dev.admit(self.now)
            self.dirty.add(name)
        elif self.mode=='full':
            nxt.waiting = True
            r.ready = self.now
        else:
            # Unlike the old FF baseline, the downlink is off the critical path.
            self.enqueue(r,None)

    def commit(self,r,payload):
        old,nxt,k = payload
        assert old.t==r.delivered
        if r.first is None:
            r.first = self.now
        r.delivered += k
        self.tokens += k
        if nxt is None:
            assert r.delivered==r.plan.tokens
            self.complete(r)
        elif self.mode!='async':
            # Only known committed IDs may extend the terminal's physical KV.
            # Inputs of an in-flight call are reusable only AFTER its busy period.
            p = r.plan.path
            common = 0
            while (common<min(k,old.started-1)
                   and p.little[old.t][common][0]==p.target[old.t+common]):
                common += 1
            if old.started:
                r.end_kv = p.prompt_len+old.t+common
            self.little(r,nxt)


class Plan:
    __slots__ = ('path','reserve','prompt','tokens','stream')

    def __init__(self,path):
        self.path = path
        self.reserve = path.prompt_len+144
        self.prompt = path.prompt_len*8+(8 if path.temp else 0)
        self.tokens = len(path.target)
        self.stream = False
