"""FIFO-aware marginal continuation and paid Little quota renewal, without WAIT."""
from collections import Counter
from dataclasses import dataclass

from .drift import Drift
from .edge_next import cost
from .windows import LIMIT, EOS


def ahead(queue, batch, stop=None):
    """Complete launches before a cached row already in this FIFO or appended now.

    An isolated prefill breaks a run even if that run is not a full batch.
    Query width cannot bind here (<= 7 * 16). There is no WAIT or reordering.
    """
    done = tail = 0
    for row in queue:
        if row is stop:
            break
        if not row.edge_kv:
            done += 1 + (tail>0)
            tail = 0
        else:
            tail += 1
            if tail==batch:
                done += 1
                tail = 0
    else:
        if stop is not None:
            raise ValueError('Request is not in Edge FIFO')
    return done


def multiplier(blocks,bonus,discount):
    return 1+bonus if not blocks else max(.4,1-discount*blocks)


@dataclass(frozen=True)
class Rule:
    edge: str = 'base'
    end: str = 'three'
    bonus: float = 0.
    discount: float = 0.


RENEW = ('any','behind','eta')
CAPS = {'one':1,'three':3,'four':4,'five':5,'clip':5}


class Slots(Drift):
    """Same event loop as take; neither pending work nor future arrivals are inspected."""
    def __init__(self,paths,prices,settings,shock,rule,*,reference=None,fee=.5,record=False):
        super().__init__(paths,prices,settings,None,shock,'take',fee=fee,record=record)
        if (rule.edge not in ('base','batch','smooth','reference') or
                rule.end not in (*CAPS,*RENEW,'early') or self.cfg.batch_tokens<7*self.cfg.batch):
            raise ValueError('Unsupported window or batch')
        self.rule,self.reference = rule,reference
        self.tally = Counter()
        self.bills = [0]*len(paths)
        self.pending = {}
        self.launches = 0
        self.receipts = [] if record else None
        self.prior_cached = 10.

    def congestion(self,r,early=False):
        device = self.devices['edge0']
        if 'edge0' in self.park:
            return True
        if ahead(device.queue,self.cfg.batch,None if early else r):
            return True
        # No dev.until: use past service and the age of the current launch.
        if device.busy and (early or self.rule.end=='eta'):
            predicted = self.prior_cached-(self.now-self.launched)
            period = self.prices.base_end*self.observe(r)[2]
            return predicted >= (3.5 if early else .65)*period
        return False

    @staticmethod
    def cap(s,n):
        return min(n,max(1,LIMIT-s.t-2)) if 0<s.t<LIMIT-1 else 0

    def tagged(self,r,link,size,callback,tag):
        if link=='lan_down' and size>4:
            nxt = tag[1]
            if nxt is not None:
                end = self.rule.end
                quota = CAPS.get(end,3)
                if end=='early' and self.congestion(r,early=True):
                    quota = 5
                nxt.cap = self.cap(nxt,quota)
                self.tally['initial_long'] += nxt.cap>3
        super().tagged(r,link,size,callback,tag)

    def proposal(self,r,s):
        # A stale/late packet cannot renew an offer or spend the next round's grant.
        if r.slot is not s or s.picked>=0:
            return
        super().proposal(r,s)
        if s.arrived!=3 or self.cap(s,5)<=3:
            return
        self.tally['eligible'] += 1
        end = self.rule.end
        if end not in RENEW or (end!='any' and not self.congestion(r)):
            return
        # Only after the third upload has reached Edge can this grant be sent.
        # The terminal stopped at three. It resumes only at downlink delivery.
        assert s.cap==3 and s.started==3
        s.cap = self.cap(s,5)
        self.bills[r.rid] += 1
        self.tally['grants'] += 1
        self.tagged(r,'lan_down',4,self.resume,s)

    def resume(self,r,s):
        # A selection at Edge is not a cancellation until its packet arrives.
        if not s.cancelled:
            assert s.started==3 and s.cap>3
            self.little(r,s)

    def choose(self,r):
        l = super().choose(r)
        return min(3,l) if self.rule.end=='clip' else l

    def pick(self,r,l):
        s = r.slot
        if s.t:
            self.tally['nonfirst'] += 1
            self.tally['long_cap'] += s.cap>3
            self.tally['long_rows'] += l>3
            self.tally['fifth'] += l==5
            self.tally['extensions'] += max(0,l-3)
        super().pick(r,l)
        if s.t and not (l<=5 and 1<=r.op.q<=7):
            raise ValueError('Bad cached verification width')
        if self.receipts is not None:
            self.receipts.append((r.rid,s.t,self.now,s.cap,s.arrived,l,r.op.q))

    def more(self,r,prefix,remaining):
        m = len(prefix)
        if not r.slot.t or m>=min(10,remaining-1):
            return False
        st = self.states[r.rid]
        net,u,_ = self.observe(r)
        threshold = self.settings[net,u].threshold
        normal = st.risk<threshold
        queue = self.devices['edge0'].queue
        blocks = ahead(queue,self.cfg.batch)
        rule = self.rule
        if rule.edge=='reference':
            bins,cut = self.reference
            p = bins[str(float(r.plan.path.temp))][min(30,int(st.risk*10))]
            if any(token==EOS for token,q in prefix):
                p = 0.
            factor = cost(net,self.ecost,self.ccost,len(queue))[0]
            decision = p/factor>cut
        elif rule.edge=='smooth':
            fill = min(1.,len(queue)/self.cfg.batch)
            factor = 1+rule.bonus*(1-fill)-rule.discount*fill
            decision = st.risk<threshold*factor
        elif rule.edge=='batch':
            decision = st.risk<threshold*multiplier(blocks,rule.bonus,rule.discount)
        else:
            decision = normal
        cell = min(2,blocks)
        t = self.tally
        t['checks'] += 1
        t['check'+str(cell)] += 1
        t['prefill_extra'] += blocks>len(queue)//self.cfg.batch
        t['earlier'] += normal and not decision
        t['later'] += decision and not normal
        if decision:
            if r.rid in self.pending:
                raise ValueError('Overlapping continuation')
            self.pending[r.rid] = (self.launches,blocks,self.now)
            t['more'+str(cell)] += 1
        return decision

    def gpu_done(self,name,batch):
        if name=='edge0':
            self.launches += 1
            tally = self.tally
            # Instrumentation after billing. Compute fixed-membership extra cost
            # over a width-3 crop only, never apply that price to the scheduler.
            if batch[0].op.kv:
                width = max(r.op.q for r in batch)
                cropped = max(r.op.q-max(0,r.slot.picked-3) if r.edge_kv<r.plan.path.prompt_len+r.slot.t
                              else r.op.q for r in batch)
                self.prior_cached = .85*self.prior_cached+.15*(self.now-self.launched)
                if width!=cropped:
                    kv = max(r.op.kv for r in batch)
                    before = self.prices.latency(batch[0].op,len(batch),kv,cropped)
                    tally['wide_batches'] += 1
                    tally['pad_ms'] += (self.now-self.launched)-before
            for r in batch:
                if r.rid in self.pending:
                    prior,expected,when = self.pending.pop(r.rid)
                    if self.launches-prior-1!=expected or r.op.q!=1:
                        raise ValueError('Predicted and observed FIFO launch rank differ')
                    tally['elapsed'+str(min(2,expected))] += self.now-when
                if r.edge_kv<r.plan.path.prompt_len+r.slot.t and r.slot.picked>3:
                    p,t = r.plan.path,r.slot.t
                    matched = 0
                    while matched<r.slot.picked and p.little[t][matched][0]==p.draft[t][matched][0]:
                        matched += 1
                    tally['ext_matches'] += max(0,matched-3)
        super().gpu_done(name,batch)

    def run(self):
        rows = super().run()
        if self.pending or self.launches!=sum(self.devices['edge0'].histogram.values()):
            raise ValueError('Unfinished continuation')
        return rows
