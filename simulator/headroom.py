"""Window opportunity diagnostics, not a controller: oracle paths see the answer.

The causal risk probe and the counterfactual optimizers share only the path
format. Never pass a target to the online decisions or use oracle scores to
choose online parameters.
"""
from dataclasses import dataclass
from math import isclose

from .protocol import compile_trace
from .windows import LIMIT, Replay, Rule, decide


@dataclass(frozen=True, slots=True)
class Probe:
    # Stop once the sum of local uncertainty (1 - selected probability) passes
    # the budget. Zero keeps the original confidence rule, not an immediate stop.
    edge_budget: float = 0.
    end_budget: float = 0.
    penalty: float = 0.

    def __post_init__(self):
        if not all(0 <= v <= 5 for v in (self.edge_budget, self.end_budget, self.penalty)):
            raise ValueError('Invalid uncertainty budget')
        if self.penalty and not self.edge_budget:
            raise ValueError('Mismatch penalty needs a budget')


def local(rule, probe, remaining, little, draft):
    """Sequential actions; inspect only current proposal and earlier local draws."""
    lmax = min(5 if probe.end_budget else rule.little, max(1, remaining-2))
    risk = 0.
    for l in range(1, lmax+1):
        risk += 1-little[l-1][1]
        if probe.end_budget and risk >= probe.end_budget:
            break
    if not probe.edge_budget:
        return decide(Rule(l, rule.tail, 0., rule.draft_threshold), remaining, little, draft)
    i = 0
    while i < l and little[i][0] == draft[i][0]:
        i += 1
    m = i+1
    # The i matches and the correction are available together after verification.
    risk = sum(1-draft[j][1] for j in range(m)) + probe.penalty*(i < l)
    bound = min(remaining-1, m+9)
    while m < bound and risk < probe.edge_budget:
        risk += 1-draft[m][1]
        m += 1
    return l, i, m


def pack(path, actions, label):
    trace, widths = [], []
    t = 0
    for l, i, m in actions:
        a = 0
        while a < m and t+a < len(path.target) and path.draft[t][a][0] == path.target[t+a]:
            a += 1
        k = min(a+1, len(path.target)-t)
        trace.append((i, m, a, k, 0, 0))
        widths.append((l, m-i-1))
        t += k
    row = dict(arm='E', window=label, gen_ids=path.target, trace=trace,
               index=path.index, prompt_len=path.prompt_len, temp=path.temp)
    plan = compile_trace(row, round_windows=widths)
    return Replay(plan, len(trace), sum(l for l,_ in widths), sum(d for _,d in widths),
                  sum(d==0 for _,d in widths), sum(r[1] for r in trace), sum(r[0] for r in trace))


def causal(path, rule, probe):
    if rule.little_threshold or not rule.draft_threshold:
        raise ValueError('Expected a frozen send-only anchor')
    t, actions = 0, []
    while t < len(path.target):
        l,i,m = local(rule, probe, LIMIT-t, path.little[t], path.draft[t])
        actions.append((l,i,m))
        a = 0
        while a < m and t+a < len(path.target) and path.draft[t][a][0] == path.target[t+a]:
            a += 1
        t += min(a+1, len(path.target)-t)
    return pack(path, actions, 'risk')


def oracle(path, mode, anchor, prices, bandwidth, rtt, weights=(1.,1.)):
    """Shortest path over all admissible actions, incl. the edge KV gap.

    Exact isolated latency at unit weights. With concurrency these are only
    service-cost proxies: choose a proxy on validation, then run the full DES.
    ``prices`` must already include the decision fees used by the DES.
    """
    if mode not in ('end','edge','both') or anchor.little_threshold or not anchor.draft_threshold:
        raise ValueError('Need an oracle mode and a frozen send-only anchor')
    target = path.target
    n, p = len(target), path.prompt_len
    w_e, w_c = weights
    lan, wan = .008/563, .008/bandwidth
    prompt = p*8 + (8 if path.temp else 0)
    setup = .317 + prompt*(lan+wan)
    values = [[0.,0.,0.] for _ in range(n+1)]
    choices = {}
    for t in range(n-1,-1,-1):
        prefix = p+t
        gaps = (1,2) if t else (0,)
        lmax = min(5,max(1,LIMIT-t-2))
        ls = [min(anchor.little,lmax)] if mode=='edge' else range(1,lmax+1)
        draft, little = path.draft[t],path.little[t]
        # The following match lengths ARE privileged. They are used solely in
        # the offline diagnostic, including when a candidate was never sent.
        outer = 0
        while outer < min(15,n-t) and draft[outer][0]==target[t+outer]:
            outer += 1
        inner = 0
        while inner < lmax and draft[inner][0]==little[inner][0]:
            inner += 1
        cloud = [0.] + [w_c * prices.lookup('cloud', 'cached' if t else 'verify', 1,
                                           prefix-1 if t else 0, m+1 if t else prefix+m)
                        for m in range(1,16)]
        tail_ms = [0.]
        for j in range(14):
            cost = prices.lookup('edge','cached',1,prefix+j,1)+prices.edge_extra
            tail_ms.append(tail_ms[-1]+w_e*cost)
        best = {h:(float('inf'),) for h in gaps}
        for l in ls:
            i = min(inner,l)
            if mode=='end':
                # End can choose l with hindsight. The edge still has to apply
                # the original causal rule on this newly reached prefix.
                _,_,m0 = decide(Rule(l,anchor.tail,0.,anchor.draft_threshold),LIMIT-t,little,draft)
                ms = [m0]
            else:
                ms = range(i+1, max(i+1,min(i+10,LIMIT-t-1))+1)
            # The edge verification cost depends on l and the incoming gap,
            # not on the chosen tail, so minimize the rest once per l.
            continuation = (float('inf'),)
            for m in ms:
                k = min(m+1,outer+1,n-t)
                h2 = 2 if k==m+1 else 1
                fee = (tail_ms[m-1]-tail_ms[i] + cloud[m] + (8*m+12)*wan
                       + (4+8*k)*lan + values[t+k][h2])
                continuation = min(continuation,(fee,m,k,h2))
            fee,m,k,h2 = continuation
            const = fee + l*(prices.end_ms+8*lan) + .317 + rtt
            for h in gaps:
                verify = prices.lookup('edge','cached' if t else 'verify',1,
                                       prefix-h if t else 0, h+l if t else prefix+l)
                score = const + w_e*(verify + prices.edge_extra)
                best[h] = min(best[h],(score,l,i,m,k,h2))
        for h in gaps:
            values[t][h] = best[h][0]
            choices[t,h] = best[h][1:]
    t, h, actions = 0, 0, []
    while t < n:
        l,i,m,k,h = choices[t,h]
        actions.append((l,i,m))
        t += k
    return pack(path,actions,'oracle:'+mode), values[0][0]+setup


def check_isolated(replays, estimates, prices, bandwidth, rtt):
    """Independently price all selected unit-weight shortest paths."""
    from .engine import Config, Engine
    cfg = Config(users=1, requests=1, batch=16, cloud_kv=24576,
                 wan_mbps=bandwidth, wan_rtt=rtt)
    for rep,expected in zip(replays, estimates, strict=True):
        actual = Engine([rep.plan],cfg,prices).run().completed[0].latency
        if not isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-6):
            raise ValueError(f'Shortest path price differs from DES: {actual}, {expected}')
