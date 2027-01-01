"""One costing rule for recorded and simulated runs: re-time a run on any devices, including overlap and cancellation."""
import numpy as np
from scipy.optimize import linprog
import core
from core import lcp, prob
def retime(run, times, net):
    """times[tier, what](width) -> ms for (end|edge, draft|check|guess) and (cloud, verify). Returns ms: latency, cloud, edge, end."""
    t = 0.0; busy = dict(cloud=0.0, edge=0.0, end=0.0, lan=0.0); calls = run["calls"]
    dur = lambda c: net.lan if c[0] == "lan" else times[c[0], c[1]](c[2])
    live = [c for c in range(len(calls)) if calls[c][0] != "warn"]; rounds = run["rounds"]
    for r in rounds:
        for i in range(*r["block"]):
            if calls[i][0] == "warn": continue
            d = dur(calls[i]); t += d; busy[calls[i][0]] += d
        c = times["cloud", "verify"](r["cloud"][0]); busy["cloud"] += c; back = t + net.out(r["n"]) + c + net.back()
        for i in range(*r["pre"]):
            if calls[i][0] == "warn": continue
            if t >= back and not r["hit"] and calls[i][0] != "lan": break      # the reply is checked before every model call
            d = dur(calls[i]); t += d; busy[calls[i][0]] += d
        t = max(t, back)
    return np.array([t, busy["cloud"], busy["edge"], busy["end"]])

class Ray:
    """Greedy continuations of one drafter from every prefix of the target output.
    pred/feat: next token and (margin, entropy) at each target prefix; tail[i]: continuation after a wrong token at i."""
    def __init__(self, target, rec, coef=None):
        self.y, self.pred, self.feat, self.tail = target, rec["pred"], rec["feat"], {int(k): v for k, v in rec["tail"].items()}; self.coef = coef
        self.end = [0] * len(target); e = len(target)
        for i in range(len(target) - 1, -1, -1):
            if self.pred[i] != target[i]: e = i
            self.end[i] = e                                                    # first wrong position at or after i; len(target) if none
    def at(self, pos, j):
        """j-th token drafted from prefix pos, with its features; None past the recorded tail"""
        i, e = pos + j, self.end[pos]
        if i < len(self.y) and i <= e: return self.pred[i], self.feat[i]
        if e >= len(self.y): return None
        k = i - e - 1; T = self.tail[e]; return (T["ids"][k], T["feat"][k]) if k < len(T["ids"]) else None
    def walk(self, pos, off, cap, free, risk, coef):
        ids = []; alive = 1.0
        for j in range(cap):
            v = self.at(pos, off + j)
            if v is None: ids += [-1] * (cap - j); break                       # beyond the output or the tail: charged, never accepted
            ids.append(v[0])
            if j >= free:
                alive *= prob(coef, *v[1])
                if risk < 1 and 1 - alive > risk: break
        return ids, alive
def simulate(y, rays, spec, P, limit=160):
    """Same record as core.generate(trace=True), from rays, including how many tokens each call has to catch up on.
    After a wrong guess the length of the discarded block is the policy's average."""
    kind, g, h, free, risk, mode, gate = spec; tri = kind == "T"; D = "end" if kind in "ET" else "edge"; ld = rays["edge" if kind == "M" else "extra" if kind == "S" and "extra" in rays else "small"]; le = rays["edge"]; pos = 0; plan = []; eos = set(core.EOS)
    def build(p):
        if not tri: s, al = ld.walk(p, 0, g, free, risk, P[kind]); return s, al, (len(s), 0, 0), lcp(s, y[p:])
        d = ld.walk(p, 0, g, 0, risk, P["Tl"])[0]; a = 0
        while a < len(d) and (v := le.at(p, a)) is not None and v[0] == d[a]: a += 1
        v = le.at(p, a); x, al = le.walk(p, a + 1, h, 0, risk, P["Te"]); return d[:a] + [v[0] if v else -1] + x, al, (len(d), a, len(x)), lcp(d, y[p:])
    while pos < len(y):
        s, al, parts, ad = build(pos); a = lcp(s, y[pos:]); plan.append((pos, s, al, parts, a, ad)); pos += a + 1
    mean = [max(k == 0, round(np.mean([p[3][k] for p in plan]))) for k in range(3)]; calls = []; rounds = []; carry = None
    have = dict(end=-1, edge=-1)                                               # correct output tokens in each cache; the prompt's last token is not cached
    first = lambda parts, w: [["lan", "hop", 0]] * tri + [[D, "draft", w]] + [[D, "draft", 1]] * (parts[0] - 1)
    edge = lambda parts, w: [["lan", "hop", 0], ["edge", "check", parts[0] + w]] + [["edge", "draft", 1]] * parts[2]
    late = lambda who, p: p - min(have[who], p - 1)
    for k, (p, s, al, parts, a, ad) in enumerate(plan):
        i0 = len(calls); n = len(s); hit = False
        if carry is None: calls += first(parts, late(D, p))
        if tri and carry != "B": calls += edge(parts, late("edge", p))
        i1 = len(calls); carry = None; have[D] = p + min(ad, parts[0] - 1)
        if tri: have["edge"] = p + (min(a, n - 1) if parts[2] else ad)
        tried = mode != "-" and al >= gate and p + n + 2 < limit and not set(s) & eos
        if tried:
            A = mode == "A"; src = ld if A or not tri else le; v = src.at(p + n, 0) if a == n and p + n < len(y) else None; stop = v is not None and v[0] in eos
            hit = v is not None and not stop and p + n < len(y) and v[0] == y[p + n] and k + 1 < len(plan); q = plan[k + 1][3] if hit else mean
            lag = n - min(parts[1], parts[0] - 1) if tri else 1                # what the end has not seen of the block just sent
            calls += [["lan", "hop", 0]] * A + [["end" if A else "edge" if tri else D, "guess", lag if A else 1]]
            if not stop: calls += [[D, "draft", 1]] * q[0] if A else first(q, lag + 1 if tri else 1) + (edge(q, 1) if tri else [])
            if hit: carry = mode
            else:
                if A or not stop: have[D] = p + a
                if tri and not A: have["edge"] = p + a
        rounds.append(dict(parts=parts, n=n, a=a, cloud=[n + 1, 0], block=[i0, i1], pre=[i1, len(calls)], tried=tried, hit=hit))
    return dict(output=y, rounds=rounds, calls=calls)

def margin(B, t):
    """smallest worst-resource excess of any mixture of rows B over policy t, in %; resources with t = 0 must be matched"""
    B, t = np.asarray(B, float), np.asarray(t, float); k = t > 0; n = len(B); A = np.c_[(B[:, k] / t[k]).T, -np.ones(k.sum())]; b = np.zeros(k.sum())
    if (~k).any(): A = np.r_[A, np.c_[B[:, ~k].T, np.zeros((~k).sum())]]; b = np.r_[b, np.zeros((~k).sum())]
    q = linprog(np.r_[np.zeros(n), 1], A_ub=A, b_ub=b, A_eq=[[1] * n + [0]], b_eq=[1], bounds=[(0, None)] * (n + 1), method="highs")
    return (100 * (q.x[-1] - 1), q.x[:-1]) if q.status == 0 else (float("inf"), None)
