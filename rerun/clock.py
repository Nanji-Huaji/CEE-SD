"""One costing rule for recorded and simulated runs: re-time a run on any devices, including overlap and cancellation."""
import math
import numpy as np
from scipy.optimize import linprog
import core
from core import lcp, prob
def retime(run, times, net, own=()):
    """times[tier, what](width) -> ms for (end|edge, draft|check|guess) and (cloud, verify). Returns ms: latency, cloud, edge, end.
    Needs a complete record (trace or simulation). Calls that the new timing cancels are neither charged nor cached,
    so later calls on that tier have more tokens to catch up on.
    own: tiers whose calls were timed on the wanted device. They keep their own duration, corrected by the curve when the width changes."""
    if not run["complete"]: raise ValueError("A live run lacks the calls it cancelled; re-time a trace instead")
    t = 0.0; busy = dict(cloud=0.0, edge=0.0, end=0.0, lan=0.0); cached = dict(edge=-1, end=-1); calls = run["calls"]; p = 0
    def go(c):
        nonlocal t
        if c[0] == "lan": d = net.lan
        else:
            f = times[c[0], c[1]]; d = f(c[3] - min(cached[c[0]], c[3] - c[2])); cached[c[0]] = c[3]
            if c[0] in own: d *= c[4] / f(c[2])
        t += d; busy[c[0]] += d
    for r in run["rounds"]:
        for i in range(*r["block"]):
            if calls[i][1] != "prefill": go(calls[i])
        if run["kind"] == "T" and r["n"]:                                       # what each cache shares with the block that was sent
            d, a, x = r["parts"]; cached["end"] = min(cached["end"], p + min(a, d - 1))
            if not x: cached["edge"] = min(cached["edge"], p + a)
        p += r["a"] + 1
        c = r["cloud"][1] if "cloud" in own else times["cloud", "verify"](r["cloud"][0]); busy["cloud"] += c; back = t + net.out(r["n"]) + c + net.back()
        for i in range(*r["pre"]):
            if calls[i][0] != "lan" and t >= back:                              # the reply is checked before every model call
                if not r["hit"]: break
                if calls[i][1] == "guess":                                      # too late to guess: the next block is then drafted as usual
                    if calls[i - 1][0] == "lan" and i > r["pre"][0]: go(calls[i - 1])
                    continue
            go(calls[i])
        t = max(t, back)
    return np.array([t, busy["cloud"], busy["edge"], busy["end"]])

class Ray:
    """Greedy continuations of one drafter from every prefix of the target output.
    pred/feat: next token and (margin, entropy) at each target prefix; tail[i]: continuation after a wrong token at i."""
    def __init__(self, target, rec):
        self.y, self.pred, self.feat, self.tail = target, rec["pred"], rec["feat"], {int(k): v for k, v in rec["tail"].items()}
        if len(self.pred) != len(target) or len(self.feat) != len(target) or set(self.tail) != {i for i, (a, b) in enumerate(zip(self.pred, target)) if a != b}: raise ValueError("Ray does not belong to this target")
        self.end = [0] * len(target); e = len(target)
        for i in range(len(target) - 1, -1, -1):
            if self.pred[i] != target[i]: e = i
            self.end[i] = e                                                    # first wrong position at or after i; len(target) if none
    def at(self, pos, j):
        """j-th token this model writes on its own from prefix pos, with its features"""
        i, e = pos + j, self.end[pos]
        if i < len(self.y) and i <= e: return self.pred[i], self.feat[i]
        k = i - e - 1
        if e >= len(self.y) or k >= len(self.tail[e]["ids"]): raise LookupError("Ray too short")
        return self.tail[e]["ids"][k], self.tail[e]["feat"][k]
    def walk(self, pos, off, cap, free, risk, coef):
        """core.draft from the recorded continuation"""
        ids = []; feats = []; alive = judged = 1.0
        for j in range(cap):
            t, f = self.at(pos, off + j); ids.append(t); feats.append(f); q = prob(coef, *f); alive *= q
            if j >= free: judged *= q
            if t in core.EOS or risk < 1 and 1 - judged > risk: break
        return ids, alive, feats
def simulate(y, rays, spec, P, limit=160):
    """Same record as core.generate(trace=True), from rays. Exact for two-tier policies. For T, the block that is prepared after a wrong
    guess is not recorded and gets the policy's average length; use traces where that matters."""
    kind, g, h, free, risk, mode, gate = spec; tri = kind == "T"; D = "end" if kind in "ET" else "edge"; ld = rays["edge" if kind == "M" else "extra" if kind == "S" and "extra" in rays else "small"]; le = rays["edge"]; eos = set(core.EOS); room = lambda p: limit - p - 1
    def build(p):
        r = room(p)
        if r <= 0: return [], 1.0, (0, 0, 0), 0
        if not tri: s, al, _ = ld.walk(p, 0, min(g, r), free, risk, P[kind]); return s, al, (len(s), 0, 0), lcp(s, y[p:])
        d, _, f = ld.walk(p, 0, min(g, r), 0, risk, P["Tl"]); a = 0
        while a < len(d) and le.at(p, a)[0] == d[a]: a += 1
        s = d[:a] if a and d[a - 1] in eos else (d[:a] + [le.at(p, a)[0]] if a < r else d[:a]); al = math.prod(prob(P["E"], *q) for q in f[:a]); x = []
        if s[-1] not in eos and len(s) < r and h: x, ax, _ = le.walk(p, len(s), min(h, r - len(s)), 0, risk, P["Te"]); al *= ax
        return s + x, al, (len(d), a, len(x)), lcp(d, y[p:])
    pos = 0; plan = []
    while pos < len(y): s, al, parts, ad = build(pos); a = lcp(s, y[pos:]); plan.append((pos, s, al, parts, a, ad)); pos += a + 1
    mean = [max(k == 0, round(np.mean([p[3][k] for p in plan]))) for k in range(3)]; mean[1] = min(mean[:2]); calls = []; rounds = []; carry = None
    have = dict(end=-1, edge=-1)                                               # correct output tokens in each cache; the prompt's last token is not cached
    late = lambda who, p: p - min(have[who], p - 1)
    def first(p, parts, w):                                                    # calls are [tier, what, width, length]
        if tri: calls.append(["lan", "hop", 0, 0])
        for j in range(parts[0]): calls.append([D, "draft", 1 if j else w, p + j])
    def edge(p, parts, w):
        calls.append(["lan", "hop", 0, 0]); calls.append(["edge", "check", parts[0] + w, p + parts[0]])
        for j in range(parts[2]): calls.append(["edge", "draft", 1, p + parts[1] + 1 + j])
    for k, (p, s, al, parts, a, ad) in enumerate(plan):
        i0 = len(calls); n = len(s); hit = False
        if n:
            if carry is None: first(p, parts, late(D, p))
            if tri and carry != "B": edge(p, parts, late("edge", p))
            have[D] = p + min(ad, parts[0] - 1)
            if tri: have["edge"] = p + (min(a, n - 1) if parts[2] else ad)
        i1 = len(calls); carry = None; tried = mode != "-" and al >= gate and p + n + 2 < limit and not set(s) & eos
        if tried:
            A = mode == "A"; q = p + n + 1; r = room(q); known = True          # is the guess, or what follows it, recorded?
            if not tri: v = ld.at(p, n)[0]; nxt = (len(ld.walk(p, n + 1, min(g, r), free, risk, P[kind])[0]), 0, 0) if v not in eos else None
            elif A: known = a == n; v = ld.at(p + n, 0)[0] if known else None; nxt = (len(ld.walk(p + n, 1, min(g, r), 0, risk, P["Tl"])[0]), 0, 0) if known and v not in eos else (min(mean[0], r), 0, 0)
            else: v = le.at(p, n)[0]; nxt = (min(mean[0], r), *mean[1:])
            stop = known and v in eos; hit = known and not stop and a == n and p + n < len(y) and v == y[p + n]
            if hit: nxt = plan[k + 1][3]
            lag = n - min(parts[1], parts[0] - 1) if tri else 1                # what the end has not seen of the block just sent
            if A: calls.append(["lan", "hop", 0, 0])
            calls.append(["end" if A else "edge" if tri else D, "guess", lag if A else 1, p + n])
            if stop: pass
            elif A: calls.extend(["end", "draft", 1, q + j] for j in range(nxt[0]))
            else:
                first(q, nxt, lag + 1 if tri else 1)
                if tri: edge(q, nxt, 1)
            if hit: carry = mode
            else:
                if A or not tri or not stop: have[D] = p + a
                if tri and not A: have["edge"] = p + a
        rounds.append(dict(parts=parts, n=n, a=a, cloud=[n + 1, 0], block=[i0, i1], pre=[i1, len(calls)], tried=tried, hit=hit))
    return dict(output=y, kind=kind, complete=True, rounds=rounds, calls=calls)

def margin(B, t):
    """smallest worst-resource excess of any mixture of rows B over policy t, in %; resources with t = 0 must be matched"""
    B, t = np.asarray(B, float), np.asarray(t, float); k = t > 0; n = len(B); A = np.c_[(B[:, k] / t[k]).T, -np.ones(k.sum())]; b = np.zeros(k.sum())
    if (~k).any(): A = np.r_[A, np.c_[B[:, ~k].T, np.zeros((~k).sum())]]; b = np.r_[b, np.zeros((~k).sum())]
    q = linprog(np.r_[np.zeros(n), 1], A_ub=A, b_ub=b, A_eq=[[1] * n + [0]], b_eq=[1], bounds=[(0, None)] * (n + 1), method="highs")
    return (100 * (q.x[-1] - 1), q.x[:-1]) if q.status == 0 else (float("inf"), None)

def fastest(B, cloud, edge):
    """lowest latency of any mixture of rows B (latency, cloud, edge) whose average use stays within both budgets, and its weights"""
    B = np.asarray(B, float); q = linprog(B[:, 0], A_ub=B[:, 1:3].T, b_ub=[cloud, edge], A_eq=np.ones((1, len(B))), b_eq=[1], bounds=(0, None), method="highs")
    return (float(q.fun), q.x) if q.status == 0 else (float("inf"), None)
