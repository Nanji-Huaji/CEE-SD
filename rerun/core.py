"""Three-tier and two-tier speculative decoding with pre-drafting. Greedy, token IDs only, one request.

A policy is (kind, g, h, free, risk, mode, gate):
  kind  T: end drafts, edge checks and extends | E: end drafts | M: edge model drafts | S: small model drafts on the edge GPU
  g, h  cap of the first drafter / of the edge extension;  free: first tokens exempt from the stopping rule
  risk  stop once 1 - prod(predicted acceptance) > risk (the triggering token is kept); 1 = never stop
  mode  "-" no pre-drafting | "A" only the end works ahead (T) | "B" the whole next block is prepared
  gate  pre-draft only if the predicted probability that the cloud accepts every drafted token sent is at least this
No method drafts more than the output limit still allows, or past an end-of-sequence token.
"""
import math, time
EOS = ()                                                                       # set by the caller for real models
now = lambda: time.perf_counter() * 1e3
def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n
def prob(coef, margin, entropy): return 1 / (1 + math.exp(-max(-700.0, coef[0] + coef[1] * margin + coef[2] * entropy)))
# Waiting never sleeps: after 100 ms asleep the CPU needs some 20 ms more for the next model call, a cost per round that is not real.
def wait_until(t):
    while now() < t: pass
def ready(conn, s):
    t = now() + s * 1e3
    while not conn.poll():
        if now() > t: return False
    return True
class Cancel(Exception): pass
def get(conn, s=900):
    """recv that does not hang for ever when the other side stalls (if it dies, recv raises EOFError)"""
    if not ready(conn, s): raise TimeoutError("No reply from the cloud process")
    return conn.recv()

class Node:
    """A model with a KV cache that rolls itself back to the longest prefix shared with the requested sequence.
    log entries: [tier, what, width, length of the sequence, ms, start, ms before pacing].
    pace(what, width) -> ms makes every call last as long as on the emulated device."""
    def __init__(self, runner, tier, log, pace=None): self.r, self.tier, self.log, self.pace, self.cache, self.ids = runner, tier, log, pace, None, []
    def run(self, seq, keep, what, feats=False):
        n = min(lcp(self.ids, seq), len(seq) - keep)
        if n < 0: raise ValueError("Need more tokens than requested predictions; prompts have at least two")
        if n < len(self.ids): self.cache.crop(n)
        t = now(); got, self.cache = self.r.step(seq[n:], self.cache, keep, feats); self.ids = list(seq); own = now() - t
        if self.cache.get_seq_length() != len(seq): raise RuntimeError("cache does not match the sequence")
        if self.pace and what != "prefill": wait_until(t + self.pace(what, len(seq) - n))
        self.log.append([self.tier, what, len(seq) - n, len(seq), now() - t, t, own]); return got

class Net:
    """ms; WAN round trip + queue split into the two directions, serialisation at `mbps`"""
    def __init__(self, up=75.0, down=25.0, lan=1.0, mbps=20.0): self.up, self.down, self.lan, self.b = up, down, lan, 8e-3 / mbps
    def out(self, n): return self.up + (68 + 4 * n) * self.b
    def back(self): return self.down + 68 * self.b

def cloud_loop(conn, make, make_small=None):
    """Runs in its own process, so that verification and local drafting overlap."""
    global EOS
    r = make(); small = make_small() if make_small else None; node = None; r.warm(draft=False)
    if small: small.warm(check=False)
    EOS = getattr(r, "eos", EOS); conn.send("ready")
    while True:
        m = get(conn, math.inf)
        if m[0] == "stop": return
        if m[0] == "start": node = Node(r, "cloud", []); node.run(m[1], 1, "prefill"); conn.send(node.log[-1][4])
        elif m[0] == "verify":
            _, seq, k, up, down = m; t = now(); wait_until(t + up); y = node.run(seq, k, "verify"); t = now(); wait_until(t + down); conn.send((y, node.log[-1][2], node.log[-1][4]))
        elif m[0] == "check":
            if hasattr(r, "guard"): r.guard.check()
            conn.send(r.check(*m[1:])); node = None
        elif m[0] == "local": conn.send(cloud_only(r, small, *m[1:]))

def cloud_only(r, small, ids, limit, spec, coef):
    """Reference inside the cloud: spec None = auto-regressive, else (cap, free, risk) with the small model on the same GPU."""
    log = []; big = Node(r, "cloud", log); big.run(ids[:-1], 1, "prefill"); seq = list(ids); rounds = []
    if spec: d = Node(small, "cloud", log); d.run(ids[:-1], 1, "prefill")
    t0 = now()
    while True:
        room = limit - (len(seq) - len(ids)) - 1; s = draft(d, seq, min(spec[0], room), spec[1], spec[2], coef, "draft", lambda: None)[0] if spec else []
        y = big.run(seq + s, len(s) + 1, "verify"); a = lcp(s, y); seq += s[:a] + [y[a]]; rounds.append([len(s), a]); out, end = clip(seq[len(ids):], limit)
        if end: return dict(output=out, ms=now() - t0, rounds=rounds, calls=log)

class Oracle:
    """Stands in for the cloud process when its output y is already known, to record complete traces without the cloud model."""
    def __init__(self, ids, y): self.n0, self.y = len(ids), y
    def send(self, m):
        if m[0] == "verify": k = m[2]; p = len(m[1]) - k + 1 - self.n0; self.reply = ((self.y[p:p + k] + [-1] * k)[:k], k, 0.0)
        else: self.reply = 0.0
    def poll(self, s=0): return True
    def recv(self): return self.reply

def clip(out, limit):
    out = out[:limit]; e = next((i for i, t in enumerate(out) if t in EOS), None)
    return (out[:e + 1], True) if e is not None else (out, len(out) >= limit)

def draft(node, seq, cap, free, risk, coef, what, stop):
    """tokens, predicted probability that all of them are accepted, features"""
    out = []; feats = []; alive = judged = 1.0
    for j in range(cap):
        stop(); t, m, e = node.run(seq + out, 1, what, True); out.append(int(t)); feats.append((m, e)); q = prob(coef, m, e); alive *= q
        if j >= free: judged *= q
        if out[-1] in EOS or risk < 1 and 1 - judged > risk: break
    return out, alive, feats

def generate(ids, L, conn, spec, P, net, limit=160, pace={}, trace=False):
    """L: runners {"edge", "small"[, "extra": what S drafts with, else "small"]}; P: predictor coefficients by kind, "Tl"/"Te" for the two tiers of T.
    trace=True: no network, no pacing and nothing is cancelled, so the record is complete and can be re-timed for any device."""
    kind, g, h, free, risk, mode, gate = spec; tri = kind == "T"; log = []; rounds = []; n0 = len(ids); pc = {} if trace else pace
    edge = Node(L.get("extra", L["small"]) if kind == "S" else L["edge"], "edge", log, pc.get("small_edge" if kind == "S" else "edge")); end = Node(L["small"], "end", log, pc.get("end")); D = end if kind == "E" else edge
    conn.send(("start", ids[:-1])); prefill = get(conn)
    for u in [edge] * (kind != "E") + [end] * (kind in "ET"): u.run(ids[:-1], 1, "prefill")
    def lan():
        t = now(); log.append(["lan", "hop", 0, n0, 0.0 if trace else net.lan, t, 0.0])
        if not trace: wait_until(t + net.lan)
    def first(seq, stop): return draft(end, seq, min(g, limit - (len(seq) - n0) - 1), 0, risk, P["Tl"], "draft", stop)
    def block(seq, stop, pre=None):
        """next block to send: tokens, predicted survival, (first draft, accepted by the edge, extension)"""
        room = limit - (len(seq) - n0) - 1                                     # the verification itself adds one token
        if room <= 0: return [], 1.0, (0, 0, 0)
        if not tri: s, al, _ = draft(D, seq, min(g, room), free, risk, P[kind], "draft", stop); return s, al, (len(s), 0, 0)
        if pre is None: lan(); pre = first(seq, stop)
        d, _, f = pre; lan(); stop(); v = edge.run(seq + d, len(d) + 1, "check"); a = lcp(d, v); s = d[:a] if a and d[a - 1] in EOS else (d[:a] + [v[a]])[:room]; al = math.prod(prob(P["E"], *q) for q in f[:a]); x = []
        if s[-1] not in EOS and len(s) < room and h: x, ax, _ = draft(edge, seq + s, min(h, room - len(s)), 0, risk, P["Te"], "draft", stop); al *= ax
        return s + x, al, (len(d), a, len(x))
    seq = list(ids); ready = half = None; t0 = now(); done = False
    while not done:
        i0 = len(log); send, al, parts = ready or block(seq, lambda: None, half); i1 = len(log); n = len(send); ready = half = None; reply = []
        conn.send(("verify", seq + send, n + 1, 0 if trace else net.out(n), 0 if trace else net.back()))
        def judge():
            if not reply: reply.append(get(conn))
            y = reply[0][0]; a = lcp(send, y); return a, send[:a] + [y[a]]
        guess = None; tried = mode != "-" and al >= gate and len(seq) - n0 + n + 2 < limit and not set(send) & set(EOS)
        def stop():
            if trace: return
            if not reply and conn.poll(): judge()
            if reply and (guess is None or judge()[1] != send + [guess]): raise Cancel
        if tried:
            try:
                if mode == "A": lan()
                stop(); guess = int((end if mode == "A" else D).run(seq + send, 1, "guess", True)[0]); nxt = seq + send + [guess]
                if guess in EOS: raise Cancel
                if mode == "A": half = first(nxt, stop)
                else: ready = block(nxt, stop)
            except Cancel: ready = half = None
        a, new = judge(); hit = (ready or half) is not None and new == send + [guess]
        if not hit: ready = half = None
        rounds.append(dict(parts=parts, n=n, a=a, cloud=[reply[0][1], reply[0][2]], block=[i0, i1], pre=[i1, len(log)], tried=tried, hit=hit, **(dict(send=send) if trace else {}))); seq += new; out, done = clip(seq[n0:], limit)
    return dict(output=out, kind=kind, complete=trace, ms=now() - t0, prefill=prefill, rounds=rounds, calls=[[a, b, c, n - n0, round(d, 3), round(e - t0, 3), round(o, 3)] for a, b, c, n, d, e, o in log])
