"""Main loop against fake models: the text must equal plain greedy decoding, and the three clocks must agree."""
import hashlib, itertools, multiprocessing as mp, os, sys, time
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
V = 50

def h(*x): return int.from_bytes(hashlib.blake2b(repr(x).encode(), digest_size=8).digest(), "big") / 2**64
def target(ctx): return int(h("t", tuple(ctx[-6:]), len(ctx)) * V)
class Cache:
    def __init__(self): self.ids = []
    def get_seq_length(self): return len(self.ids)
    def crop(self, n): assert 0 <= n <= len(self.ids); self.ids = self.ids[:n]
class Fake:
    """Next token = target with probability `agree`, a function of the whole cached context, so a wrong cache changes the text."""
    def __init__(self, seed, agree, ms=0.0): self.seed, self.agree, self.ms = seed, agree, ms
    def one(self, ctx):
        c = tuple(ctx[-6:]); t = target(ctx); return t if h(self.seed, c, len(ctx)) < self.agree else (t + 1 + int(h(self.seed, "w", c) * (V - 1))) % V
    def warm(self, **which): pass
    def step(self, ids, cache, keep, feats=False):
        t = time.perf_counter(); cache = cache or Cache(); assert ids and keep <= len(ids); full = cache.ids + list(ids); cache.ids = full
        got = [self.one(full[:len(full) - keep + i + 1]) for i in range(keep)]
        if feats: got = [got[-1], 6 * h(self.seed, "m", tuple(full[-6:]), len(full)), 2.0]
        while (time.perf_counter() - t) * 1e3 < self.ms: pass
        return got, cache
    def check(self, ids, out): return [(i, 1.0) for i in range(len(out)) if self.one(ids + out[:i]) != out[i]]

def ar(ids, n):
    s = list(ids)
    for _ in range(n):
        s.append(target(s))
        if s[-1] in core.EOS: break
    return s[len(ids):]
P = {k: (-.5, .8, .1) for k in ("E", "M", "S", "Tl", "Te")}
SPECS = [("T", 7, 5, 0, .6, "B", 0), ("T", 4, 0, 0, 1, "B", 0), ("T", 7, 7, 0, .6, "A", 0), ("T", 10, 4, 0, .2, "-", 0), ("T", 5, 3, 0, .8, "B", .5), ("E", 8, 0, 3, .8, "B", 0), ("E", 1, 0, 0, 1, "-", 0),
         ("S", 9, 0, 0, .6, "B", 0), ("M", 6, 0, 1, .4, "B", 0), ("M", 12, 0, 2, .8, "B", .7), ("M", 12, 0, 2, .8, "-", 0)]
NET = dict(up=9.0, down=3.0, lan=.3, mbps=200.0); PACE = dict(end=lambda w, n: .6, edge=lambda w, n: 1.0 + .05 * n, small_edge=lambda w, n: .4); CLOUD = 4.0
def make(): return Fake("t", 1.0, CLOUD)
def make_small(): return Fake("e", .7)

@pytest.fixture(scope="module")
def conn():
    a, b = mp.get_context("spawn").Pipe(); p = mp.get_context("spawn").Process(target=core.cloud_loop, args=(b, make, make_small), daemon=True); p.start(); assert a.recv() == "ready"
    yield a
    a.send(("stop",)); p.join(5)
def runners(ae=.75, am=.9): return dict(small=Fake("e", ae), edge=Fake("m", am))
def prompt(k, n=12): return [int(h("p", k, i) * V) for i in range(n)]

@pytest.mark.parametrize("spec", SPECS, ids=str)
@pytest.mark.parametrize("trace", [False, True])
def test_text(conn, spec, trace):
    for k, (ae, am) in enumerate([(.75, .9), (.3, .5), (1, 1), (0, 0)]):
        ids = prompt(k); r = core.generate(ids, runners(ae, am), conn, spec, P, core.Net(**NET), 48, PACE, trace); assert r["output"] == ar(ids, 48)
        assert sum(x["a"] + 1 for x in r["rounds"]) >= 48; conn.send(("check", ids, r["output"])); assert conn.recv() == []

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_eos(conn, spec):
    for k in range(4):
        ids = prompt(k); full = ar(ids, 60)
        try: core.EOS = (full[17],); want = ar(ids, 60); r = core.generate(ids, runners(), conn, spec, P, core.Net(**NET), 60, PACE); assert r["output"] == want and want[-1] == full[17]
        finally: core.EOS = ()

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_trace_matches_live(conn, spec):
    for k in range(3):
        ids = prompt(k); L = runners(); live = core.generate(ids, L, conn, spec, P, core.Net(**NET), 60, PACE); tr = core.generate(ids, L, conn, spec, P, core.Net(**NET), 60, trace=True)
        key = lambda r: [(tuple(x["parts"]), x["n"], x["a"], x["cloud"][0], x["tried"], x["hit"]) for x in r["rounds"]]; assert key(live) == key(tr)

def test_hits_and_misses_happen(conn):
    seen = [x["hit"] for s in SPECS if s[5] != "-" for x in core.generate(prompt(1), runners(), conn, s, P, core.Net(**NET), 60, trace=True)["rounds"] if x["tried"]]; assert True in seen and False in seen

def test_cloud_only(conn):
    ids = prompt(2)
    for spec in (None, (6, 0, .6), (4, 0, 1)): conn.send(("local", ids, 40, spec, P["E"])); assert conn.recv()["output"] == ar(ids, 40)

def test_net():
    n = core.Net(75, 25, 1, 20); assert n.out(10) == pytest.approx(75 + 108 * 8 / 20e3) and n.back() == pytest.approx(25 + 68 * 8 / 20e3)

class VConn(core.Oracle):
    """cloud process in virtual time"""
    def __init__(self, ids, y, clk, cloud): super().__init__(ids, y); self.clk, self.cloud, self.at = clk, cloud, 0.0
    def send(self, m): super().send(m); self.at = self.clk[0] + (m[3] + self.cloud(m[2]) + m[4] if m[0] == "verify" else 0); self.reply = (*self.reply[:2], self.cloud(m[2])) if m[0] == "verify" else 0.0
    def poll(self, s=0): return s > 0 or self.clk[0] >= self.at
    def recv(self): self.clk[0] = max(self.clk[0], self.at); return self.reply
def virtual(monkeypatch, ids, y, L, spec, net, limit, times):
    """core.generate on a clock that only moves by the given call and network times"""
    clk = [0.0]; monkeypatch.setattr(core, "ready", lambda conn, s: True); monkeypatch.setattr(core, "now", lambda: clk[0]); monkeypatch.setattr(core, "wait_until", lambda t: clk.__setitem__(0, max(clk[0], t))); e = lambda w, n: times["edge", w](n)
    return core.generate(ids, L, VConn(ids, y, clk, times["cloud", "verify"]), spec, P, net, limit, dict(end=lambda w, n: times["end", w](n), edge=e, small_edge=e))

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_oracle_trace_equals_cloud_trace(conn, spec):
    for k in range(3):
        ids = prompt(k); y = ar(ids, 50); a, b = (core.generate(ids, runners(), c, spec, P, core.Net(**NET), 50, trace=True) for c in (conn, core.Oracle(ids, y))); assert a["output"] == b["output"] == y
        assert [c[:4] for c in a["calls"]] == [c[:4] for c in b["calls"]] and [(r["n"], r["a"], r["cloud"][0], r["hit"]) for r in a["rounds"]] == [(r["n"], r["a"], r["cloud"][0], r["hit"]) for r in b["rounds"]]

def test_nothing_is_drafted_beyond_the_limit_or_eos():
    for spec in SPECS:
        for n in range(1, 12):
            ids = prompt(3); r = core.generate(ids, runners(1, 1), core.Oracle(ids, ar(ids, n)), spec, P, core.Net(), n, trace=True); assert r["output"] == ar(ids, n); pos = 0
            for x in r["rounds"]: assert pos + x["n"] + 1 <= n; pos += x["a"] + 1
            assert pos == n
    with pytest.raises(ValueError, match="at least two"): core.generate([1], runners(), core.Oracle([1], [1]), SPECS[0], P, core.Net(), 1, trace=True)
