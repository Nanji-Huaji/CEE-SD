"""Costing: hand-worked timelines, live latency against re-timing, ray simulation against a real trace, and the mixture margin."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import clock, core
from test_core import CLOUD, NET, P, PACE, SPECS, V, ar, conn, prompt, runners, virtual   # noqa: F401
N0 = core.Net(10, 5, 1, 1e12)
T = {("end", "draft"): lambda n: 2.0, ("end", "guess"): lambda n: 2.0, ("edge", "check"): lambda n: 4.0, ("edge", "draft"): lambda n: 3.0 + (n - 1), ("edge", "guess"): lambda n: 3.0, ("cloud", "verify"): lambda n: 20.0}
def rec(rounds, calls): return dict(rounds=rounds, calls=calls, complete=True, kind="M")
def rnd(n, block, pre, hit): return dict(n=n, a=n, parts=(n, 0, 0), cloud=[n + 1, 0], block=block, pre=pre, hit=hit)

def test_by_hand():
    c = [["lan", "hop", 0, 0], ["end", "draft", 1, 0], ["end", "draft", 1, 1], ["lan", "hop", 0, 0], ["edge", "check", 3, 2], ["edge", "draft", 1, 3]]
    assert clock.retime(rec([rnd(4, [0, 6], [6, 6], False)], c), T, N0) == pytest.approx([13 + 35, 20, 7, 4])
    pre = [["edge", "guess", 1, 1]] + [["edge", "draft", 1, 2 + i] for i in range(20)]; m = [["edge", "draft", 1, 0]]
    # a miss is cut at the first call boundary after the reply (35 ms): 12 calls of 3 ms; a hit runs to the end (63 ms)
    assert clock.retime(rec([rnd(1, [0, 1], [1, 22], False)], m + pre), T, N0) == pytest.approx([3 + 36, 20, 3 + 36, 0])
    assert clock.retime(rec([rnd(1, [0, 1], [1, 22], True)], m + pre), T, N0) == pytest.approx([3 + 63, 20, 3 + 63, 0])
    # the reply is back before the guess starts: no guess, and the first draft of the next block also takes in the last drafted token
    late = core.Net(-16, -5, 1, 1e12); assert clock.retime(rec([rnd(1, [0, 1], [1, 3], True)], m + pre), T, late) == pytest.approx([3 + 4, 20, 3 + 4, 0])
    with pytest.raises(ValueError): clock.retime(dict(rounds=[], calls=[], complete=False), T, N0)

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_retime_matches_live(conn, spec):
    times = {("end", "draft"): lambda n: .6, ("end", "guess"): lambda n: .6, ("cloud", "verify"): lambda n: CLOUD}; e = PACE["small_edge" if spec[0] == "S" else "edge"]
    for w in ("check", "draft", "guess"): times["edge", w] = lambda n, w=w: e(w, n)
    got = []; want = []
    for k in range(4):
        live = core.generate(prompt(k), runners(), conn, spec, P, core.Net(**NET), 80, PACE); tr = core.generate(prompt(k), runners(), conn, spec, P, core.Net(**NET), 80, trace=True)
        r = clock.retime(tr, times, core.Net(**NET)); got.append(r[0]); want.append(live["ms"])
    print(spec, "retimed/live", round(sum(got) / sum(want), 4)); assert sum(got) == pytest.approx(sum(want), rel=.06)

def random_times(g):
    def f(lo, hi): a, b = g.uniform(lo, hi), g.uniform(0, .15 * hi); return lambda n: a + b * (n - 1)
    d, e = f(.5, 8), f(2, 40); return {("end", "draft"): d, ("end", "guess"): d, ("edge", "draft"): e, ("edge", "guess"): e, ("edge", "check"): f(2, 40), ("cloud", "verify"): f(5, 60)}

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_retime_equals_virtual_clock(monkeypatch, spec):
    """every millisecond, over random devices and networks, including replies that arrive in the middle of any call"""
    g = np.random.default_rng(1); cut = 0
    for k in range(200):
        ids = prompt(k % 7); L = runners(*[(.75, .9), (.4, .6), (1, 1), (.9, .95)][k % 4]); n = int(g.integers(3, 60)); y = ar(ids, n); t = random_times(g); net = core.Net(g.uniform(0, 80), g.uniform(0, 30), g.uniform(0, 3), 20)
        try:
            if k % 3 == 0: core.EOS = (y[-1],); y = ar(ids, n)
            tr = core.generate(ids, L, core.Oracle(ids, y), spec, P, net, n, trace=True); v = virtual(monkeypatch, ids, y, L, spec, net, n, t); monkeypatch.undo(); assert v["output"] == y == tr["output"]
            s = lambda tier: sum(c[4] for c in v["calls"] if c[0] == tier and c[1] != "prefill"); assert clock.retime(tr, t, net) == pytest.approx([v["ms"], sum(r["cloud"][1] for r in v["rounds"]), s("edge"), s("end")], abs=.0005 * len(v["calls"]) + .01); cut += len(v["calls"]) < len(tr["calls"])
        finally: core.EOS = ()
    assert cut > 0 or spec[5] == "-" or spec[6] > .5

def rays(y, ids, L, tail=31):
    out = {}
    for k, r in L.items():
        seq = ids + y; f = lambda s: r.step(s, None, 1, True)[0]; pred = []; feat = []; tails = {}
        for i in range(len(y)):
            t, m, e = f(seq[:len(ids) + i]); pred.append(t); feat.append((m, e))
            if t != y[i]:
                s = seq[:len(ids) + i] + [t]; T_ = dict(ids=[], feat=[])
                for _ in range(tail): a, m, e = f(s); T_["ids"].append(a); T_["feat"].append((m, e)); s.append(a)
                tails[i] = T_
        out[k] = clock.Ray(y, dict(pred=pred, feat=feat, tail=tails))
    return out

@pytest.mark.parametrize("spec", SPECS + [("M", 15, 0, 0, 1, "B", 0), ("E", 3, 0, 1, .5, "B", .3), ("S", 15, 0, 3, .8, "B", .2), ("T", 2, 13, 0, .9, "B", 0), ("T", 10, 4, 0, 1, "A", .2)], ids=str)
def test_simulate_equals_trace(spec):
    """two-tier: every call, also in discarded blocks and in the last round; T: everything but the length of discarded blocks"""
    for k in range(12):
        ids = prompt(k); n = [60, 7, 33][k % 3]; y = ar(ids, n); L = runners(*[(.75, .9), (.4, .6), (1, 1), (.9, .95)][k % 4])
        try:
            if k > 5 and n > 7: core.EOS = (y[20],); y = ar(ids, n)
            s = clock.simulate(y, rays(y, ids, L), spec, P, n); t = core.generate(ids, L, core.Oracle(ids, y), spec, P, core.Net(**NET), n, trace=True); eos = core.EOS
        finally: core.EOS = ()
        t["calls"] = [c[:4] for c in t["calls"]]; off = sum(c[1] == "prefill" for c in t["calls"]); key = lambda r, w: [r["calls"][slice(*x[w])] for x in r["rounds"]]; info = lambda r: [(tuple(x["parts"]), x["n"], x["a"], x["cloud"][0], x["tried"], x["hit"]) for x in r["rounds"]]
        assert info(s) == info(t)
        if spec[0] != "T": assert s["calls"] == t["calls"][off:]
        elif not eos:
            assert key(s, "block") == key(t, "block")
            for x, a, b in zip(s["rounds"], key(s, "pre"), key(t, "pre")):
                if x["hit"]: assert a == b
                else: assert a[:3] == b[:3]

def test_margin():
    assert clock.margin([[2, 2, 2]], [1, 1, 1])[0] == pytest.approx(100)
    assert clock.margin([[1, 3], [3, 1]], [1, 1])[0] == pytest.approx(100)      # the even mixture costs 2 of each
    assert clock.margin([[.9, .9]], [1, 1])[0] == pytest.approx(-10)
    assert clock.margin([[1, 1]], [1, 0])[0] == float("inf") and clock.margin([[1.2, 0], [.5, 1]], [1, 0])[0] == pytest.approx(20)
