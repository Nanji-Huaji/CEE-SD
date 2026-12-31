"""Costing: hand-worked timelines, live latency against re-timing, ray simulation against a real trace, and the mixture margin."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import clock, core
from test_core import CLOUD, NET, P, PACE, SPECS, V, ar, conn, prompt, runners   # noqa: F401
N0 = core.Net(10, 5, 1, 1e12)
T = {("end", "draft"): lambda n: 2.0, ("end", "guess"): lambda n: 2.0, ("edge", "check"): lambda n: 4.0, ("edge", "draft"): lambda n: 3.0, ("edge", "guess"): lambda n: 3.0, ("cloud", "verify"): lambda n: 20.0}
def rec(rounds, calls): return dict(rounds=rounds, calls=calls)
def rnd(n, block, pre, hit): return dict(n=n, cloud=[n + 1, 0], block=block, pre=pre, hit=hit)

def test_by_hand():
    c = [["lan", "hop", 0], ["end", "draft", 1], ["end", "draft", 1], ["lan", "hop", 0], ["edge", "check", 3], ["edge", "draft", 1]]
    assert clock.retime(rec([rnd(4, [0, 6], [6, 6], False)], c), T, N0) == pytest.approx([13 + 35, 20, 7, 4])
    pre = [["edge", "guess", 1]] + [["edge", "draft", 1]] * 20; m = [["edge", "draft", 1]]
    # a miss is cut at the first call boundary after the reply (35 ms): 12 calls of 3 ms; a hit runs to the end (63 ms)
    assert clock.retime(rec([rnd(1, [0, 1], [1, 22], False)], m + pre), T, N0) == pytest.approx([3 + 36, 20, 3 + 36, 0])
    assert clock.retime(rec([rnd(1, [0, 1], [1, 22], True)], m + pre), T, N0) == pytest.approx([3 + 63, 20, 3 + 63, 0])

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_retime_matches_live(conn, spec):
    times = {("end", "draft"): lambda n: .6, ("end", "guess"): lambda n: .6, ("cloud", "verify"): lambda n: CLOUD}; e = PACE["small_edge" if spec[0] == "S" else "edge"]
    for w in ("check", "draft", "guess"): times["edge", w] = lambda n, w=w: e(w, n)
    got = []; want = []
    for k in range(4):
        live = core.generate(prompt(k), runners(), conn, spec, P, core.Net(**NET), 80, PACE); tr = core.generate(prompt(k), runners(), conn, spec, P, core.Net(**NET), 80, trace=True)
        r = clock.retime(tr, times, core.Net(**NET)); got.append(r[0]); want.append(live["ms"])
    print(spec, "retimed/live", round(sum(got) / sum(want), 4)); assert sum(got) == pytest.approx(sum(want), rel=.06)

def rays(y, ids, L, tail=16):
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

@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_simulate_matches_trace(conn, spec):
    for k in range(8):
        ids = prompt(k); y = ar(ids, 60); L = runners()
        try:
            if k > 3: core.EOS = (y[25 + k],); y = ar(ids, 60)
            s = clock.simulate(y, rays(y, ids, L), spec, P, 60); t = core.generate(ids, L, conn, spec, P, core.Net(**NET), 60, trace=True)
        finally: core.EOS = ()
        key = lambda r: [(tuple(x["parts"]), x["n"], x["a"], x["tried"], x["hit"]) for x in r["rounds"]]; a, b = key(s), key(t); assert len(a) == len(b) and a[:-1] == b[:-1]
        if k > 3: continue                                                     # a wrong guess that happens to be EOS is cancelled live but not recorded in rays
        cut = lambda r, x, w: [c[:3] for c in r["calls"][slice(*x[w])]]
        for x, z in list(zip(s["rounds"], t["rounds"]))[:-1]:                  # what the last block holds beyond the output is not recorded
            assert cut(s, x, "block") == cut(t, z, "block")
            if x["hit"] and x is not s["rounds"][-2]: assert cut(s, x, "pre") == cut(t, z, "pre")
            elif x["tried"]: assert cut(s, x, "pre")[:3] == cut(t, z, "pre")[:3]   # a discarded block has the average length

def test_margin():
    assert clock.margin([[2, 2, 2]], [1, 1, 1])[0] == pytest.approx(100)
    assert clock.margin([[1, 3], [3, 1]], [1, 1])[0] == pytest.approx(100)      # the even mixture costs 2 of each
    assert clock.margin([[.9, .9]], [1, 1])[0] == pytest.approx(-10)
    assert clock.margin([[1, 1]], [1, 0])[0] == float("inf") and clock.margin([[1.2, 0], [.5, 1]], [1, 0])[0] == pytest.approx(20)
