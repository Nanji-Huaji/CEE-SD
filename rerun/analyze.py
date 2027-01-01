"""python analyze.py FAMILY TAG --groups main     measured costs, frontier margins with bootstrap intervals, checks, live against replay
python analyze.py FAMILY --replay               ablation, open menu, and sweeps over end speed, edge speed and wide-area delay, on the test rays"""
import argparse, json
import numpy as np
from collect import path, prompts, save
from config import MODELS, RUNS
from plan import costs, load, margin, menu, name
AX = ("latency", "cloud", "edge", "end")
def axes(t):
    """ms by resource, tokens, rounds, hits, attempts of one measured trial"""
    s = lambda tier: sum(c[3] for c in t["calls"] if c[0] == tier and c[1] != "prefill"); return [t["ms"], sum(r["cloud"][1] for r in t["rounds"]), s("edge"), s("end"), len(t["output"]), len(t["rounds"]), sum(r["hit"] for r in t["rounds"]), sum(r["tried"] for r in t["rounds"])]
def draws(n, k, seed=0): return np.random.default_rng(seed).integers(0, n, (k, n))
def ci(v): return np.percentile(np.asarray(v), [5, 95]).tolist()
def boot(X, N, t, base, D):
    """X [prompt, arm, axes], N [prompt, arm] tokens; margin of arm t over mixtures of base, re-chosen in every resample"""
    f = lambda s: (lambda C: margin(C[base], C[t]))(X[s, :, :3].sum(0) / N[s].sum(0)[:, None]); g, w = f(np.arange(len(X))); return g, ci([f(d)[0] for d in D]), w
def measured(fam, tag, groups, plan, k):
    Q = [json.loads(p.read_text()) for r in prompts() if (p := path(fam, tag, r["qid"])).exists()]; out = dict(prompts=len(Q), groups={}); D = draws(len(Q), k)
    texts = [len({tuple(t["output"]) for t in q["trials"].values()}) for q in Q]; gaps = [g for q in Q for t in q["trials"].values() for _, g in t["gaps"]]; slow = sum(c[0] == "warn" for q in Q for t in q["trials"].values() for c in t.get("calls", []))
    out["checks"] = dict(same_text_prompts=texts.count(1), off_argmax=len(gaps), tokens=sum(len(t["output"]) for q in Q for t in q["trials"].values()), max_gap=max(gaps, default=0), slower_than_emulated=slow); print(len(Q), "prompts", out["checks"])
    for g in groups:
        S = [tuple(s) for s in plan["groups"][g]]; A = [name(s) for s in S]; X = np.array([[axes(q["trials"][a]) for a in A] for q in Q], float); N = X[:, :, 4]; C = X[:, :, :4].sum(0) / N.sum(0)[:, None]; base = [i for i, s in enumerate(S) if s[0] != "T"]; G = out["groups"][g] = dict(arms={}, margins={}, pairs={}); print(f"\n[{g}]")
        for i, a in enumerate(A):
            tpr = N[:, i].sum() / X[:, i, 5].sum(); G["arms"][a] = dict(zip(AX, C[i]), tok_per_round=tpr, hits=X[:, i, 6].sum(), tried=X[:, i, 7].sum(), rounds=X[:, i, 5].sum()); print(f"  {a:18s}", C[i].round(2), f"{tpr:.2f} tok/round")
        for i, s in enumerate(S):
            if s[0] != "T" or not base: continue
            m, c, w = boot(X, N, i, base, D); G["margins"][A[i]] = dict(margin=m, ci=c, mix={A[base[j]]: v for j, v in w.items()}); print(f"  margin {A[i]:18s} {m:+.2f}% [{c[0]:+.2f}, {c[1]:+.2f}]", {A[base[j]]: round(v, 2) for j, v in w.items()})
            r = lambda s: 100 * (C_(s)[i, :3] / np.where(C_(s)[base, :3] > 0, C_(s)[base, :3], np.nan) - 1); C_ = lambda s: X[s, :, :4].sum(0) / N[s].sum(0)[:, None]; v = r(np.arange(len(Q))); d = np.array([r(x) for x in D[:1000]]); lo, hi = np.percentile(d, [5, 95], 0)
            G["pairs"][A[i]] = {A[b]: {AX[z]: [v[j, z], lo[j, z], hi[j, z]] for z in range(3)} for j, b in enumerate(base)}
    loc = {a: [(q["trials"][a]["ms"], len(q["trials"][a]["output"])) for q in Q if a in q["trials"]] for a in ("cloud-AR", "cloud-SD")}; out["incloud"] = {a: sum(x for x, _ in v) / sum(n for _, n in v) for a, v in loc.items() if v}; print("in-cloud ms/token", out["incloud"])
    return out, Q
def against_replay(fam, Q, plan, groups):
    """live run / replay - 1, on prompts whose text equals the recorded target; both priced with the recorded call times"""
    S = list(dict.fromkeys(tuple(s) for g in groups for s in plan["groups"][g])); by = {q["qid"]: q for s in ("dev", "test") for q in load(fam, s, None) if any(q["qid"] == x["qid"] for x in Q)}; Q = [q for q in Q if q["qid"] in by]; X = costs([by[q["qid"]] for q in Q], S, plan["coefs"], fam, plan["devices"], net_args(plan)); out = {}; print("\nlive / replay - 1 (%): rounds, latency, cloud, edge")
    for j, s in enumerate(S):
        ok = [i for i, q in enumerate(Q) if q["trials"][name(s)]["output"] == by[q["qid"]]["output"]]
        if not ok: continue
        x = np.array([axes(Q[i]["trials"][name(s)]) for i in ok]).sum(0); r = X[ok, j].sum(0); out[name(s)] = v = [100 * (a / b - 1) if b else None for a, b in ((x[5], r[4]), (x[0], r[0]), (x[1], r[1]), (x[2], r[2]))]; print(f"  {name(s):18s}", [None if u is None else round(float(u), 2) for u in v], len(ok), "prompts")
    return out
def net_args(plan, **kw): n = plan["net"]; return dict(dict(up=n["up"], down=n["down"], lan=n["lan"], mbps=8e-3 / n["b"]), **kw)
def replay(fam, plan, k):
    rows = load(fam, "test"); n = np.array([len(q["output"]) for q in rows]); D = draws(len(rows), k); P, dev = plan["coefs"], plan["devices"]; two = [s for x in "EMS" for s in menu(x)]; out = {}; main = [tuple(s) for s in plan["groups"]["main"]]; own = [s for s in main if s[0] == "T"]; base = [s for s in main if s[0] != "T"]
    def show(tag, specs, X, own, base):
        ix = {s: i for i, s in enumerate(specs)}; N = np.repeat(n[:, None], len(specs), 1); B = [ix[s] for s in base]; out[tag] = {}
        for s in own: m, c, w = boot(X, N, ix[s], B, D); C = X[:, ix[s], :4].sum(0) / n.sum(); out[tag][name(s)] = dict(costs=C.tolist(), margin=m, ci=c, mix={name(base[j]): v for j, v in w.items()}); print(f"{tag:22s} {name(s):18s}", C.round(2), f"{m:+.2f}% [{c[0]:+.2f}, {c[1]:+.2f}]", flush=True)
    abl = [tuple(s) for s in plan["groups"]["ablation"]]; specs = list(dict.fromkeys(own + base + abl)); go = lambda S, **kw: costs(rows, S, P, fam, dev, net_args(plan, **kw.pop("net", {})), **kw)
    X = go(specs); show("main arms", specs, X, own, base); show("ablation", specs, X, abl, base)
    for v in (.5, 1.5, 2, 3): show(f"end x{v}", own + base, go(own + base, scale=dict(end=v)), own, base)
    for v in (.75, 1.5, 3, 6): show(f"edge x{v}", own + base, go(own + base, scale=dict(edge=v)), own, base)
    for v in (25, 50, 150, 200, 300): u = plan["net"]["up"] + plan["net"]["down"]; show(f"wan {v} ms", own + base, go(own + base, net=dict(up=plan["net"]["up"] * v / u, down=plan["net"]["down"] * v / u)), own, base)
    X = go(own + two); show("open menu", own + two, X, own, two); return out
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("tag", nargs="?"); a.add_argument("--groups", default="main"); a.add_argument("--plan", default="plan.json"); a.add_argument("--replay", action="store_true"); a.add_argument("--draws", type=int, default=2000); a = a.parse_args(); plan = json.loads((RUNS / a.family / a.plan).read_text())
    if a.replay: save(RUNS / a.family / "replay.json", replay(a.family, plan, a.draws))
    else: g = a.groups.split(","); out, Q = measured(a.family, a.tag, g, plan, a.draws); out["replay"] = against_replay(a.family, Q, plan, g); save(RUNS / a.family / f"{a.tag}.json", out)
