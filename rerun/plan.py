"""Choose on the development prompts what the test run will compare. Test prompts are not read here. Two steps:
python plan.py FAMILY screen --devices cloud=a800,edge=a800,end=a800     fits the stopping rules, prices every policy, writes screen.json
python collect.py FAMILY traces --from screen.json --split dev           runs the three-tier candidates, whose discarded blocks a replay cannot know
python plan.py FAMILY freeze                                             final choice, writes plan.json (never overwritten)
screen --budget cloud=15,edge=25: cloud and edge time a deployment allows per output token (ms), known before any result; frozen with the plan.
Call times come from RUNS/times/DEVICE-MODELFOLDER-{verify,check,draft}.json (steptime.py)."""
import argparse, hashlib, json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import clock, core
from collect import LIMIT, belongs, folder, panel, path, prompts, ray_id, read, save, target, trace_id
from config import MODELS, RUNS
RISKS = (.8, .6, .4, .2); GATES = (0, .3, .5, .7); MODES = lambda extra: [("-", 0), *extra, *[("B", q) for q in GATES]]
CAPS = (1, 2, 3, 4, 6, 8, 10, 12, 13, 14, 15)                                  # nobody sends more than 15 tokens a block
WINDOWS = ((2, 2), (3, 3), (4, 2), (10, 4), (8, 6), (6, 8), (5, 9), (4, 10), (3, 11), (2, 12), (1, 13), (9, 5), (7, 7), (10, 2), (8, 3), (6, 4), (5, 5))
def menu(kind):
    """every method: fixed or predicted stopping, no pre-drafting or with the same gates. T also has its end-only mode, two-tier methods the exempt first tokens"""
    if kind == "T": return [("T", g, h, 0, z, m, q) for g, h in WINDOWS for z in (1, *RISKS) for m, q in MODES([("A", 0)])]
    return [(kind, k, 0, f, z, m, q) for k in CAPS for z in ((1, *RISKS) if k > 1 else (1,)) for f in (range(min(4, k)) if z < 1 else (0,)) for m, q in MODES([])]
def name(s):
    k, g, h, f, z, m, q = s; return (f"T/{g}+{h}" if k == "T" else f"{k}/k{g}" + (f"r{f}" if f else "")) + (f"@{z:g}" if z < 1 else "") + ("" if m == "-" else f"/{m}" + (f"{q:g}" if q else ""))
def load(fam, rows):
    out = []
    for r in rows:
        q = target(fam, r); q["rays"] = {("small" if x == "end" else x): belongs(read(path(fam, "rays-" + x, r["qid"])), q, **ray_id(fam, x)) for x in MODELS[fam] if x != "cloud"}; out.append(q)
    return out
def fit(rows):
    """L2-regularised logistic regression (C = 1, free intercept) of "accepted" on (margin, entropy), at the prefixes of the target"""
    def one(data):
        X = np.array([d[0] for d in data], float); y = np.array([d[1] for d in data], float); s = 2 * y - 1
        def f(w): z = s * (w[0] + X @ w[1:]); p = -s / (1 + np.exp(np.clip(z, -500, 500))); return np.logaddexp(0, -z).sum() + w[1:] @ w[1:] / 2, np.r_[p.sum(), X.T @ p + w[1:]]
        if len(set(y)) < 2: raise ValueError("Need accepted and rejected tokens")
        r = minimize(f, np.zeros(3), jac=True, method="BFGS", options=dict(gtol=1e-4))
        if np.abs(f(r.x)[1]).max() > .05: raise RuntimeError(f"Fit did not converge: {r.message}")
        return [float(v) for v in r.x]
    R = [(q["output"], q["rays"]) for q in rows]; S = "extra" if "extra" in rows[0]["rays"] else "small"
    acc = lambda k: [(f, p == t) for y, r in R for f, p, t in zip(r[k]["feat"], r[k]["pred"], y)]
    M = one(acc("edge")); return dict(E=one(acc("small")), M=M, Te=M, S=one(acc(S)), Tl=one([(f, p == e) for _, r in R for f, p, e in zip(r["small"]["feat"], r["small"]["pred"], r["edge"]["pred"])]))
def curve_files(fam, dev):
    """(tier, role of the model, what) -> file"""
    F = MODELS[fam]; S = "extra" if "extra" in F else "end"; return {k: RUNS / "times" / f"{dev[k[0]]}-{F[k[1]]['folder']}-{k[2]}.json" for k in [("cloud", "cloud", "verify"), ("cloud", "end", "draft"), ("edge", "edge", "draft"), ("edge", "edge", "check"), ("edge", S, "draft"), ("end", "end", "draft")]}
def curve_digests(fam, dev): return {"-".join(k): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for k, p in curve_files(fam, dev).items()}
def times(fam, dev, scale={}):
    """kind -> {(tier, what): width -> ms}; scale: extra factor by tier. ("cloud", "draft") is the end model on the cloud device."""
    from steptime import load as curve
    f = {k: (lambda n, c=curve(p), m=scale.get(k[0], 1): m * c(n)) for k, p in curve_files(fam, dev).items()}; S = "extra" if "extra" in MODELS[fam] else "end"; out = {}
    for kind in "TEMS":
        e = f["edge", S if kind == "S" else "edge", "draft"]; d = f["end", "end", "draft"]
        out[kind] = {("cloud", "verify"): f["cloud", "cloud", "verify"], ("cloud", "draft"): f["cloud", "end", "draft"], ("end", "draft"): d, ("end", "guess"): d, ("edge", "draft"): e, ("edge", "guess"): e, ("edge", "check"): f["edge", "edge", "check"]}
    return out
def _job(x):
    """[policy, (latency, cloud, edge, end, rounds, pre-draft attempts, hits)] totals of one prompt, in ms"""
    fam, dev, scale, net, P, q, specs, traced = x; core.EOS = tuple(q["eos"]); R = {k: clock.Ray(q["output"], v) for k, v in q["rays"].items()}; T = times(fam, dev, scale); net = core.Net(**net); out = []
    for s in specs:
        if s[0] == "T" and traced:
            r = belongs(read(path(fam, folder(s), q["qid"])), q, **trace_id(fam, s, P))
        else: r = clock.simulate(q["output"], R, s, P, LIMIT)
        out.append([*clock.retime(r, T[s[0]], net), len(r["rounds"]), sum(x["tried"] for x in r["rounds"]), sum(x["hit"] for x in r["rounds"])])
    return np.array(out)
def costs(rows, specs, P, fam, dev, net={}, scale={}, traced=False):
    """[prompt, policy, 7]; traced: three-tier policies from complete traces instead of simulation"""
    jobs = [(fam, dev, scale, net, P, q, specs, traced) for q in rows]
    with Pool(min(len(os.sched_getaffinity(0)), len(jobs))) as p: return np.array(p.map(_job, jobs, chunksize=1))
def front(B):
    """indices of the rows that no other row beats on everything"""
    B = np.asarray(B); keep = []
    for i in np.lexsort(B.T[::-1]):
        if not keep or not (B[keep] <= B[i]).all(1).any(): keep.append(i)
    return np.array(keep)
def margin(B, t): k = front(B); g, w = clock.margin(np.asarray(B)[k], t); return g, {} if w is None else {int(k[i]): float(v) for i, v in enumerate(w) if v > 1e-9}
def per_token(X, n, s=slice(None)): return X[s][:, :, :3].sum(0) / n[s].sum()
def shortfall(X, n, t, base, short, draws=60):
    """how many points larger the dev margin of t is against short than against base, on average over resampled prompts"""
    return float(np.mean([margin(c[short], c[t])[0] - margin(c[base], c[t])[0] for c in (per_token(X, n, d) for d in np.random.default_rng(0).integers(0, len(X), (draws, len(X))))]))
def cover(X, n, t, base, start, size=8, tol=.1, draws=60):
    """Baselines to measure against policy t: start, then by weight in the best mixtures over resampled prompts,
    until the short list is on average within tol points of the full menu or has size entries."""
    D = np.random.default_rng(0).integers(0, len(X), (draws, len(X))); C = [per_token(X, n, d) for d in D]; full = [margin(c[base], c[t]) for c in C]; w = {}
    for _, m in full:
        for i, v in m.items(): w[base[i]] = w.get(base[i], 0) + v
    chosen = list(dict.fromkeys(start)); gap = lambda: float(np.mean([margin(c[chosen], c[t])[0] - f[0] for c, f in zip(C, full)]))
    for i in sorted(w, key=lambda i: -w[i]):
        if len(chosen) >= size or gap() < tol: break
        if i not in chosen: chosen.append(i)
    return chosen
def budgets(C, specs, primary=None):
    """the primary budget, if any, and a 5 x 5 grid of (cloud, edge) budgets over the range in which two-tier methods can trade them"""
    k = [i for i, s in enumerate(specs) if s[0] != "T"]; fast = lambda m: min((i for i in k if specs[i][0] == m), key=lambda i: C[i, 0]); lo, hi, e = C[k, 1].min(), C[fast("E"), 1], C[fast("M"), 2]
    return ([list(primary)] if primary else []) + [[round(float(lo + (hi - lo) * i / 5), 2), round(float(e * j / 5), 2)] for i in range(1, 6) for j in range(1, 6)]
def within(C, idx, cell):
    """policies of idx that stay within a budget"""
    return [i for i in idx if C[i, 1] <= cell[0] and C[i, 2] <= cell[1]]
def quickest(C, idx, cell): return min(within(C, idx, cell), key=lambda i: C[i, 0], default=None)
def few(C, idx, cells, size, first=()):
    """at most size policies that together come close to the lowest latency of idx under every budget"""
    best = [quickest(C, idx, c) for c in cells]; got = [i for i in first if i is not None]
    def loss(S): q = [quickest(C, S, c) for c in cells]; return sum(1 if i is None else min(1, C[i, 0] / C[b, 0] - 1) for i, b in zip(q, best) if b is not None)
    while len(got) < size and loss(got) > .005 * len(cells):
        i = min((i for i in idx if i not in got), key=lambda i: loss(got + [i]), default=None)
        if i is None: break
        got.append(i)
    return got
def rivals(X, n, t, base, cell, size=6, draws=60):
    """two-tier policies to measure against t under a budget: the quickest single one, then by weight in the quickest mixtures over resampled prompts"""
    w = {}; C = per_token(X, n); one = quickest(C, base, cell)
    for d in np.random.default_rng(0).integers(0, len(X), (draws, len(X))):
        c = per_token(X, n, d); k = front(c[base]); _, v = clock.fastest(c[base][k], *cell)
        for j, x in zip(k, [] if v is None else v):
            if x > 1e-9: w[base[j]] = w.get(base[j], 0) + x
    return list(dict.fromkeys([one] * (one is not None) + sorted(w, key=lambda i: -w[i])))[:size]
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("step", choices=("screen", "freeze")); a.add_argument("--devices"); a.add_argument("--budget"); a.add_argument("--first", type=int); a.add_argument("--screen", default="screen.json"); a.add_argument("--plan", default="plan.json")
    a = a.parse_args(); fam = a.family; here = RUNS / fam; specs = [s for k in "TEMS" for s in menu(k)]; two = [i for i, s in enumerate(specs) if s[0] != "T"]; rows = prompts("dev")[:a.first]
    if a.step == "screen":
        dev = dict(x.split("=") for x in a.devices.split(",")); Q = load(fam, rows); P = fit(Q); n = np.array([len(q["output"]) for q in Q]); C = per_token(costs(Q, specs, P, fam, dev), n); g = {}
        for m, k in (("B", 6), ("A", 4), ("-", 4)):
            base = two if m != "-" else [i for i in two if specs[i][5] == "-"]; I = [i for i, s in enumerate(specs) if s[0] == "T" and s[5] == m]; I = [I[j] for j in front(C[I])]; g[m] = [specs[i] for i in sorted(I, key=lambda i: -margin(C[base], C[i])[0])[:k]]
        out = dict(family=fam, devices=dev, curves=curve_digests(fam, dev), coefs=P, groups=g, limit=LIMIT, dev_prompts=[q["qid"] for q in Q]); print("coefs", P)
        fx = [i for i, s in enumerate(specs) if s[0] == "T" and s[4] == 1 and s[5] == "B"]; g["fixed"] = [specs[i] for i in sorted(fx, key=lambda i: margin(C[two], C[i])[0])[-5:]]   # re-tuned without early stopping, for the ablation
        primary = None
        if a.budget: b = dict(x.split("=") for x in a.budget.split(",")); primary = [float(b.pop("cloud")), float(b.pop("edge"))]; assert not b and min(primary) > 0
        cells = budgets(C, specs, primary); I = [i for i, s in enumerate(specs) if s[0] == "T"]; g["budget"] = [specs[i] for i in few(C, I, cells, 8, [quickest(C, I, cells[0])] if primary else [])]; out["budget"] = dict(primary=primary, cells=cells)
        if primary and quickest(C, I, cells[0]) is None: print("WARNING: no three-tier policy meets the primary budget")
        for m, v in g.items(): print(m, *[(name(s), C[specs.index(s)].round(2).tolist(), round(margin(C[two], C[specs.index(s)])[0], 2)) for s in v], sep="\n   ")
        save(here / a.screen, out); raise SystemExit
    if (here / a.plan).exists(): raise SystemExit(f"{here / a.plan} exists; a plan is frozen once")
    sc = read(here / a.screen); dev, P = sc["devices"], sc["coefs"]; rows = panel(sc, "dev"); Q = load(fam, rows); n = np.array([len(q["output"]) for q in Q])
    if sc["curves"] != curve_digests(fam, dev): raise SystemExit("The call times changed since the screening")
    X = costs(Q, specs, P, fam, dev); cand = {m: [tuple(s) for s in v] for m, v in sc["groups"].items()}; all_ = list(dict.fromkeys(s for v in cand.values() for s in v)); exact = costs(Q, all_, P, fam, dev, traced=True); off = {}
    for j, s in enumerate(all_): i = specs.index(s); off[name(s)] = (100 * (exact[:, j, :3].sum(0) / X[:, i, :3].sum(0) - 1)).round(2).tolist(); X[:, i] = exact[:, j]
    C = per_token(X, n); plain = [i for i in two if specs[i][5] == "-"]; note = {}; groups = {}
    def best(m, base): i = max((specs.index(s) for s in cand[m]), key=lambda i: margin(C[base], C[i])[0]); g, w = margin(C[base], C[i]); note[name(specs[i])] = dict(dev_margin=g, mix={name(specs[base[k]]): v for k, v in w.items()}); return i, [base[k] for k in w]
    fast = lambda m: [min((i for i in two if specs[i][0] == k and specs[i][5] == m), key=lambda i: C[i, 0]) for k in "EMS"]
    b, wb = best("B", two); e, we = best("A", two); p, wp = best("-", plain)
    B = cover(X, n, b, two, [*wb, *we, *fast("B")]); B = cover(X, n, e, two, B, size=10); N = cover(X, n, p, plain, [*wp, *fast("-")]); note["shortlist_gap"] = {name(specs[i]): shortfall(X, n, i, x, y) for i, x, y in ((b, two, B), (e, two, B), (p, plain, N))}
    note["pre_drafted"] = {name(specs[i]): float(X[:, i, 5].sum() / X[:, i, 4].sum()) for i in (b, e)}
    if note["pre_drafted"][name(specs[b])] < .2: print("WARNING: the primary policy hardly ever pre-drafts; its gate makes it a policy without pre-drafting")
    k, g, h, f, z, m, q = specs[b]; fixed = max((specs.index(s) for s in cand["fixed"]), key=lambda i: margin(C[two], C[i])[0])
    groups = dict(main=[specs[i] for i in (b, e, *B)], nopre=[specs[i] for i in (p, *N)], ablation=[specs[b], (k, g, h, f, z, "-", 0), (k, g, h, f, z, "A", q), (k, g, 0, f, z, m, q), (k, g, 0, f, z, "-", 0), (k, g, h, f, 1, m, q), specs[fixed]]); groups = {x: list(dict.fromkeys(v)) for x, v in groups.items()}
    bud = sc["budget"]; cells = bud["cells"]; I = [specs.index(s) for s in all_ if s[0] == "T"]; lead = quickest(C, I, cells[0]) if bud["primary"] else None; own = few(C, I, cells, 6, [lead]); picks = [quickest(C, own, c) for c in cells]
    groups["budget"] = [specs[i] for i in dict.fromkeys([*own, *(rivals(X, n, lead, two, cells[0]) if lead is not None else [])])]; note["budget"] = [dict(budget=c, policy=None if i is None else name(specs[i]), dev=None if i is None else C[i].round(3).tolist(), two_tier_mixture=clock.fastest(C[two][front(C[two])], *c)[0], two_tier_single=None if (j := quickest(C, two, c)) is None else float(C[j, 0])) for c, i in zip(cells, picks)]
    for x in note["budget"]: x["two_tier_mixture"] = x["two_tier_mixture"] if np.isfinite(x["two_tier_mixture"]) else None
    # drafting inside the cloud: the same rounds as E without pre-drafting, with the end model on the cloud device
    T = times(fam, dev)["E"]; best_local = None
    for s in (s for s in menu("E") if s[5] == "-"):
        ms = 0
        for q_ in Q: core.EOS = tuple(q_["eos"]); r = clock.simulate(q_["output"], dict(small=clock.Ray(q_["output"], q_["rays"]["small"]), edge=None), s, P, LIMIT); ms += sum(T["cloud", "draft"](c[2]) for c in r["calls"]) + sum(T["cloud", "verify"](x["cloud"][0]) for x in r["rounds"])
        if best_local is None or ms / n.sum() < best_local[0]: best_local = (float(ms / n.sum()), (s[1], s[3], s[4]))
    here_ = Path(__file__).parent; plan = dict(family=fam, devices=dev, curves=sc["curves"], net=vars(core.Net()), limit=LIMIT, coefs=P, groups=groups, budget=dict(bud, picks=[None if i is None else specs[i] for i in picks]), incloud=best_local[1], incloud_dev=best_local[0], dev=note, trace_vs_simulation=off, policies=dict(two=len(two), three=len(specs) - len(two)),
        dev_costs={name(specs[i]): C[i].round(3).tolist() for i in [specs.index(s) for s in dict.fromkeys(s for v in groups.values() for s in v) if s in specs]}, dev_prompts=sc["dev_prompts"], test_prompts=[r["qid"] for r in prompts("test")],
        rule="Primary: first arm of main. Its frontier margin is claimed only if the 5th bootstrap percentile is above 0 for the measured shortlist and also for the full two-tier menu by replay; replay counts only if it predicts the number of cloud calls of every measured arm within 1%; no output may leave the argmax of the cloud model by more than a tie (0.125). Both margins are always reported. If there is a primary budget: its policy is claimed to be faster than two tiers at that budget only if the 5th bootstrap percentile of the extra latency of the quickest two-tier mixture is above 0, measured and by replay of the full menu; a baseline may always use as much as the policy really used, which may exceed the budget by 5% at most. In a run composed from two machines, the cloud model must also give the recorded answer in 99% of the verifications, and differ elsewhere by no more than a tie. analyze.py --decide applies this.",
        code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(here_.glob("*.py"))})
    save(here / a.plan, plan); print(json.dumps({k: plan[k] for k in ("incloud", "incloud_dev", "dev", "trace_vs_simulation", "policies")}, indent=1))
    for g, v in groups.items(): print(g, *[f"\n   {name(s):20s} {plan['dev_costs'].get(name(s))}" for s in v])
