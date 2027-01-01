"""Fit the stopping rules, price every policy on the development prompts, and freeze what the test run will compare.
python plan.py FAMILY --devices cloud=a800,edge=a800,end=a800      writes RUNS/FAMILY/plan.json (never overwritten)
Call times come from RUNS/times/DEVICE-MODELFOLDER-{verify,check,draft}.json (steptime.py). Test prompts are not read here."""
import argparse, hashlib, json, os
from functools import partial
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
import clock, core
from collect import LIMIT, path, prompts, save
from config import MODELS, RUNS, family
CAPS = (4, 6, 8, 10, 12, 13, 14, 15); RISKS = (.8, .6, .4, .2); GATES = (0, .3, .5, .7)
WINDOWS = ((10, 4), (8, 6), (6, 8), (5, 9), (4, 10), (3, 11), (2, 12), (1, 13), (9, 5), (7, 7), (10, 2), (8, 3), (6, 4), (5, 5))   # at most 15 tokens a block
def menu(kind):
    if kind == "T": return [("T", g, h, 0, z, m, q) for g, h in WINDOWS for z in RISKS for m, q in [("-", 0), ("A", 0)] + [("B", q) for q in GATES]]
    return [(kind, k, 0, f, z, m, q) for k in CAPS for z in (1, *RISKS) for f in (range(4) if z < 1 else (0,)) for m, q in [("-", 0)] + [("B", q) for q in (GATES if kind != "E" else (0,))]]
def name(s):
    k, g, h, f, z, m, q = s; return (f"T/{g}+{h}" if k == "T" else f"{k}/k{g}" + (f"r{f}" if f else "")) + (f"@{z:g}" if z < 1 else "") + ("" if m == "-" else f"/{m}" + (f"{q:g}" if q else ""))
def load(fam, split, first=None):
    out = []
    for r in prompts(split)[:first]:
        q = json.loads(path(fam, "targets", r["qid"]).read_text()); q["rays"] = {("small" if x == "end" else x): json.loads(path(fam, "rays-" + x, r["qid"]).read_text()) for x in MODELS[fam] if x != "cloud"}; out.append(q)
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
def times(fam, dev, scale={}):
    """kind -> {(tier, what): width -> ms}; dev: device name by tier; scale: extra factor by tier"""
    from steptime import load as curve
    F = MODELS[fam]; c = lambda d, role, what: curve(RUNS / "times" / f"{dev[d]}-{F[role]['folder']}-{what}.json"); mul = lambda f, k: (lambda n: k * f(n)) if k != 1 else f
    small = "extra" if "extra" in F else "end"; out = {}
    for kind in "TEMS":
        t = {("cloud", "verify"): c("cloud", "cloud", "verify")}; d = c("end", "end", "draft"); t["end", "draft"] = t["end", "guess"] = mul(d, scale.get("end", 1))
        d = c("edge", small if kind == "S" else "edge", "draft"); t["edge", "draft"] = t["edge", "guess"] = mul(d, scale.get("edge", 1)); t["edge", "check"] = mul(c("edge", "edge", "check"), scale.get("edge", 1)); out[kind] = t
    return out
def price(q, specs, P, T, net):
    """[policy, (latency, cloud, edge, end, rounds)] totals of one prompt, in ms"""
    core.EOS = tuple(q["eos"]); R = {k: clock.Ray(q["output"], v) for k, v in q["rays"].items()}; out = []
    for s in specs: r = clock.simulate(q["output"], R, s, P, LIMIT); out.append([*clock.retime(r, T[s[0]], net), len(r["rounds"])])
    return np.array(out)
def _job(x):
    fam, dev, scale, net, P, q, specs = x; return price(q, specs, P, times(fam, dev, scale), core.Net(**net))
def costs(rows, specs, P, fam, dev, net={}, scale={}, pool=None):
    """[prompt, policy, 5]"""
    jobs = [(fam, dev, scale, net, P, q, specs) for q in rows]
    if pool: return np.array(pool.map(_job, jobs, chunksize=1))
    with Pool(min(len(os.sched_getaffinity(0)), len(jobs))) as p: return np.array(p.map(_job, jobs, chunksize=1))
def front(B):
    """indices of the rows that no other row beats on everything"""
    B = np.asarray(B); o = np.lexsort(B.T[::-1]); keep = []
    for i in o:
        if not any((B[j] <= B[i]).all() for j in keep): keep.append(i)
    return np.array(keep)
def margin(B, t): k = front(B); g, w = clock.margin(np.asarray(B)[k], t); return g, {} if w is None else {int(k[i]): float(v) for i, v in enumerate(w) if v > 1e-6}
def choose(specs, X, n):
    """X: [prompt, policy, 5]; n: output lengths. Groups of arms for the test run; the first arm of a group is its primary one."""
    C = X[:, :, :3].sum(0) / n.sum(); two = [i for i, s in enumerate(specs) if s[0] != "T"]; note = {}
    def best(mode, base):
        I = [i for i, s in enumerate(specs) if s[0] == "T" and s[5] == mode]; I = [I[j] for j in front(C[I])]; g = [margin(C[base], C[i]) for i in I]; j = int(np.argmax([x[0] for x in g])); note[name(specs[I[j]])] = dict(margin=g[j][0], mix={name(specs[base[k]]): v for k, v in g[j][1].items()}); return I[j], [base[k] for k, v in sorted(g[j][1].items(), key=lambda x: -x[1]) if v > .02]
    fast = lambda modes: [min((i for i in two if specs[i][0] == k and specs[i][5] in modes), key=lambda i: C[i, 0]) for k in "EMS"]
    b, mb = best("B", two); a, ma = best("A", two); plain = [i for i in two if specs[i][5] == "-"]; p, mp = best("-", plain); uniq = lambda x: [specs[i] for i in dict.fromkeys(x)]
    k, g, h, f, z, m, q = specs[b]; fixed = [("T", g_, h_, 0, 1, "B", q) for g_, h_ in WINDOWS]
    groups = dict(main=uniq([b, a, *mb, *ma, *fast("B")]), nopre=uniq([p, *mp, *fast("-")]), ablation=[specs[b], (k, g, h, f, z, "-", 0), (k, g, h, f, z, "A", 0), (k, g, 0, f, z, m, q), (k, g, h, f, 1, m, q)]); return groups, fixed, note
def local_costs(rows, P, T, specs):
    """drafting inside the cloud: ms per token of (cap, free, risk) with the end model running on the cloud device"""
    d, v = T["E"]["cloud", "draft"], T["E"]["cloud", "verify"]; out = np.zeros(len(specs))
    for q in rows:
        core.EOS = tuple(q["eos"]); R = clock.Ray(q["output"], q["rays"]["small"])
        for i, (k, f, z) in enumerate(specs): out[i] += sum(d(1) * r["n"] + v(r["n"] + 1) for r in clock.simulate(q["output"], dict(small=R, edge=R), ("E", k, 0, f, z, "-", 0), P, LIMIT)["rounds"])
    return out / sum(len(q["output"]) for q in rows)
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("--devices", required=True); a.add_argument("--first", type=int); a.add_argument("--out", default="plan.json")
    a = a.parse_args(); dev = dict(x.split("=") for x in a.devices.split(",")); file = RUNS / a.family / a.out
    if file.exists(): raise SystemExit(f"{file} exists; a plan is frozen once")
    rows = load(a.family, "dev", a.first); P = fit(rows); n = np.array([len(q["output"]) for q in rows]); specs = [s for k in "TEMS" for s in menu(k)]; X = costs(rows, specs, P, a.family, dev); groups, fixed, note = choose(specs, X, n)
    F = costs(rows, fixed, P, a.family, dev)[:, :, :3].sum(0) / n.sum(); two = [i for i, s in enumerate(specs) if s[0] != "T"]; C = X[:, :, :3].sum(0) / n.sum(); groups["ablation"].append(fixed[int(np.argmax([margin(C[two], x)[0] for x in F]))]); groups = {k: list(dict.fromkeys(v)) for k, v in groups.items()}
    T = times(a.family, dev); T["E"]["cloud", "draft"] = times(a.family, dict(dev, end=dev["cloud"]))["E"]["end", "draft"]; L = [(k, f, z) for k in CAPS for z in (1, *RISKS) for f in (range(4) if z < 1 else (0,))]; lc = local_costs(rows, P, T, L); j = int(lc.argmin())
    at = {s: C[i].round(2).tolist() for i, s in enumerate(specs)}
    plan = dict(family=a.family, devices=dev, net=vars(core.Net()), limit=LIMIT, coefs=P, groups=groups, incloud=L[j], incloud_dev=float(lc[j]), dev=note, dev_costs={name(s): at.get(s) for g in groups.values() for s in g}, policies=dict(two=len(two), three=len(specs) - len(two)),
                dev_prompts=[q["qid"] for q in rows], test_prompts=[r["qid"] for r in prompts("test")], code={p: hashlib.sha256((__import__("pathlib").Path(__file__).with_name(p)).read_bytes()).hexdigest() for p in ("core.py", "clock.py", "plan.py", "run.py", "analyze.py", "model.py", "_weights.py")})
    save(file, plan); print(json.dumps({k: plan[k] for k in ("coefs", "incloud", "incloud_dev", "dev", "policies")}, indent=1))
    for g, v in groups.items(): print(g, *[f"\n   {name(s):18s} {at.get(s)}" for s in v])
