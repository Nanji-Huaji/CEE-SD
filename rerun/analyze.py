"""python analyze.py FAMILY TAG --groups main     measured costs, frontier margins with 5-95% bootstrap intervals, checks, live against replay
python analyze.py FAMILY --replay               full two-tier menu, ablation, and sweeps over device speeds and wide-area delay, on the test prompts
TAG is a live run (run.py) or one composed from two machines (compose.py).
python analyze.py FAMILY TAG --decide          applies the rule of the plan to the two results above
Both need the rays and the three-tier traces (collect.py FAMILY traces --split test) of all test prompts."""
import argparse, hashlib, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import clock
import collect
from collect import LIMIT, belongs, digest, folder, path, read, save, sign, target
from config import MODELS, RUNS
from plan import costs, curve_digests, front, load, menu, name, times
TIE = .125
AX = ("latency", "cloud", "edge", "end")
def axes(t):
    """ms by resource, tokens, rounds, hits, attempts of one measured trial"""
    if "axes" in t: return t["axes"]
    s = lambda tier: sum(c[4] for c in t["calls"] if c[0] == tier and c[1] != "prefill"); return [t["ms"], sum(r["cloud"][1] for r in t["rounds"]), s("edge"), s("end"), len(t["output"]), len(t["rounds"]), sum(r["hit"] for r in t["rounds"]), sum(r["tried"] for r in t["rounds"])]
def draws(n, k): return np.random.default_rng(0).integers(0, n, (k, n))
def ci(v): return np.percentile(np.asarray(v), [5, 95]).tolist()
def _margins(x):
    """margins of several policies t over the mixtures of B, for one resample"""
    B, T = x; k = front(B); return [(g, {} if w is None else {int(k[i]): float(v) for i, v in enumerate(w) if v > 1e-9}) for g, w in (clock.margin(B[k], t) for t in T)]
def boot(X, N, arms, base, D):
    """X [prompt, arm, axes], N [prompt, arm] tokens; margins of arms over mixtures of base, re-chosen in every resample: [(margin, interval, mixture)]"""
    W = np.vstack([np.ones(len(X)), *(np.bincount(d, minlength=len(X)) for d in D)]); cost = lambda i: np.einsum("dp,pac->dac", W, X[:, i, :3]) / (W @ N[:, i])[:, :, None]; jobs = zip(cost(list(base)), cost(list(arms)))
    if len(base) > 50:
        with Pool(len(os.sched_getaffinity(0))) as p: R = p.map(_margins, jobs, chunksize=20)
    else: R = [_margins(j) for j in jobs]
    return [(R[0][i][0], ci([r[i][0] for r in R[1:]]), R[0][i][1]) for i in range(len(arms))]
def _budget(x):
    """for every budget: extra latency (%) of the quickest two-tier mixture and of the quickest single two-tier policy over policy t, which may not have less to spend than t used"""
    B, T, cells = x; k = front(B); B = B[k]; out = []
    for t, c in zip(T, cells):
        c = np.maximum(c, t[1:3]) * (1 + 1e-9); ok = np.flatnonzero((B[:, 1:3] <= c).all(1)); one = ok[B[ok, 0].argmin()] if len(ok) else None; lat, w = clock.fastest(B, *c)
        out.append((100 * (lat / t[0] - 1), np.inf if one is None else 100 * (B[one, 0] / t[0] - 1), lat, None if one is None else int(k[one]), {} if w is None else {int(k[i]): float(v) for i, v in enumerate(w) if v > 1e-6}))
    return out
def budget_gains(X, N, arms, cells, base, names, D):
    """arms: policy for each budget. The mixtures are chosen anew in every resample."""
    W = np.vstack([np.ones(len(X)), *(np.bincount(d, minlength=len(X)) for d in D)]); cost = lambda i: np.einsum("dp,pac->dac", W, X[:, i, :3]) / (W @ N[:, i])[:, :, None]; TC = cost(list(arms)); jobs = zip(cost(list(base)), TC, [cells] * len(W)); out = []
    if len(base) > 50:
        with Pool(len(os.sched_getaffinity(0))) as p: R = p.map(_budget, jobs, chunksize=10)
    else: R = [_budget(j) for j in jobs]
    num = lambda v: float(v) if np.isfinite(v) else None; iv = lambda v: [num(np.percentile(v, 5, method="lower")), num(np.percentile(v, 95, method="higher"))]   # None: no two-tier method meets the budget
    for j, (a, c) in enumerate(zip(arms, cells)):
        m, o, lat, one, w = R[0][j]; t = TC[0][j]; out.append(dict(budget=list(c), policy=names[a], costs=t.tolist(), within=bool((t[1:3] <= np.array(c) * 1.05).all()), mixture=dict(latency=num(lat), slower=num(m), ci=iv([r[j][0] for r in R[1:]]), mix={names[base[i]]: v for i, v in w.items()}), single=dict(policy=None if one is None else names[base[one]], slower=num(o), ci=iv([r[j][1] for r in R[1:]]))))
    return out
def show_budget(v):
    f = lambda x: "none fits" if x is None else f"{x:+.1f}%"; g = lambda d: f"{f(d['slower'])} [{f(d['ci'][0])}, {f(d['ci'][1])}]"
    print(f"  cloud {v['budget'][0]:6.2f} edge {v['budget'][1]:6.2f}  {v['policy']:20s}", np.round(v["costs"], 2), "" if v["within"] else "OVER BUDGET", "two-tier mixture", g(v["mixture"]), "| single", g(v["single"]), v["single"]["policy"])
def panel(fam, tag, groups, plan, split, partial):
    """measured prompts in the order of the plan: all of them, run with this plan, these models and these arms"""
    rows = collect.panel(plan, split); have = [r for r in rows if path(fam, tag, r["qid"]).exists()]; extra = {p.name for p in (RUNS / fam / tag).glob("*.json")} - {path(fam, tag, r["qid"]).name for r in rows}; need = {name(s) for g in groups for s in plan["groups"][g]}
    if extra: raise SystemExit(f"{tag} holds prompts that are not in the {split} panel: {sorted(extra)[:3]}")
    if len(have) != len(rows) and not partial: raise SystemExit(f"{tag} has {len(have)} of {len(rows)} {split} prompts; --partial to look anyway")
    Q = [belongs(read(path(fam, tag, r["qid"])), target(fam, r)) for r in have]; st = Q[0]["stamp"]
    if any(q["stamp"] != st for q in Q) or st["plan"] != digest(plan) or st["split"] != split or st["models"] != {r: sign(fam, r) for r in MODELS[fam]} or not need <= set(st["arms"]) or any(set(q["trials"]) != set(st["arms"]) for q in Q): raise SystemExit("The results do not belong to this plan, or arms are missing")
    return have, Q
def measured(fam, groups, plan, Q, k):
    D = draws(len(Q), k); every = [t for q in Q for t in q["trials"].values()]; same = np.array([len({tuple(t["output"]) for a, t in q["trials"].items() if not a.startswith("cloud-")}) == 1 for q in Q]); gaps = [g for t in every for _, g in t["gaps"]]; out = dict(prompts=[q["qid"] for q in Q], draws=k, groups={})
    out["checks"] = dict(same_text_prompts=int(same.sum()), same_text=[q["qid"] for q, x in zip(Q, same) if x], beyond_tie=sum(g > TIE for g in gaps), off_argmax=len(gaps), tokens=sum(len(t["output"]) for t in every), max_gap=max(gaps, default=0), mean_length={a: float(np.mean([len(q["trials"][a]["output"]) for q in Q])) for a in Q[0]["trials"]}); print(len(Q), "prompts", {k: v for k, v in out["checks"].items() if k not in ("mean_length", "same_text")})
    if Q[0]["stamp"]["native"] == "composed":
        R = [t for q in Q for a, t in q["trials"].items() if not a.startswith("cloud-")]; off = [x for t in R for x in t["off"]]; out["cloud_answers"] = dict(verified="cloud" in Q[0]["stamp"]["timed"], calls=sum(len(t["rounds"]) for t in R), differ=len(off), max_gap=max((x[2] for x in off), default=0)); out["timed"] = Q[0]["stamp"]["timed"]; print("composed from separate machines; timed call by call:", out["timed"], "| answers of the cloud model to the recorded blocks:", out["cloud_answers"])
    for g in groups:
        S = [tuple(s) for s in plan["groups"][g]]
        if all(s[0] == "T" for s in S) and "main" in groups: S += [tuple(s) for s in plan["groups"]["main"] if s[0] != "T"]
        A = [name(s) for s in S]; X = np.array([[axes(q["trials"][a]) for a in A] for q in Q], float); N = X[:, :, 4]; C = X[:, :, :4].sum(0) / N.sum(0)[:, None]; base = [i for i, s in enumerate(S) if s[0] != "T"]; G = out["groups"][g] = dict(arms={}, margins={}, pairs={}); print(f"\n[{g}]")
        for i, a in enumerate(A):
            tpr = N[:, i].sum() / X[:, i, 5].sum(); r, h, t = X[:, i, 5:8].sum(0); G["arms"][a] = dict(zip(AX, C[i].tolist()), tok_per_round=tpr, rounds=r, hits=h, tried=t); print(f"  {a:20s}", C[i].round(2), f"{tpr:.2f} tok/round, pre-drafted {100 * t / r:.0f}%, used {100 * h / r:.0f}%")
        own = [i for i, s in enumerate(S) if s[0] == "T"] if base else []; M = boot(X, N, own, base, D) if own else []; few = boot(X[same], N[same], own, base, draws(int(same.sum()), k)) if own and 1 < same.sum() < len(Q) else None
        for o, i in enumerate(own):
            m, c, w = M[o]; G["margins"][A[i]] = dict(margin=m, ci=c, mix={A[base[j]]: v for j, v in w.items()}); print(f"  margin {A[i]:20s} {m:+.2f}% [{c[0]:+.2f}, {c[1]:+.2f}]", {A[base[j]]: round(v, 2) for j, v in w.items()})
            if few: m, c, _ = few[o]; G["margins"][A[i]]["same_text"] = dict(prompts=int(same.sum()), margin=m, ci=c); print(f"         prompts with one text ({same.sum()}): {m:+.2f}% [{c[0]:+.2f}, {c[1]:+.2f}]")
            def ratio(d): c_ = X[d][:, :, :3].sum(0) / N[d].sum(0)[:, None]; return 100 * (c_[i] / np.where(c_[base] > 0, c_[base], np.nan) - 1)
            v = ratio(np.arange(len(Q))); d = np.array([ratio(x) for x in D]); num = lambda *u: None if np.isnan(u[0]) else [float(z) for z in u]; lo, hi = np.percentile(d, [5, 95], 0); G["pairs"][A[i]] = {A[b]: {AX[z]: num(v[j, z], lo[j, z], hi[j, z]) for z in range(3)} for j, b in enumerate(base)}
    if "budget" in groups and plan["budget"]["primary"] and plan["budget"]["picks"][0]:
        S = list(dict.fromkeys(tuple(s) for g in groups for s in plan["groups"][g])); A = [name(s) for s in S]; X = np.array([[axes(q["trials"][a]) for a in A] for q in Q], float); print("\nprimary budget: extra latency of two tiers"); v = out["budget"] = budget_gains(X, X[:, :, 4], [S.index(tuple(plan["budget"]["picks"][0]))], [plan["budget"]["primary"]], [i for i, s in enumerate(S) if s[0] != "T"], A, D)[0]; show_budget(v)
    for a in ("cloud-AR", "cloud-SD"):
        if a in Q[0]["trials"]: out.setdefault("incloud", {})[a] = sum(q["trials"][a]["ms"] for q in Q) / sum(len(q["trials"][a]["output"]) for q in Q)
    print("\nin-cloud ms/token", out.get("incloud")); return out
def speed_check(fam, plan, Q):
    """executed call time / call time in the curves - 1 (%), by arm and tier; shows drift, or pacing that the machine could not keep up with"""
    T = times(fam, plan["devices"]); out = {}
    for a in Q[0]["trials"]:
        if a.startswith("cloud-"): continue
        d = {}
        for q in Q:
            t = q["trials"][a]; own = t.get("own", ("cloud", "edge", "end"))
            for c in t["calls"]:
                if c[1] != "prefill" and c[0] in own: x = d.setdefault(c[0], [0, 0]); x[0] += c[4]; x[1] += T[t["kind"]][c[0], c[1]](c[2])
            for r in t["rounds"] if "cloud" in own else (): x = d.setdefault("cloud", [0, 0]); x[0] += r["cloud"][1]; x[1] += T[t["kind"]]["cloud", "verify"](r["cloud"][0])
        out[a] = {k: round(100 * (x / y - 1), 2) for k, (x, y) in d.items()}
    print("\nexecuted / recorded call time - 1 (%)"); [print(f"  {a:20s}", v) for a, v in out.items()]
    if any(abs(x) > 5 for v in out.values() for x in v.values()): print("WARNING: calls in the run do not take the recorded time; find out why before using these numbers")
    return out
def net_args(plan, **kw): n = plan["net"]; return dict(dict(up=n["up"], down=n["down"], lan=n["lan"], mbps=8e-3 / n["b"]), **kw)
def against_replay(fam, rows, Q, plan, groups):
    """live run / replay - 1 (%), on prompts whose text equals the recorded target. Replay uses the recorded call times."""
    S = list(dict.fromkeys(tuple(s) for g in groups for s in plan["groups"][g]))
    if not all(path(fam, folder(s), r["qid"]).exists() for s in S if s[0] == "T" for r in rows): print("No complete traces of the three-tier arms: left out below"); S = [s for s in S if s[0] != "T"]
    R = load(fam, rows); X = costs(R, S, plan["coefs"], fam, plan["devices"], net_args(plan), traced=True); out = {}; print("\nlive / replay - 1 (%): rounds, latency, cloud, edge")
    for j, s in enumerate(S):
        ok = [i for i, q in enumerate(Q) if q["trials"][name(s)]["output"] == R[i]["output"]]
        if not ok: continue
        x = np.array([axes(Q[i]["trials"][name(s)]) for i in ok]).sum(0); r = X[ok, j].sum(0); v = [round(float(100 * (a / b - 1)), 2) if b else None for a, b in ((x[5], r[4]), (x[0], r[0]), (x[1], r[1]), (x[2], r[2]))]; out[name(s)] = dict(prompts=[Q[i]["qid"] for i in ok], diff=v); print(f"  {name(s):20s}", v, len(ok), "prompts")
    return out
def replay(fam, plan, k):
    rows = load(fam, collect.panel(plan, "test")); n = np.array([len(q["output"]) for q in rows]); D = draws(len(rows), k); P, dev = plan["coefs"], plan["devices"]; two = [s for x in "EMS" for s in menu(x)]; res = {}; main = [tuple(s) for s in plan["groups"]["main"]]; own = [s for s in main if s[0] == "T"]; base = [s for s in main if s[0] != "T"]
    def show(tag, specs, X, own, base):
        ix = {s: i for i, s in enumerate(specs)}; N = np.repeat(n[:, None], len(specs), 1); res[tag] = {}
        for s, (m, c, w) in zip(own, boot(X, N, [ix[s] for s in own], [ix[s] for s in base], D)): t = X[:, ix[s]].sum(0); C = t[:4] / n.sum(); r, tr, h = t[4:7]; res[tag][name(s)] = dict(costs=C.tolist(), margin=m, ci=c, mix={name(base[j]): v for j, v in w.items()}, rounds=r, tried=tr, hits=h); print(f"{tag:22s} {name(s):20s}", C.round(2), f"{m:+.2f}% [{c[0]:+.2f}, {c[1]:+.2f}]  pre-drafted {100 * tr / r:.0f}%, used {100 * h / r:.0f}%", flush=True)
    abl = [tuple(s) for s in plan["groups"]["ablation"]]; go = lambda S, **kw: costs(rows, S, P, fam, dev, net_args(plan, **kw.pop("net", {})), traced=True, **kw)
    bud = plan["budget"]; J = [j for j, s in enumerate(bud["picks"]) if s]; cells = [bud["cells"][j] for j in J]; picks = [tuple(bud["picks"][j]) for j in J]
    S = list(dict.fromkeys(own + abl + picks)) + two; X = go(S); A = [name(s) for s in S]; B = budget_gains(X, np.repeat(n[:, None], len(S), 1), [S.index(s) for s in picks], cells, [i for i, s in enumerate(S) if s[0] != "T"], A, D) if J else []; show("full menu", S, X, own, two); show("shortlist", S, X, own, base); show("ablation", S, X, abl, two); nop = [tuple(s) for s in plan["groups"]["nopre"]]; S = nop[:1] + [s for s in two if s[5] == "-"]; show("no pre-drafting", S, go(S), nop[:1], S[1:])
    print("\nbudgets (cloud, edge ms per token): extra latency of two tiers, full menu")
    for v in B: show_budget(v)
    grid = B[1:] if bud["primary"] and J and J[0] == 0 else B; up = sum(v["mixture"]["ci"][0] is None or v["mixture"]["ci"][0] > 0 for v in grid); down = sum(v["mixture"]["ci"][1] is not None and v["mixture"]["ci"][1] < 0 for v in grid); print(f"grid of 25: three tiers quicker in {up}, two tiers quicker in {down}, undecided in {len(grid) - up - down}, no three-tier policy in {25 - len(grid)}\n")
    S = own + two                                                              # sweeps: the three-tier policies stay, the baselines may choose anew for every condition
    for tier, f in (("end", (.5, 1.5, 2, 3)), ("edge", (.75, 1.5, 3, 6))):
        for v in f: show(f"{tier} x{v}", S, go(S, scale={tier: v}), own, two)
    u = plan["net"]["up"] + plan["net"]["down"]
    for v in (25, 50, 150, 200, 300): show(f"wan {v} ms", S, go(S, net=dict(up=plan["net"]["up"] * v / u, down=plan["net"]["down"] * v / u)), own, two)
    return dict(plan=digest(plan), prompts=[q["qid"] for q in rows], draws=k, results=res, budget=B, budget_primary=bool(bud["primary"] and J and J[0] == 0))
def decide(plan, live, rep):
    """the rule of the plan"""
    a = name(tuple(plan["groups"]["main"][0])); arms = [name(tuple(s)) for s in plan["groups"]["main"]]
    if not live["plan"] == rep["plan"] == digest(plan) or live["split"] != "test" or not live["prompts"] == rep["prompts"] == plan["test_prompts"]: raise SystemExit("The results are not from the same complete test panel and plan")
    d = {x: live.get("replay", {}).get(x, {}).get("diff", [None])[0] for x in arms}; m, f = live["groups"]["main"]["margins"][a], rep["results"]["full menu"][a]
    checks = {"measured shortlist, lower bound > 0": m["ci"][0] > 0, "full menu, lower bound > 0": f["ci"][0] > 0, "replay predicts cloud calls within 1%": all(v is not None and abs(v) <= 1 for v in d.values()), "no output beyond a tie": live["checks"]["beyond_tie"] == 0}
    if (c := live.get("cloud_answers")): checks["cloud model confirms 99% of the recorded answers"] = c["verified"] and c["differ"] <= .01 * c["calls"]
    extra = {}
    if plan["budget"]["primary"]:
        x, y = live.get("budget"), rep["budget"][0] if rep["budget_primary"] else None; above = lambda v: v is not None and (v["mixture"]["ci"][0] is None or v["mixture"]["ci"][0] > 0); own = {"policy meets the budget": x is not None and x["within"], "measured, two tiers slower": above(x), "full menu, two tiers slower": above(y)}; common = {k: v for k, v in checks.items() if "bound" not in k}; extra = dict(budget=dict(measured=x, full_menu=y, checks=own, supported=all(own.values()) and all(common.values())))
    return dict(policy=a, measured=m, full_menu={k: f[k] for k in ("margin", "ci")}, cloud_calls_live_vs_replay=d, checks=checks, supported=all(checks.values()), **extra)
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("tag", nargs="?"); a.add_argument("--groups", default="main"); a.add_argument("--plan", default="plan.json"); a.add_argument("--split", default="test", choices=("dev", "test")); a.add_argument("--partial", action="store_true"); a.add_argument("--replay", action="store_true"); a.add_argument("--decide", action="store_true"); a.add_argument("--draws", type=int, default=2000); a = a.parse_args(); here = RUNS / a.family; plan = read(here / a.plan)
    if plan["limit"] != LIMIT: raise SystemExit(f"The plan has limit {plan['limit']}, SD_LIMIT is {LIMIT}")
    if plan["curves"] != curve_digests(a.family, plan["devices"]): raise SystemExit("The call times changed since the plan was frozen")
    changed = [f for f in ("core.py", "clock.py", "model.py", "_weights.py", "plan.py") if plan["code"][f] != hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()[:16]]
    if changed: print("WARNING: changed since the plan was frozen:", *changed)
    rep_file = here / f"{Path(a.plan).stem}-replay.json"
    if a.replay: save(rep_file, replay(a.family, plan, a.draws))
    elif a.decide:
        v = decide(plan, read(here / f"{a.tag}.json"), read(rep_file)); save(here / f"{a.tag}-decision.json", v); [print(f"{k}: {x}") for k, x in v.items()]
    else:
        g = a.groups.split(","); rows, Q = panel(a.family, a.tag, g, plan, a.split, a.partial); out = dict(measured(a.family, g, plan, Q, a.draws), plan=digest(plan), split=a.split, changed_code=changed); out["speed"] = speed_check(a.family, plan, Q)
        if all(path(a.family, "rays-" + x, r["qid"]).exists() for x in MODELS[a.family] if x != "cloud" for r in rows): out["replay"] = against_replay(a.family, rows, Q, plan, g)
        else: print("No rays for all measured prompts: live runs not compared with replay")
        save(here / f"{a.tag}.json", out)
