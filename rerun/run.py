"""Measured run of the frozen arms: python run.py FAMILY TAG --groups main,nopre --native a800
The cloud model has its own process, so drafting really overlaps verification; the network is emulated in real time. A tier whose
device in the plan is not --native is paced to the recorded call times of that device. Arms run in a new random order for every prompt.
One file per prompt in RUNS/FAMILY/TAG. A finished prompt is skipped only if it was run with the same plan and arms."""
import argparse, json, multiprocessing as mp, random, sys, time
from functools import partial
import core
from collect import LIMIT, belongs, digest, panel, path, prompts, read, save, sign, target
from config import MODELS, RUNS, family, runner
from plan import curve_digests, name, times
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("tag"); a.add_argument("--groups", default="main"); a.add_argument("--native", required=True); a.add_argument("--split", default="test", choices=("dev", "test")); a.add_argument("--first", type=int); a.add_argument("--plan", default="plan.json"); a.add_argument("--incloud", action="store_true", help="also time plain and speculative decoding inside the cloud")
    a = a.parse_args(); fam = a.family; plan = read(RUNS / fam / a.plan); F = family(fam); dev = plan["devices"]; net = core.Net(); net.__dict__.update(plan["net"])
    if plan["curves"] != curve_digests(fam, dev): raise SystemExit("The call times changed since the plan was frozen")
    if plan["limit"] != LIMIT: raise SystemExit(f"The plan has limit {plan['limit']}, SD_LIMIT is {LIMIT}")
    if dev["cloud"] != a.native: raise SystemExit("The cloud model always runs at its own speed; measure on the device of the plan")
    arms = list(dict.fromkeys(tuple(s) for g in a.groups.split(",") for s in plan["groups"][g])); names = [name(s) for s in arms] + ["cloud-AR", "cloud-SD"] * a.incloud; stamp = dict(plan=digest(plan), models={r: sign(fam, r) for r in F}, split=a.split, native=a.native, arms=sorted(names)); T = times(fam, dev); pace = {}
    if dev["edge"] != a.native: pace["edge"] = lambda w, n: T["M"]["edge", w](n); pace["small_edge"] = lambda w, n: T["S"]["edge", w](n)
    if dev["end"] != a.native: pace["end"] = lambda w, n: T["E"]["end", w](n)
    rows = panel(plan, a.split)[:a.first]; out = lambda q: path(fam, a.tag, q); todo = [r for r in rows if not out(r["qid"]).exists()]; targets = {r["qid"]: target(fam, r) for r in rows}
    for r in rows:
        if r in todo: continue
        if belongs(read(out(r["qid"])), targets[r["qid"]])["stamp"] != stamp: raise SystemExit(f"{out(r['qid'])} was run with another plan or other arms; use a new tag")
    print(len(names), "arms;", len(todo), "of", len(rows), "prompts to do", flush=True)
    if not todo: return
    if F["cloud"]["devices"][0] in F["edge"]["devices"]: print("WARNING: one card for all tiers; overlapping calls slow each other down")
    card = dict(devices=F["cloud"]["devices"][:1]); ctx = mp.get_context("spawn"); conn, b = ctx.Pipe(); p = ctx.Process(target=core.cloud_loop, args=(b, partial(runner, F["cloud"]), partial(runner, dict(F["end"], **card)) if a.incloud else None), daemon=True); p.start(); b.close()
    if core.get(conn, 3600) != "ready": raise RuntimeError("The cloud process did not start")
    L = {("small" if r == "end" else r): runner(s) for r, s in F.items() if r != "cloud"}; [r.warm(check=k == "edge") for k, r in L.items()]; P = plan["coefs"]; warm = targets[todo[0]["qid"]] if a.split == "dev" else target(fam, panel(plan, "dev")[0]); core.EOS = tuple(warm["eos"])
    save(RUNS / fam / f"{a.tag}-meta-{int(time.time())}.json", dict(stamp, argv=sys.argv, started=time.strftime("%F %T"), models={k: r.info() for k, r in L.items()}))
    def go(s, ids, limit):
        if s not in ("cloud-AR", "cloud-SD"): return core.generate(ids, L, conn, s, P, net, limit, pace)
        conn.send(("local", ids, limit, None if s == "cloud-AR" else tuple(plan["incloud"]), P["E"])); return core.get(conn)
    every = arms + ["cloud-AR", "cloud-SD"] * a.incloud; label = lambda s: s if isinstance(s, str) else name(s)
    for s in every: go(s, warm["ids"], 24)
    for k, r in enumerate(todo):
        q = targets[r["qid"]]; order = list(every); random.Random(f"{a.tag} {r['qid']}").shuffle(order); trials = {}; gaps = {}
        for g in L.values():
            if hasattr(g, "guard"): g.guard.check()
        for s in order: trials[label(s)] = go(s, q["ids"], plan["limit"])
        for t in trials.values():                                              # each distinct text once
            o = tuple(t["output"])
            if o not in gaps: conn.send(("check", q["ids"], t["output"])); gaps[o] = core.get(conn)
            t["gaps"] = gaps[o]
        save(out(r["qid"]), dict(qid=r["qid"], task=r["task"], stamp=stamp, target=q["digest"], order=[label(s) for s in order], trials=trials)); print(k + 1, r["qid"], "texts", len(gaps), " ".join(f"{t['ms'] / len(t['output']):.1f}" for t in trials.values()), flush=True)
    conn.send(("stop",)); p.join(30)
if __name__ == "__main__": main()
