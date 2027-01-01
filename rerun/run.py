"""Measured run of the frozen arms: python run.py FAMILY TAG --groups main,nopre --native a800
The cloud model has its own process, so drafting really overlaps verification; the network is emulated in real time. A tier whose
device in the plan is not --native is paced to the recorded call times of that device. Arms run in a new random order for every prompt.
One file per prompt in RUNS/FAMILY/TAG; finished prompts are skipped."""
import argparse, hashlib, json, multiprocessing as mp, random, sys, time
from functools import partial
import core
from collect import path, prompts, save
from config import MODELS, RUNS, family, runner
from plan import name, times
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("tag"); a.add_argument("--groups", default="main"); a.add_argument("--native", required=True); a.add_argument("--split", default="test"); a.add_argument("--first", type=int); a.add_argument("--plan", default="plan.json"); a.add_argument("--incloud", action="store_true", help="also time plain and speculative decoding inside the cloud")
    a = a.parse_args(); file = RUNS / a.family / a.plan; plan = json.loads(file.read_text()); F = family(a.family); dev = plan["devices"]; net = core.Net(); net.__dict__.update(plan["net"])
    arms = list(dict.fromkeys(tuple(s) for g in a.groups.split(",") for s in plan["groups"][g])); T = times(a.family, dev); pace = {}
    if dev["cloud"] != a.native: raise SystemExit("The cloud model always runs at its own speed; measure on the device of the plan")
    if dev["edge"] != a.native: pace["edge"] = lambda w, n: T["M"]["edge", w](n); pace["small_edge"] = lambda w, n: T["S"]["edge", w](n)
    if dev["end"] != a.native: pace["end"] = lambda w, n: T["E"]["end", w](n)
    rows = prompts(a.split)[:a.first]; out = lambda q: path(a.family, a.tag, q); todo = [r for r in rows if not out(r["qid"]).exists()]; print(len(arms), "arms;", len(todo), "of", len(rows), "prompts to do", flush=True)
    if not todo: return
    ctx = mp.get_context("spawn"); conn, b = ctx.Pipe(); p = ctx.Process(target=core.cloud_loop, args=(b, partial(runner, F["cloud"]), partial(runner, F["end"]) if a.incloud else None), daemon=True); p.start(); b.close()
    if conn.recv() != "ready": raise RuntimeError("The cloud process did not start")
    L = {("small" if r == "end" else r): runner(s) for r, s in F.items() if r != "cloud"}; P = plan["coefs"]; get = lambda r: json.loads(path(a.family, "targets", r["qid"]).read_text()); warm = get(prompts("dev")[0]); core.EOS = tuple(warm["eos"])
    meta = dict(argv=sys.argv, plan=hashlib.sha256(file.read_bytes()).hexdigest(), started=time.strftime("%F %T"), models={k: r.info() for k, r in L.items()}); save(RUNS / a.family / f"{a.tag}-meta-{int(time.time())}.json", meta)
    def local(ids, spec): conn.send(("local", ids, plan["limit"], spec, P["E"])); return conn.recv()
    for s in arms: core.generate(warm["ids"], L, conn, s, P, net, 24, pace)
    for k, r in enumerate(todo):
        q = get(r); order = list(arms); random.Random(f"{a.tag} {r['qid']}").shuffle(order); trials = {}; gaps = {}
        for g in L.values():
            if hasattr(g, "guard"): g.guard.check()
        for s in order: trials[name(s)] = core.generate(q["ids"], L, conn, s, P, net, plan["limit"], pace)
        if a.incloud: trials["cloud-AR"] = local(q["ids"], None); trials["cloud-SD"] = local(q["ids"], tuple(plan["incloud"]))
        for t in trials.values():                                              # each distinct text once
            o = tuple(t["output"])
            if o not in gaps: conn.send(("check", q["ids"], t["output"])); gaps[o] = conn.recv()
            t["gaps"] = gaps[o]
        save(out(r["qid"]), dict(qid=r["qid"], task=r["task"], order=[name(s) for s in order], trials=trials)); print(k + 1, r["qid"], "texts", len(gaps), " ".join(f"{t['ms'] / len(t['output']):.1f}" for t in trials.values()), flush=True)
    conn.send(("stop",)); p.join(30)
if __name__ == "__main__": main()
