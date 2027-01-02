"""Record what a replay needs, for every prompt.
python collect.py FAMILY targets                     output of the cloud model (a draft model only speeds this up)
python collect.py FAMILY rays --role edge            each drafter: next token and features at every prefix of the target, and its continuation after every wrong token
python collect.py FAMILY traces --from screen.json   complete runs of the three-tier policies listed there, judged by the recorded target; no cloud model needed
    --all --device NAME                              two-tier policies too, with every call timed on this device: the edge half of a run on two machines
python collect.py FAMILY verify --device NAME        the cloud half: the cloud model answers the blocks of those traces, timed; --incloud adds decoding inside the cloud
Results: RUNS/FAMILY/{targets,rays-ROLE,traces/POLICY,verify/POLICY,incloud}/*.json. Finished prompts are skipped; records that belong to another target are an error."""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import core
from config import MODELS, RUNS, family, runner
LIMIT = int(os.getenv("SD_LIMIT", 160)); IDLE = 4, 60.0; TAIL = 31                                                         # longest block 15, the guess, and another block
def path(fam, what, qid): return RUNS / fam / what / (qid.replace("/", "_") + ".json")
def read(p): return json.loads(Path(p).read_text())
def digest(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False)); os.replace(t, p)
def prompts(split=None):
    rows = read(os.getenv("SD_PROMPTS", Path(__file__).with_name("prompts.json")))["rows"]
    if len({path("", "", r["qid"]) for r in rows}) != len(rows): raise ValueError("Prompt IDs are not unique")
    return [r for r in rows if split in (None, r["split"])]
def panel(plan, split):
    """the prompts of a frozen plan, all of them and in its order"""
    by = {r["qid"]: r for r in prompts(split)}; lost = [q for q in plan[split + "_prompts"] if q not in by]
    if lost: raise ValueError(f"Prompts of the plan are missing from the manifest: {lost[:3]}")
    return [by[q] for q in plan[split + "_prompts"]]
def sign(fam, role):
    """identity of the model in a role, whatever card it runs on"""
    return digest({k: v for k, v in MODELS[fam][role].items() if k != "devices"})
def target(fam, r):
    """recorded target of prompt r, checked against the prompt; adds its digest"""
    q = read(path(fam, "targets", r["qid"]))
    if any(q[k] != r[k] for k in r): raise ValueError(f"The target of {r['qid']} belongs to another prompt")
    if q["limit"] != LIMIT: raise ValueError(f"Targets were recorded with limit {q['limit']}, now SD_LIMIT is {LIMIT}")
    if q["model"] != sign(fam, "cloud"): raise ValueError("Targets come from another cloud model")
    if len(q["output"]) > LIMIT or len(q["output"]) < LIMIT and q["output"][-1] not in q["eos"]: raise ValueError(f"The target of {r['qid']} ends neither at the limit nor at EOS")
    q["digest"] = digest([q["ids"], q["output"], q["eos"], q["limit"], q["model"]]); return q
def belongs(v, q, **want):
    """v was recorded for target q, by the models, policy and predictors in want"""
    for k, x in dict(want, target=q["digest"]).items():
        if v.get(k) != x: raise ValueError(f"A record of {q['qid']} belongs to another {k}")
    return v
def ray_id(fam, role): return dict(role=role, model=sign(fam, role))
def trace_id(fam, spec, coefs): return dict(spec=list(spec), coefs=digest(coefs), models=[sign(fam, r) for r in ("edge", "end", "extra") if r != "extra" or spec[0] == "S" and r in MODELS[fam]])
def folder(spec, what="traces"): return what + "/" + "_".join(map(str, spec))
def blocks(v):
    """identity of what a trace sent to the cloud"""
    return digest([[r["send"], r["a"]] for r in v["rounds"]])
def mixed(jobs, seed):
    """prompt by prompt, policies in random order, so that a drifting card does not favour a policy"""
    by = {}
    for s, r in jobs: by.setdefault(r["qid"], []).append((s, r))
    for q, v in by.items(): random.Random(f"{seed} {q}").shuffle(v)
    return [x for v in by.values() for x in v]
def answer(big, q, rounds, idle=0):
    """the cloud model itself on the recorded blocks: [width, ms] of every call, and [position, token, gap] where its answer differs from the record"""
    node = core.Node(big, "cloud", []); y = q["output"]; seq = list(q["ids"]); node.run(seq[:-1], 1, "prefill"); p = 0; calls = []; off = []
    for r in rounds:
        if idle: core.wait_until(core.now() + idle)
        got = node.run(seq + r["send"], r["n"] + 1, "verify"); calls.append([node.log[-1][2], round(node.log[-1][4], 3)]); new = y[p:p + r["a"] + 1]; k = core.lcp(got, new)
        if k < len(new): off.append([p + k, got[k]])
        seq += new; p += len(new)
    if p != len(y): raise RuntimeError("The blocks do not cover the target")
    node.cache = None; gap = lambda i, out: [g for j, g in big.check(q["ids"], out) if j == i]
    return calls, [[i, t, max(gap(i, y[:i + 1]) + gap(i, y[:i] + [t]), default=0.0)] for i, t in off]
def tokenizer(F):
    """text -> prompt IDs with the chat template of the cloud model; all models of a family must share the vocabulary"""
    if F["cloud"]["kind"] == "fake": V = F["cloud"]["fake"]["vocab"]; return lambda s: [hashlib.blake2b(f"{i}{s}".encode()).digest()[0] % V for i in range(12)]
    from transformers import AutoTokenizer
    T = {r: AutoTokenizer.from_pretrained(s["folder"], local_files_only=True) for r, s in F.items()}; ref = T["cloud"].get_vocab()
    for r, t in T.items():
        d = {k for k, v in t.get_vocab().items() if ref.get(k) != v}
        if d: raise ValueError(f"{r} tokenizer differs from the cloud tokenizer: {sorted(d)[:5]}")
    return lambda s: T["cloud"].apply_chat_template([dict(role="user", content=s)], add_generation_prompt=True)
def ray(r, ids, y):
    """step by step, as in live drafting: a single pass over the target rounds differently and can move a stopping decision"""
    _, cache = r.step(ids[:-1], None, 1, False); rows = []; tail = {}
    for t in [ids[-1]] + y[:-1]: v, cache = r.step([t], cache, 1, True); rows.append([int(v[0]), *v[1:]])
    for i in reversed(range(len(y))):                                          # from the end, so that the cache below i is still the target
        if rows[i][0] == y[i]: continue
        cache.crop(len(ids) + i); t = rows[i][0]; T = dict(ids=[], feat=[])
        for _ in range(TAIL): (t, m, e), cache = r.step([t], cache, 1, True); T["ids"].append(int(t)); T["feat"].append([m, e])
        tail[i] = T
    return dict(pred=[x[0] for x in rows], feat=[x[1:] for x in rows], tail=tail)
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("stage", choices=("targets", "rays", "traces", "verify")); a.add_argument("--role", choices=("edge", "end", "extra")); a.add_argument("--from", dest="source", default="plan.json"); a.add_argument("--groups", help="default: all groups of the plan"); a.add_argument("--all", action="store_true"); a.add_argument("--device"); a.add_argument("--incloud", action="store_true"); a.add_argument("--split", choices=("dev", "test")); a.add_argument("--first", type=int, help="only the first N prompts of each split (traces: of the plan)")
    a = a.parse_args(); F = family(a.family); rows = [r for s in ("dev", "test") if a.split in (None, s) for r in prompts(s)[:a.first]]; fam = a.family; t0 = time.time()
    def todo(what, **want):
        out = []
        for r in rows:
            if not path(fam, what, r["qid"]).exists(): out.append(r)
            elif what != "targets": belongs(read(path(fam, what, r["qid"])), target(fam, r), **want)
            else: target(fam, r)
        print(what, len(out), "of", len(rows), "to do", flush=True); return out
    if a.stage == "targets" and (T := todo("targets")):
        enc = tokenizer(F); big, small = runner(F["cloud"]), runner(F["end"]); core.EOS = getattr(big, "eos", ()); info = big.info()
        for k, r in enumerate(T):
            ids = enc(r["text"]); o = core.cloud_only(big, small, ids, LIMIT, (8, 0, 1), (0, 0, 0))["output"]
            save(path(fam, "targets", r["qid"]), dict(r, ids=ids, output=o, eos=list(core.EOS), limit=LIMIT, model=sign(fam, "cloud"), gaps=big.check(ids, o), info=info)); print(k + 1, r["qid"], len(ids), len(o), round(time.time() - t0), "s", flush=True)
    elif a.stage == "rays" and (T := todo("rays-" + a.role, **ray_id(fam, a.role))):
        m = runner(F[a.role])
        for k, r in enumerate(T):
            q = target(fam, r); v = ray(m, q["ids"], q["output"]); save(path(fam, "rays-" + a.role, r["qid"]), dict(qid=r["qid"], target=q["digest"], **ray_id(fam, a.role), info=m.info(), **v)); print(k + 1, r["qid"], "wrong", len(v["tail"]), "of", len(q["output"]), round(time.time() - t0), "s", flush=True)
    elif a.stage in ("traces", "verify"):
        plan = read(RUNS / fam / a.source); rows = [r for s in ("dev", "test") if a.split in (None, s) and s + "_prompts" in plan for r in panel(plan, s)[:a.first]]; groups = a.groups.split(",") if a.groups else list(plan["groups"]); arms = list(dict.fromkeys(tuple(s) for g in groups for s in plan["groups"][g] if a.all or a.stage == "verify" or s[0] == "T")); dev = dict(device=a.device) if a.device else {}; meta = lambda L: save(RUNS / fam / f"{a.stage}-meta-{int(time.time())}.json", dict(argv=sys.argv, started=time.strftime("%F %T"), device=a.device, models={k: r.info() for k, r in L.items()}))
        if (a.all or a.stage == "verify") and not a.device: raise SystemExit("--device: name of the card these calls are timed on")
    if a.stage == "verify":
        if a.device != plan["devices"]["cloud"]: raise SystemExit("The plan has the cloud model on " + plan["devices"]["cloud"])
        cid = lambda s: dict(spec=list(s), model=sign(fam, "cloud"), **dev); T = mixed([(s, r) for s in arms for r in todo(folder(s, "verify"), **cid(s))], "verify"); iid = dict(model=[sign(fam, "cloud"), sign(fam, "end")], spec=plan["incloud"], **dev); I = todo("incloud", **iid) if a.incloud else []; first = {r["qid"] for r in rows[:IDLE[0]]}
        if T or I: big = runner(F["cloud"]); big.warm(draft=False); meta(dict(cloud=big))
        for k, (s, r) in enumerate(T):
            q = target(fam, r); v = belongs(read(path(fam, folder(s), r["qid"])), q, **trace_id(fam, s, plan["coefs"])); core.EOS = tuple(q["eos"])
            if hasattr(big, "guard"): big.guard.check()
            if k == 0: answer(big, q, v["rounds"])
            calls, off = answer(big, q, v["rounds"]); idle = [c[1] for c in answer(big, q, v["rounds"], IDLE[1])[0]] if r["qid"] in first else None
            save(path(fam, folder(s, "verify"), r["qid"]), dict(qid=r["qid"], target=q["digest"], blocks=blocks(v), calls=calls, off=off, idle=idle, **cid(s))); print(k + 1, "of", len(T), s, r["qid"], "differs", off, round(time.time() - t0), "s", flush=True)
        if I: small = runner(dict(F["end"], devices=F["cloud"]["devices"][:1])); small.warm(check=False)
        for k, r in enumerate(I):
            q = target(fam, r); core.EOS = tuple(q["eos"]); go = lambda spec, n: core.cloud_only(big, small, q["ids"], n, spec, plan["coefs"]["E"]); spec = tuple(plan["incloud"])
            if k == 0: go(None, 24), go(spec, 24)
            two = [("cloud-AR", None), ("cloud-SD", spec)]; random.Random(r["qid"]).shuffle(two); t = {n: go(x, LIMIT) for n, x in two}
            for v in t.values(): v["gaps"] = big.check(q["ids"], v["output"])
            save(path(fam, "incloud", r["qid"]), dict(qid=r["qid"], target=q["digest"], trials=t, **iid)); print("in-cloud", k + 1, "of", len(I), r["qid"], round(time.time() - t0), "s", flush=True)
    elif a.stage == "traces":
        T = mixed([(s, r) for s in arms for r in todo(folder(s), **trace_id(fam, s, plan["coefs"]), **dev)], "traces")
        if T:
            L = dict(edge=runner(F["edge"]), small=runner(F["end"]))
            if "extra" in F and any(s[0] == "S" for s, _ in T): L["extra"] = runner(F["extra"])
            for k, r in L.items(): r.warm(check=k == "edge")
            meta(L); q = target(fam, T[0][1]); core.EOS = tuple(q["eos"])
            for s in dict.fromkeys(s for s, _ in T): core.generate(q["ids"], L, core.Oracle(q["ids"], q["output"]), s, plan["coefs"], core.Net(), min(24, LIMIT), trace=True)
        for k, (s, r) in enumerate(T):
            for g in L.values():
                if hasattr(g, "guard"): g.guard.check()
            q = target(fam, r); core.EOS = tuple(q["eos"]); v = core.generate(q["ids"], L, core.Oracle(q["ids"], q["output"]), s, plan["coefs"], core.Net(), LIMIT, trace=True)
            if v["output"] != q["output"]: raise RuntimeError("The trace left the target")
            save(path(fam, folder(s), r["qid"]), dict(v, qid=r["qid"], target=q["digest"], device=a.device, **trace_id(fam, s, plan["coefs"]))); print(k + 1, "of", len(T), s, r["qid"], round(time.time() - t0), "s", flush=True)
