"""Record what a replay needs, for every prompt.
python collect.py FAMILY targets                     output of the cloud model (a draft model only speeds this up)
python collect.py FAMILY rays --role edge            each drafter: next token and features at every prefix of the target, and its continuation after every wrong token
python collect.py FAMILY traces --from screen.json   complete runs of the three-tier policies listed there, judged by the recorded target; no cloud model needed
Results: RUNS/FAMILY/{targets,rays-ROLE,traces/POLICY}/*.json. Finished prompts are skipped; records that belong to another target are an error."""
import argparse, hashlib, json, os, time
from pathlib import Path
import core
from config import MODELS, RUNS, family, runner
LIMIT = int(os.getenv("SD_LIMIT", 160)); TAIL = 31                                                         # longest block 15, the guess, and another block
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
def trace_id(fam, spec, coefs): return dict(spec=list(spec), coefs=digest(coefs), models=[sign(fam, "edge"), sign(fam, "end")])
def folder(spec): return "traces/" + "_".join(map(str, spec))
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
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("stage", choices=("targets", "rays", "traces")); a.add_argument("--role", choices=("edge", "end", "extra")); a.add_argument("--from", dest="source", default="plan.json"); a.add_argument("--split", choices=("dev", "test")); a.add_argument("--first", type=int, help="only the first N prompts of each split (traces: of the plan)")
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
    elif a.stage == "traces":
        plan = read(RUNS / fam / a.source); rows = [r for s in ("dev", "test") if a.split in (None, s) and s + "_prompts" in plan for r in panel(plan, s)[:a.first]]; arms = list(dict.fromkeys(tuple(s) for g in plan["groups"].values() for s in g if s[0] == "T")); T = [(s, r) for s in arms for r in todo(folder(s), **trace_id(fam, s, plan["coefs"]))]
        if T: L = dict(edge=runner(F["edge"]), small=runner(F["end"]))
        for k, (s, r) in enumerate(T):
            q = target(fam, r); core.EOS = tuple(q["eos"]); v = core.generate(q["ids"], L, core.Oracle(q["ids"], q["output"]), s, plan["coefs"], core.Net(), LIMIT, trace=True)
            if v["output"] != q["output"]: raise RuntimeError("The trace left the target")
            save(path(fam, folder(s), r["qid"]), dict(v, qid=r["qid"], target=q["digest"], **trace_id(fam, s, plan["coefs"]))); print(k + 1, "of", len(T), s, r["qid"], round(time.time() - t0), "s", flush=True)
