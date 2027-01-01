"""Record what a replay needs, for every prompt: the cloud model output, and each drafter around it.
python collect.py FAMILY targets            cloud model (with a draft model on the side to go faster; the text is the cloud model text)
python collect.py FAMILY rays --role edge   next token and features at every prefix of the target, and the continuation after every wrong token
Results: RUNS/FAMILY/{targets,rays-ROLE}/*.json. Finished prompts are skipped, so an interrupted run can be resumed."""
import argparse, hashlib, json, os, time
from pathlib import Path
import core
from config import MODELS, RUNS, family, runner
LIMIT = 160; TAIL = 15
def path(fam, what, qid): return RUNS / fam / what / (qid.replace("/", "_") + ".json")
def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(data, separators=(",", ":"))); os.replace(t, p)
def prompts(split=None): return [r for r in json.loads(Path(os.getenv("SD_PROMPTS", Path(__file__).with_name("prompts.json"))).read_text())["rows"] if split in (None, r["split"])]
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
    rows, cache = r.scan(ids + y[:-1], len(y)); tail = {}
    for i in reversed(range(len(y))):                                          # from the end, so that the cache below i is still the target
        if rows[i][0] == y[i]: continue
        cache.crop(len(ids) + i); t = rows[i][0]; T = dict(ids=[], feat=[])
        for _ in range(TAIL): (t, m, e), cache = r.step([t], cache, 1, True); T["ids"].append(int(t)); T["feat"].append([m, e])
        tail[i] = T
    return dict(pred=[x[0] for x in rows], feat=[x[1:] for x in rows], tail=tail)
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("stage", choices=("targets", "rays")); a.add_argument("--role", choices=("edge", "end", "extra")); a.add_argument("--split", choices=("dev", "test")); a.add_argument("--first", type=int, help="only the first N prompts of each split")
    a = a.parse_args(); F = family(a.family); rows = [r for s in ("dev", "test") if a.split in (None, s) for r in prompts(s)[:a.first]]; what = "targets" if a.stage == "targets" else "rays-" + a.role
    todo = [r for r in rows if not path(a.family, what, r["qid"]).exists()]; print(len(todo), "of", len(rows), "to do", flush=True); t0 = time.time()
    if todo and a.stage == "targets":
        enc = tokenizer(F); big, small = runner(F["cloud"]), runner(F["end"]); core.EOS = getattr(big, "eos", ()); info = big.info()
        for k, r in enumerate(todo):
            ids = enc(r["text"]); o = core.cloud_only(big, small, ids, LIMIT, (8, 0, 1), (0, 0, 0))["output"]
            save(path(a.family, what, r["qid"]), dict(r, ids=ids, output=o, eos=list(core.EOS), gaps=big.check(ids, o), info=info)); print(k + 1, r["qid"], len(ids), len(o), round(time.time() - t0), "s", flush=True)
    elif todo:
        r_ = runner(F[a.role])
        for k, r in enumerate(todo):
            q = json.loads(path(a.family, "targets", r["qid"]).read_text()); v = ray(r_, q["ids"], q["output"]); save(path(a.family, what, r["qid"]), dict(qid=r["qid"], info=r_.info(), **v)); print(k + 1, r["qid"], "wrong", len(v["tail"]), "of", len(q["output"]), round(time.time() - t0), "s", flush=True)
