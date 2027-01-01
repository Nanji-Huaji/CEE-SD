"""Latency of a run whose halves were timed on different machines:
python compose.py FAMILY TAG --groups main,nopre,budget       then analyze.py FAMILY TAG as for a live run
Every model call keeps its measured duration if it was timed on the device of the plan, and takes the recorded curve otherwise (an end
device that only ran steptime.py). clock.retime puts them on one time line with the emulated network, including overlap and cancellation.
Needs collect.py traces --all --device EDGE and collect.py verify --device CLOUD; --cloud-curve does without the latter, for a first look."""
import argparse
import clock, core
from collect import LIMIT, belongs, blocks, digest, folder, panel, path, read, save, sign, target, trace_id
from config import MODELS, RUNS
from plan import curve_digests, name, times
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("family", choices=MODELS); a.add_argument("tag"); a.add_argument("--groups", default="main"); a.add_argument("--plan", default="plan.json"); a.add_argument("--split", default="test", choices=("dev", "test")); a.add_argument("--first", type=int); a.add_argument("--cloud-curve", action="store_true")
    a = a.parse_args(); fam = a.family; plan = read(RUNS / fam / a.plan); dev = plan["devices"]; net = core.Net(); net.__dict__.update(plan["net"])
    if plan["curves"] != curve_digests(fam, dev): raise SystemExit("The call times changed since the plan was frozen")
    if plan["limit"] != LIMIT: raise SystemExit(f"The plan has limit {plan['limit']}, SD_LIMIT is {LIMIT}")
    arms = list(dict.fromkeys(tuple(s) for g in a.groups.split(",") for s in plan["groups"][g])); rows = panel(plan, a.split)[:a.first]; T = times(fam, dev); out = {}; timed = set(); idle = [0, 0]
    incloud = all(path(fam, "incloud", r["qid"]).exists() for r in rows) and not a.cloud_curve
    for r in rows:
        q = target(fam, r); trials = {}
        for s in arms:
            v = belongs(read(path(fam, folder(s), r["qid"])), q, **trace_id(fam, s, plan["coefs"])); own = {t for t in ("edge", "end") if v["device"] == dev[t]}; R = v["rounds"]; off = []
            if not a.cloud_curve:
                c = belongs(read(path(fam, folder(s, "verify"), r["qid"])), q, spec=list(s), model=sign(fam, "cloud"), device=dev["cloud"], blocks=blocks(v)); own.add("cloud"); off = c["off"]; R = [dict(x, cloud=w) for x, w in zip(R, c["calls"], strict=True)]
                if c["idle"]: idle[0] += sum(c["idle"]); idle[1] += sum(w[1] for w in c["calls"])
            timed.add(tuple(sorted(own))); ax = clock.retime(dict(v, rounds=R), T[s[0]], net, own).tolist()
            trials[name(s)] = dict(ms=ax[0], axes=[*ax, len(v["output"]), len(R), sum(x["hit"] for x in R), sum(x["tried"] for x in R)], own=sorted(own), output=v["output"], kind=v["kind"], calls=v["calls"], rounds=R, off=off, gaps=q["gaps"] + [[i, g] for i, _, g in off])
        if incloud: trials |= belongs(read(path(fam, "incloud", r["qid"])), q, model=[sign(fam, "cloud"), sign(fam, "end")], spec=plan["incloud"], device=dev["cloud"])["trials"]
        out[r["qid"]] = dict(qid=r["qid"], task=r["task"], target=q["digest"], trials=trials)
    if len(timed) != 1: raise SystemExit(f"The policies were not all timed on the same devices: {sorted(timed)}")
    timed = timed.pop(); stamp = dict(plan=digest(plan), models={x: sign(fam, x) for x in MODELS[fam]}, split=a.split, native="composed", timed=timed, arms=sorted(trials))
    for k, v in out.items(): save(path(fam, a.tag, k), dict(v, stamp=stamp))
    print(len(out), "prompts,", len(arms), "policies. Timed call by call:", *timed, "| from curves:", *({"cloud", "edge", "end"} - set(timed)))
    if idle[1]: print(f"Cloud calls after a pause as long as a network delay / back to back - 1: {100 * (idle[0] / idle[1] - 1):+.1f}%")
