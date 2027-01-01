"""The whole experiment with fake models: collect, plan, run, analyse, as separate processes, and the pieces of the analysis."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pytest
CODE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CODE))
import plan
FAKE = {r: dict(id=r, folder=r, kind="fake", devices=[0], fake=dict(vocab=300, seed=i, agree=a)) for i, (r, a) in enumerate(dict(cloud=1.0, edge=.9, end=.75, extra=.8).items())}
SPEED = dict(cloud=dict(verify=(12, .1)), edge=dict(draft=(1.6, .02), check=(2.0, .05)), end=dict(draft=(.8, .02)), extra=dict(draft=(.7, .02)))

@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    d = tmp_path_factory.mktemp("flow"); env = dict(os.environ, SD_RUNS=str(d / "runs"), SD_MODELS_JSON=str(d / "models.json"), SD_PROMPTS=str(d / "prompts.json"), PYTHONDONTWRITEBYTECODE="1", SD_LIMIT="48")
    (d / "models.json").write_text(json.dumps(dict(fam=FAKE))); (d / "runs/times").mkdir(parents=True)
    def curve(dev, r, w, a, b): (d / f"runs/times/{dev}-{r}-{w}.json").write_text(json.dumps(dict(rows={str(n): dict(median=a + b * n) for n in range(1, 25)})))
    for r, v in SPEED.items():
        for w, (a, b) in v.items(): curve("dev", r, w, a, b)
    curve("fast", "cloud", "verify", .2, 0); curve("fast", "end", "draft", .1, 0)   # fakes are nearly instantaneous: only the edge and the end can be paced
    (d / "prompts.json").write_text(json.dumps(dict(rows=[dict(qid=f"t/{s}{i}", task="t", split=s, text=f"{s}{i}") for s, n in (("dev", 6), ("test", 5)) for i in range(n)])))
    def go(*a, ok=True):
        r = subprocess.run([sys.executable, *a], cwd=CODE, env=env, capture_output=True, text=True, timeout=200); assert (r.returncode == 0) == ok, r.stdout[-1500:] + r.stderr[-3000:]; return r.stdout + r.stderr
    go("collect.py", "fam", "targets")
    for r in ("edge", "end", "extra"): go("collect.py", "fam", "rays", "--role", r)
    assert "0 of 11 to do" in go("collect.py", "fam", "rays", "--role", "end")
    for c, sc, p in (("dev", "screen.json", "plan.json"), ("fast", "screen2.json", "plan2.json")):
        go("plan.py", "fam", "screen", "--devices", f"cloud={c},edge=dev,end=dev", "--screen", sc); go("collect.py", "fam", "traces", "--from", sc, "--split", "dev"); log = go("plan.py", "fam", "freeze", "--screen", sc, "--plan", p); print(log); go("collect.py", "fam", "traces", "--from", p, "--split", "test")
    assert "frozen once" in go("plan.py", "fam", "freeze", ok=False); return d / "runs/fam", go

def test_plan(flow):
    p = json.loads((flow[0] / "plan.json").read_text()); assert set(p["groups"]) == {"main", "nopre", "ablation"} and p["policies"] == dict(two=2385, three=510)
    m, o = p["groups"]["main"], p["groups"]["nopre"]; assert m[0][0] == "T" and m[0][5] == "B" and m[1][5] == "A" and {s[0] for s in m[2:]} == set("EMS"); assert all(s[5] == "-" for s in o) and o[0][0] == "T"; assert not set(p["dev_prompts"]) & set(p["test_prompts"])
    for a, v in p["dev"].items():
        if a not in ("shortlist_gap", "pre_drafted"): assert set(v["mix"]) <= {plan.name(tuple(s)) for g in ("main", "nopre") for s in p["groups"][g]}
    assert all(-1e-6 < v < 3 for v in p["dev"]["shortlist_gap"].values()), p["dev"]["shortlist_gap"]

def test_run_and_analysis(flow):
    d, go = flow; R = ("run.py", "fam", "live", "--native", "fast", "--incloud", "--plan", "plan2.json"); A = ("analyze.py", "fam", "live", "--groups", "main,ablation", "--plan", "plan2.json", "--draws", "50")
    assert "own speed" in go("run.py", "fam", "x", "--native", "other", ok=False); go(*R, "--groups", "main,ablation", "--first", "3"); assert "3 of 5 test prompts" in go(*A, ok=False); go(*A, "--partial"); assert "another plan" in go(*R, "--groups", "main", ok=False)
    assert "2 of 5" in go(*R, "--groups", "main,ablation"); print(go(*A)); assert "do not belong" in go("analyze.py", "fam", "live", ok=False); a = json.loads((d / "live.json").read_text()); assert len(a["prompts"]) == 5 and a["checks"]["beyond_tie"] == 0 and a["checks"]["same_text_prompts"] == 5 and a["checks"]["off_argmax"] == 0
    assert len(a["replay"]) > 8
    for k, v in a["replay"].items(): assert len(v["prompts"]) == 5 and v["diff"][0] == 0 and abs(v["diff"][1]) < 4, (k, v)
    assert all(abs(x) < 3 for v in a["speed"].values() for k, x in v.items() if k != "cloud"), a["speed"]
    for f in (d / "live").glob("*.json"):
        q = json.loads(f.read_text()); t = json.loads((d / "targets" / f.name).read_text())["output"]; assert all(x["output"] == t for x in q["trials"].values()) and {"cloud-AR", "cloud-SD"} <= set(q["trials"])
    f = d / "live/t_dev0.json"; f.write_text("{}"); assert "not in the test panel" in go(*A, ok=False); f.unlink()

def test_replay(flow):
    d, go = flow; print(go("analyze.py", "fam", "--replay", "--draws", "20")); r = json.loads((d / "plan-replay.json").read_text())["results"]; assert len(r) == 17 and all(np.isfinite(x["costs"]).all() for v in r.values() for x in v.values())
    m = next(iter(r["shortlist"])); assert r["full menu"][m]["margin"] <= r["shortlist"][m]["margin"] + 1e-6; assert r["wan 300 ms"][m]["costs"][0] > r["wan 25 ms"][m]["costs"][0]

def test_decision(flow):
    d, go = flow; go("analyze.py", "fam", "--replay", "--draws", "20", "--plan", "plan2.json"); print(go("analyze.py", "fam", "live", "--decide", "--plan", "plan2.json")); v = json.loads((d / "live-decision.json").read_text()); assert v["supported"] == all(v["checks"].values()) and v["checks"]["replay predicts cloud calls within 1%"] and v["checks"]["no output beyond a tie"]
    assert "same complete test panel" in go("analyze.py", "fam", "live", "--decide", ok=False)

def test_foreign_records_are_refused(flow):
    """another target, prompt, output limit, model, role or manifest must stop the work, not be skipped over"""
    d, go = flow; R = ("collect.py", "fam", "rays", "--role", "edge")
    def spoil(f, change, *cmds):
        old = f.read_text()
        try: f.write_text(change(json.loads(old))); return [go(*c, ok=False) for c in cmds]
        finally: f.write_text(old)
    t = d / "targets/t_dev0.json"; J = json.dumps; assert "ends neither" in spoil(t, lambda q: J(dict(q, output=q["output"][:-1])), R)[0]; assert "another target" in spoil(t, lambda q: J(dict(q, output=[1] * 48)), R)[0]; assert "another prompt" in spoil(t, lambda q: J(dict(q, split="test")), R)[0]; assert "recorded with limit" in spoil(t, lambda q: J(dict(q, limit=47)), R)[0]
    e = d / "rays-edge/t_test0.json"; replay = ("analyze.py", "fam", "--replay", "--draws", "5"); assert "another role" in spoil(e, lambda q: (d / "rays-end/t_test0.json").read_text(), replay)[0]
    def other(m): m["fam"]["edge"]["fake"]["agree"] = .1; return J(m)
    a, b, c = spoil(d.parents[1] / "models.json", other, R, replay, ("run.py", "fam", "live", "--native", "fast", "--incloud", "--plan", "plan2.json", "--groups", "main,ablation")); assert "another model" in a and "another model" in b and "another plan" in c
    drop = lambda m: J(dict(rows=m["rows"][:-1])); twice = lambda m: J(dict(rows=m["rows"][:-1] + m["rows"][-2:-1])); P = d.parents[1] / "prompts.json"; assert "missing from the manifest" in spoil(P, drop, replay)[0] and "not unique" in spoil(P, twice, replay)[0]

def test_bootstrap_matches_a_direct_loop():
    import analyze
    g = np.random.default_rng(3); X = g.uniform(1, 9, (9, 6, 3)); N = g.integers(1, 9, (9, 6)).astype(float); D = analyze.draws(9, 40); got = analyze.boot(X, N, [0, 1], [2, 3, 4, 5], D)
    for o, t in enumerate((0, 1)):
        f = lambda s: plan.margin(X[s][:, 2:].sum(0) / N[s][:, 2:].sum(0)[:, None], X[s][:, t].sum(0) / N[s][:, t].sum()); m, w = f(np.arange(9)); assert got[o][0] == pytest.approx(m) and got[o][1] == pytest.approx(np.percentile([f(d)[0] for d in D], [5, 95]).tolist()) and got[o][2] == pytest.approx(w)

def test_fit_recovers_a_known_rule():
    g = np.random.default_rng(0); qs = []; w = (-.4, .7, -.5)
    for _ in range(20):
        f = np.c_[g.exponential(3, 150), g.exponential(1, 150)]; ok = g.random(150) < 1 / (1 + np.exp(-(w[0] + f @ w[1:]))); r = dict(pred=[int(o) for o in ok], feat=f.tolist()); qs.append(dict(output=[1] * 150, rays=dict(small=r, edge=dict(r, pred=[1] * 75 + [0] * 75))))
    try: got = plan.fit(qs)["E"]
    except ValueError: pytest.fail("degenerate data")
    assert got == pytest.approx(w, abs=.2)

def test_front():
    B = np.array([[1, 5], [2, 2], [5, 1], [3, 3], [2, 2]]); assert sorted(B[plan.front(B)].tolist()) == [[1, 5], [2, 2], [5, 1]]; g, w = plan.margin(B, [2, 2]); assert g == pytest.approx(0) and sum(w.values()) == pytest.approx(1)
