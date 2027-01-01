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
    d = tmp_path_factory.mktemp("flow"); env = dict(os.environ, SD_RUNS=str(d / "runs"), SD_MODELS_JSON=str(d / "models.json"), SD_PROMPTS=str(d / "prompts.json"), PYTHONDONTWRITEBYTECODE="1")
    (d / "models.json").write_text(json.dumps(dict(fam=FAKE))); (d / "runs/times").mkdir(parents=True)
    for r, v in SPEED.items():
        for w, (a, b) in v.items(): (d / f"runs/times/dev-{r}-{w}.json").write_text(json.dumps(dict(rows={str(n): dict(median=a + b * n) for n in range(1, 25)})))
    (d / "prompts.json").write_text(json.dumps(dict(rows=[dict(qid=f"t/{s}{i}", task="t", split=s, text=f"{s}{i}") for s, n in (("dev", 6), ("test", 5)) for i in range(n)])))
    def go(*a, ok=True):
        r = subprocess.run([sys.executable, *a], cwd=CODE, env=env, capture_output=True, text=True, timeout=100); assert (r.returncode == 0) == ok, r.stdout[-1500:] + r.stderr[-3000:]; return r.stdout
    go("collect.py", "fam", "targets")
    for r in ("edge", "end", "extra"): go("collect.py", "fam", "rays", "--role", r)
    assert "0 of 11 to do" in go("collect.py", "fam", "rays", "--role", "end"); log = go("plan.py", "fam", "--devices", "cloud=dev,edge=dev,end=dev"); go("plan.py", "fam", "--devices", "cloud=dev,edge=dev,end=dev", ok=False); return d / "runs/fam", go, log

def test_plan(flow):
    p = json.loads((flow[0] / "plan.json").read_text()); assert set(p["groups"]) == {"main", "nopre", "ablation"} and p["policies"] == dict(two=1632, three=336)
    m, o = p["groups"]["main"], p["groups"]["nopre"]; assert m[0][0] == "T" and m[0][5] == "B" and m[1][5] == "A" and {s[0] for s in m[2:]} == set("EMS"); assert all(s[5] == "-" for s in o) and o[0][0] == "T"; assert not set(p["dev_prompts"]) & set(p["test_prompts"])
    assert all(c[1] > -5 for c in p["coefs"].values())

def test_run_and_analysis(flow):
    d, go, _ = flow; go("run.py", "fam", "live", "--groups", "main,nopre,ablation", "--native", "other", ok=False)
    q = json.loads((d / "plan.json").read_text()); q["devices"] = dict(cloud="fast", edge="dev", end="dev"); (d / "plan2.json").write_text(json.dumps(q))   # fakes are instantaneous: pace the edge and the end, leave the cloud
    for r, v in SPEED["cloud"].items(): (d.parent / "times/fast-cloud-verify.json").write_text(json.dumps(dict(rows={str(n): dict(median=.2) for n in range(1, 25)})))
    go("run.py", "fam", "live", "--groups", "main,ablation", "--native", "fast", "--incloud", "--first", "3", "--plan", "plan2.json"); assert "2 of 5" in go("run.py", "fam", "live", "--groups", "main,ablation", "--native", "fast", "--incloud", "--plan", "plan2.json")
    print(go("analyze.py", "fam", "live", "--groups", "main,ablation", "--plan", "plan2.json", "--draws", "50")); a = json.loads((d / "live.json").read_text()); assert a["prompts"] == 5 and a["checks"]["same_text_prompts"] == 5 and a["checks"]["off_argmax"] == 0
    for k, v in a["replay"].items(): assert abs(v[0]) < 1.5 and abs(v[1]) < 4, (k, v)
    for f in (d / "live").glob("*.json"):
        q = json.loads(f.read_text()); t = json.loads((d / "targets" / f.name).read_text())["output"]; assert all(x["output"] == t for x in q["trials"].values()) and {"cloud-AR", "cloud-SD"} <= set(q["trials"])

def test_replay(flow):
    d, go, _ = flow; print(go("analyze.py", "fam", "--replay", "--draws", "30")); r = json.loads((d / "replay.json").read_text()); assert len(r) == 16 and all(np.isfinite(x["costs"]).all() for v in r.values() for x in v.values())
    m = next(iter(r["main arms"])); assert r["open menu"][m]["margin"] <= r["main arms"][m]["margin"] + 1e-6; assert r["wan 300 ms"][m]["costs"][0] > r["wan 25 ms"][m]["costs"][0]

def test_fit_recovers_a_known_rule():
    g = np.random.default_rng(0); qs = []; w = (-.4, .7, -.5)
    for _ in range(20):
        f = np.c_[g.exponential(3, 150), g.exponential(1, 150)]; ok = g.random(150) < 1 / (1 + np.exp(-(w[0] + f @ w[1:]))); r = dict(pred=[int(o) for o in ok], feat=f.tolist()); qs.append(dict(output=[1] * 150, rays=dict(small=r, edge=dict(r, pred=[1] * 75 + [0] * 75))))
    try: got = plan.fit(qs)["E"]
    except ValueError: pytest.fail("degenerate data")
    assert got == pytest.approx(w, abs=.2)

def test_front():
    B = np.array([[1, 5], [2, 2], [5, 1], [3, 3], [2, 2]]); assert sorted(B[plan.front(B)].tolist()) == [[1, 5], [2, 2], [5, 1]]; g, w = plan.margin(B, [2, 2]); assert g == pytest.approx(0) and sum(w.values()) == pytest.approx(1)
