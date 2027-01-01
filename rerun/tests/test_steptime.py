from collections import Counter
import json

import pytest

from config import family
from model import FakeRunner, Runner
import steptime


def test_load(tmp_path):
    path = tmp_path / "times.json"
    rows = {w: {"median": v} for w, v in [(10, 20), (1, 5), (2, 4), (4, 8), (6, 12), (8, 16)]}
    path.write_text(json.dumps({"rows": rows}))
    f = steptime.load(path)
    assert f.max_width == 10
    assert [f(x) for x in (0, 1, 2, 3, 4, 7.5, 10, 12)] == [5, 5, 5, 6, 8, 15, 20, 24]
    path.write_text(json.dumps({"rows": {"1": {"median": 5}, "2": {"median": 4}}}))
    assert steptime.load(path)(100) == 5


@pytest.mark.parametrize("what,limit", [("draft", 18), ("check", 24), ("verify", 24)])
def test_measure(what, limit, monkeypatch):
    ids = list(range(500))
    calls = []
    clock = 0

    class Probe(FakeRunner):
        def step(self, chunk, cache=None, keep=1, feats=False):
            nonlocal clock
            if cache is not None:
                c = len(cache)
                assert cache == ids[:c] and chunk == ids[c:c + len(chunk)]
                assert (keep, feats) == ((1, True) if what == "draft" else (len(chunk), False))
                clock += 1 if len(calls) < 3 * len(pairs) else 2
                calls.append((len(chunk), c))
            return super().step(chunk, cache, keep, feats)

    pairs = [(w, c) for w in range(1, limit + 1) for c in (150, 300, 450)]
    # Integer seconds keep the simulated doubling exact.
    monkeypatch.setattr(steptime, "perf_counter", lambda: clock)
    rows, drift = steptime.measure(Probe(500, 42, 1), ids, what, repeats=2)
    assert Counter(calls) == Counter(pairs * 4)
    assert calls[:len(pairs)] != calls[len(pairs):2 * len(pairs)]
    assert drift == dict(first_ms=1000, second_ms=2000, pct=100)
    assert set(rows) == {str(w) for w, _ in pairs}
    for row in rows.values():
        assert row == dict(median=1500, p10=1000, p90=2000, n=6,
                           by_context={"150": 1500, "300": 1500, "450": 1500})


def test_gpu(monkeypatch):
    tiny = family("tiny")
    if not all(any(s["folder"].glob("model*.safetensors")) for s in tiny.values()):
        pytest.skip("tiny models unavailable")
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(steptime, "CONTEXTS", (150,))
    for role, what in (("end", "draft"), ("edge", "check"), ("cloud", "verify")):
        ids = steptime.tokens(tiny[role]["folder"])
        rows, drift = steptime.measure(Runner(tiny[role]), ids, what, repeats=2)
        assert len(rows) == (18 if what == "draft" else 24)
        assert all(0 < r["p10"] <= r["median"] <= r["p90"] for r in rows.values())
        assert drift["first_ms"] > 0 and drift["second_ms"] > 0
