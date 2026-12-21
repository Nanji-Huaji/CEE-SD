"""Tiny offline CE/CEE runs with short outputs and a reduced window grid."""

import hashlib
import json

import pytest

from simulator.traces import load_traces


def _digest(manifest):
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def _trace(arm, w):
    if arm == "A":
        return [[0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0]]
    if arm == "E":
        # The first acceptance and correction precede the draft continuation.
        return [[1, 2 + int(w.split("+")[1]), 2, 2, 0, 0]]  # EOS clips the bonus.
    return [[0, int(w), 1, 2, 0, 0]]


def _trial(temps=(0.0,)):
    manifest = [["warmup", 100, "warm", 10]]
    for split, size in (("valid", 12), ("test", 48)):
        for i in reversed(range(size)):
            manifest.append([split, i, f"{split}-{i}", i + 10])
    grid = {"A": ["ar"], "C": ["5", "7", "10"], "E": ["1+6", "5+5"], "F": ["7", "10"]}
    inputs = dict(
        manifest=manifest, digest=_digest(manifest), grid=grid, eos=99, temps=temps
    )
    choices, rows = {}, []
    for t in temps:
        choices[str(t)] = {
            "b20-n50-q50": dict(A="ar", C="5" if t == 0.8 else "7", E="1+6", F="7"),
            "b20-n50-q0": dict(A="ar", C="7" if t == 0.8 else "5", E="5+5", F="10"),
        }
        for split, i, pid, length in manifest[1:]:
            for arm, widths in grid.items():
                for w in widths:
                    rows.append(dict(
                        split=split, index=i, prompt_id=pid, prompt_len=length,
                        temp=t, seed=10_000_000 + 100 * i + round(10 * t),
                        arm=arm, window=w, time=1.0, correct=False, verified=2,
                        gen_ids=[ord(arm), 99], trace=_trace(arm, w), extra="preserve",
                    ))
    return inputs, choices, {"runs": len(rows)}, rows


def _save(path, inputs, choices, done, rows):
    for name, data in (("inputs", inputs), ("choices", choices), ("done", done)):
        (path / f"{name}.json").write_text(json.dumps(data))
    (path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_frozen_policies_preserve_paired_raw_rows(tmp_path):
    trial = _trial((0.8, 0.0, 0.2))
    _save(tmp_path, *trial)
    result = load_traces(tmp_path)
    assert list(result) == list("ACEF")
    pairs = [(t, i) for t in (0.0, 0.2, 0.8) for i in range(48)]
    for arm, rows in result.items():
        assert [(r["temp"], r["index"]) for r in rows] == pairs
        assert all(r["split"] == "test" and r["arm"] == arm for r in rows)
        assert all(r["window"] == trial[1][str(r["temp"])]["b20-n50-q50"][arm]
                   for r in rows)
    assert result["E"][0] == next(
        r for r in trial[-1] if r["prompt_id"] == "test-0" and r["temp"] == 0
        and r["arm"] == "E" and r["window"] == "1+6"
    )
    anchor = load_traces(tmp_path, "anchor", (0.2,))
    for arm, w in zip("ACEF", ("ar", "10", "5+5", "10"), strict=True):
        assert [r["window"] for r in anchor[arm]] == [w] * 48
    custom = load_traces(tmp_path, "b20-n50-q0", (0.8, 0))
    assert [r["window"] for r in custom["C"]] == ["5"] * 48 + ["7"] * 48


@pytest.mark.parametrize("change", [
    {"prompt_id": "valid-0"}, {"prompt_len": 1}, {"seed": 0}, {"verified": 1},
    {"time": float("inf")}, {"correct": 0}, {"gen_ids": [99, 1]}, {"gen_ids": [1, 3]},
    {"trace": [[1, 8, 1, 2, 0, 1]]},  # nonzero payload in shared sampling
    {"trace": [[1, 7, 1, 2, 0, 0]]},  # wrong outer width
    {"trace": [[1, 8, 1, 1, 0, 0]]},  # wrong committed total
    {"trace": [[1, 8, 1, 1, 0, 0], [1, 8, 0, 1, 0, 0]]},  # clips before final round
])
def test_reject_bad_request_or_billing(tmp_path, change):
    trial = _trial()
    row = next(r for r in trial[-1] if r["split"] == "test" and r["arm"] == "E")
    row.update(change)
    _save(tmp_path, *trial)
    with pytest.raises(ValueError, match="rows.jsonl:"):
        load_traces(tmp_path, temps=(0.0,))


def test_generation_limit_and_ar_steps(tmp_path):
    trial = _trial()
    ar = next(r for r in trial[-1] if r["split"] == "test" and r["arm"] == "A")
    ar.update(gen_ids=[1] * 128, verified=128, trace=[[0, 0, 0, 1, 0, 0]] * 128)
    _save(tmp_path, *trial)
    assert load_traces(tmp_path, temps=(0,))["A"][-1] == ar
    ar["trace"][0] = [0, 0, 0, True, 0, 0]
    _save(tmp_path, *trial)
    with pytest.raises(ValueError, match="autoregressive"):
        load_traces(tmp_path, temps=(0,))


@pytest.mark.parametrize(
    "issue", ["digest", "leak", "done", "window", "duplicate", "missing"]
)
def test_reject_broken_design(tmp_path, issue):
    info, choices, done, rows = _trial()
    if issue == "digest":
        info["digest"] = "wrong"
    elif issue == "leak":
        info["manifest"][0][2] = info["manifest"][-1][2]
        info["digest"] = _digest(info["manifest"])
    elif issue == "done":
        done["runs"] -= 1
    elif issue == "window":
        choices["0.0"]["b20-n50-q50"]["E"] = "3+3"
    elif issue == "duplicate":
        rows[-1] = rows[-2]
    else:
        rows.pop()
    _save(tmp_path, info, choices, done, rows)
    with pytest.raises(ValueError):
        load_traces(tmp_path, temps=(0.0,))


def test_reject_unknown_or_repeated_selectors(tmp_path):
    _save(tmp_path, *_trial())
    for temps in ((), (0, 0.0), (0.2,), (False,)):
        with pytest.raises(ValueError, match="temperature"):
            load_traces(tmp_path, temps=temps)
    with pytest.raises(ValueError, match="policy"):
        load_traces(tmp_path, "not-recorded", (0.0,))
