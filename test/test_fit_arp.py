"""CPU tests for fitting and consuming greedy ARP coefficients."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sklearn.linear_model import LogisticRegression

from src.arp_predictor import FORMAT, GreedyPredictor
from tools.fit_arp import fit


@pytest.fixture
def rows():
    trace = []
    for stage, proposer, verifier, labels in (
        ("little", "small", "middle", [0, 1, 1, 0]),
        ("draft", "middle", "large", [1, 0, 0, 0]),
    ):
        for i, label in enumerate(labels):
            trace.append(
                dict(
                    stage=stage,
                    proposer=proposer,
                    verifier=verifier,
                    temperature=0,
                    prompt_id="shared" if i < 2 else stage,
                    margin=[0, 1, 4, 2][i],
                    entropy=[3, 1, 2, 4][i],
                    reached=True,
                    accepted=label,
                    arp=None,
                )
            )
    return trace


def test_stage_fit_matches_sklearn_and_runtime(rows):
    model = fit(iter(rows))
    censored = dict(rows[0], reached=False, accepted=None, prompt_id="other", margin=99)
    assert fit([censored, *rows]) == model
    assert model["format"] == FORMAT and model["temperature"] == 0
    assert model["prompts"] == 3
    args = SimpleNamespace(
        little_model="small", draft_model="middle", target_model="large"
    )
    for stage in ("little", "draft"):
        data = [r for r in rows if r["stage"] == stage]
        x = [[r["margin"], r["entropy"]] for r in data]
        y = [r["accepted"] for r in data]
        reference = LogisticRegression(C=1.0, max_iter=1000, tol=1e-8).fit(x, y)
        spec = model["stages"][stage]
        assert spec["prompts"] == 2 and spec["support"] == 4
        assert spec["accepted"] == sum(y)
        predictor = GreedyPredictor.for_stage(model, args, stage)
        probabilities = [predictor.probability(*point) for point in x]
        assert probabilities == pytest.approx(reference.predict_proba(x)[:, 1])


@pytest.mark.parametrize(
    "invalid",
    [
        {"stage": "target"},
        {"prompt_id": " "},
        {"prompt_id": None},
        {"verifier": ""},
        {"proposer": "other"},
        {"temperature": 0.1},
        {"temperature": False},
        {"temperature": None},
        {"margin": -1},
        {"margin": 10**400},
        {"margin": True},
        {"margin": "1.0"},
        {"entropy": float("nan")},
        {"entropy": float("inf")},
        {"entropy": -0.01},
        {"accepted": 2},
        {"accepted": False},
        {"accepted": None},
        {"reached": 1},
        {"reached": False},
        {"reached": False, "accepted": None, "verifier": "other"},
    ],
)
def test_invalid_trace_row(rows, invalid):
    with pytest.raises(ValueError, match="row 9"):
        fit([*rows, rows[0] | invalid])


def test_inconsistent_or_degenerate_stages(rows):
    with pytest.raises(ValueError, match="both|Both"):
        fit(rows[:4])
    with pytest.raises(ValueError, match="draft proposer"):
        fit(rows[:4] + [dict(r, proposer="other") for r in rows[4:]])
    with pytest.raises(ValueError, match="draft: need both"):
        fit(rows[:4] + rows[5:])
    with pytest.raises(ValueError, match="constant"):
        fit(dict(r, margin=1, entropy=1) for r in rows)


def test_cli_creates_but_never_overwrites(tmp_path, rows):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "model.json"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    script = Path(__file__).resolve().parents[1] / "tools" / "fit_arp.py"
    cmd = [sys.executable, "-B", script, source, "--output", output]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    assert json.loads(output.read_text()) == fit(rows)
    output.write_text("keep me")
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, check=False)
    assert result.returncode != 0 and output.read_text() == "keep me"
