"""CPU-only contracts for the two mixed-temperature CEE predictors."""

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.sampling_arp import (
    FEATURES,
    FORMAT,
    INPUTS,
    STAGES,
    SamplingPredictor,
    feature_vector,
)
from tools.fit_sampling_arp import fit

TEMPS = (0.0, 0.2, 0.5, 0.7, 1.0)


@pytest.fixture
def args():
    return SimpleNamespace(
        little_model="Qwen/Qwen3-0.6B",
        draft_model="middle",
        target_model="/local/weights",
        _model_provenance={"target": {"alias": "large"}},
        cee_verification="token_match",
        top_k=0,
        top_p=0.0,
    )


@pytest.fixture
def rows():
    trace = []
    for split in ("fit", "valid"):
        for stage, proposer, verifier in (
            ("little", "qwen-3-0.6b", "middle"),
            ("draft", "middle", "large"),
        ):
            offset = int(stage == "draft")
            for t in TEMPS:
                # Unequal validation support tests pooling (not averaging rates).
                n = 6 if split == "fit" else 2 + offset + int(t == 0)
                for i in range(n):
                    trace.append(
                        dict(
                            split=split,
                            prompt_id=f"{split}-{i}",
                            stage=stage,
                            proposer=proposer,
                            verifier=verifier,
                            verification="token_match",
                            top_k=0,
                            top_p=0.0,
                            temperature=t,
                            margin=i / 2,
                            entropy=2 / (i + 1),
                            sampling_entropy=t * (5 - i),
                            selected_q=1 - t * (5 - i) / 6,
                            arp=i / 6,
                            reached=True,
                            accepted=int(i + offset >= 2 + 2 * t),
                            position=0,
                            candidate_offset=offset,
                            candidate_position=offset,
                        )
                    )
    return trace


def _inputs(row):
    return tuple(row[k] for k in INPUTS)


@pytest.mark.parametrize("verification", ["token_match", "shared_match"])
def test_joint_fit_runtime_and_held_out_metrics(rows, args, verification):
    args.cee_verification = verification
    for r in rows:
        r["verification"] = verification
    config, report = fit(iter(rows))
    assert config["format"] == FORMAT and config["verification"] == verification
    assert report["split"] == "valid"
    predictors = {s: SamplingPredictor.for_stage(config, args, s) for s in STAGES}
    assert predictors["little"] != predictors["draft"]
    for stage, predictor in predictors.items():
        spec = config["stages"][stage]
        assert spec["temperatures"] == list(TEMPS)
        train = [r for r in rows if r["stage"] == stage and r["split"] == "fit"]
        assert spec["support"] == len(train)
        # Stationarity of the regularized training objective in standardized
        # coordinates, evaluated with the exported scalar predictor.
        x = np.array([feature_vector(*_inputs(r)) for r in train])
        residual = np.array(
            [predictor.probability(*_inputs(r)) - r["accepted"] for r in train]
        )
        assert abs(residual.sum()) < 1e-4
        gradient = (x - x.mean(0)).T @ residual + x.var(0) * predictor.weights
        assert np.max(np.abs(gradient)) < 1e-4

    for stage in (None, *STAGES):
        scores = report if stage is None else report["stages"][stage]
        valid = [
            r for r in rows if r["split"] == "valid" and stage in (None, r["stage"])
        ]
        for t in (None, *TEMPS):
            group = [r for r in valid if t in (None, r["temperature"])]
            result = (
                scores["overall"] if t is None else scores["by_temperature"][str(t)]
            )
            y = np.array([r["accepted"] for r in group])
            assert result["count"] == len(y)
            assert result["accepted"] == y.sum()
            assert result["accept_rate"] == pytest.approx(y.mean())
            head = np.array([r["arp"] for r in group])
            fitted = np.array(
                [predictors[r["stage"]].probability(*_inputs(r)) for r in group]
            )
            for name, p in (("head", head), ("fit", fitted)):
                assert result[name]["brier"] == pytest.approx(np.mean((p - y) ** 2))
                observed = y * p + (1 - y) * (1 - p)
                nll = -np.log(observed.clip(1e-15)).mean()
                assert result[name]["nll"] == pytest.approx(nll)


def test_censoring_and_held_out_data_never_affect_training(rows):
    config, report = fit(rows)
    censored = [
        dict(r, reached=False, accepted=None, arp=None, margin=999) for r in rows
    ]
    assert fit(censored + rows) == (config, report)
    for r in rows:
        if r["split"] == "valid":
            r.update(margin=200, temperature=0.8, accepted=1, arp=0)
        else:
            r.update(arp=1)
    new_config, new_report = fit(rows)
    assert config == new_config
    assert set(new_report["by_temperature"]) == {"0.8"}
    assert new_report["overall"]["accept_rate"] == 1.0
    assert new_report["overall"]["head"]["nll"] == pytest.approx(-math.log(1e-15))


def test_greedy_fit_and_runtime_temperature_not_baked_in(rows, args):
    config, _ = fit(r for r in rows if r["temperature"] == 0)
    spec = config["stages"]["draft"]
    spec["weights"] = dict.fromkeys(reversed(FEATURES), 0.0)
    spec["weights"].update(dict(zip(INPUTS, range(1, 6), strict=True)))
    spec["bias"] = -6.0
    predictor = SamplingPredictor.for_stage(config, args, "draft")
    for t in (*TEMPS, 0.3):
        p = predictor.probability(0.1, 0.2, 0.3, 0.4, t)
        assert type(p) is float
        assert p == pytest.approx(1 / (1 + math.exp(3 - 5 * t)))
    assert predictor.probability(1000, 0, 0, 1, 0) == 1
    assert math.isfinite(predictor.probability(0, 0, 0, 0, 0.2))
    with pytest.raises(ValueError, match="features"):
        predictor.probability(0, 0, float("nan"), 0, 0.2)


@pytest.mark.parametrize(
    "change",
    [
        {"cee_verification": "shared_match"},
        {"cee_verification": "rejection"},
        {"top_k": 1},
        {"top_p": 0.95},
        {"top_k": False},
        {"draft_model": "wrong"},
    ],
)
def test_incompatible_runtime(rows, args, change):
    config, _ = fit(rows)
    vars(args).update(change)
    with pytest.raises(ValueError):
        SamplingPredictor.for_stage(config, args, "little")


def test_bad_model(rows, args):
    config, _ = fit(rows)
    with pytest.raises(ValueError, match="stage"):
        SamplingPredictor.for_stage(config, args, "target")
    for change in ({"format": "greedy"}, {"top_p": None}, {"stages": {}}):
        with pytest.raises(ValueError):
            SamplingPredictor.for_stage(config | change, args, "draft")
    weights = config["stages"]["draft"]["weights"]
    weights["entropy"] = float("inf")
    with pytest.raises(ValueError, match="coefficients"):
        SamplingPredictor.for_stage(config, args, "draft")
    del weights["entropy"]
    with pytest.raises(ValueError, match="weights"):
        SamplingPredictor.for_stage(config, args, "draft")


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"prompt_id": "fit-0"},
        {"prompt_id": ""},
        {"stage": "target"},
        {"verification": "shared_match"},
        {"top_p": 0.1},
        {"verification": "rejection"},
        {"top_k": 1},
        {"top_p": False},
        {"proposer": "other"},
        {"verifier": ""},
        {"candidate_position": 99},
        {"temperature": -0.1},
        {"margin": 10**400},
        {"entropy": True},
        {"sampling_entropy": float("nan")},
        {"selected_q": -0.1},
        {"selected_q": 1.1},
        {"arp": None},
        {"arp": float("inf")},
        {"accepted": 2},
        {"accepted": False},
        {"reached": 1},
        {"reached": False},
        {"reached": True, "accepted": None},
        {"reached": False, "accepted": None, "prompt_id": "fit-0"},
        {"reached": False, "accepted": None, "verification": "shared_match"},
    ],
)
def test_invalid_trace(rows, change):
    with pytest.raises(ValueError, match=f"row {len(rows) + 1}:"):
        fit([*rows, rows[-1] | change])


def test_missing_or_degenerate_stages(rows):
    with pytest.raises(ValueError, match="Both"):
        fit(r for r in rows if r["stage"] == "little")
    with pytest.raises(ValueError, match="draft proposer"):
        fit(dict(r, proposer="other") if r["stage"] == "draft" else r for r in rows)
    with pytest.raises(ValueError, match="reached fit"):
        fit(r for r in rows if r["split"] == "valid" or r["accepted"])
    with pytest.raises(ValueError, match="reached valid"):
        fit(r for r in rows if r["split"] == "fit")


def test_cli_round_trip_without_overwrite(rows, tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    model, report = tmp_path / "model.json", tmp_path / "report.json"
    script = Path(__file__).resolve().parents[1] / "tools" / "fit_sampling_arp.py"
    cmd = [sys.executable, "-B", script, "--trace", trace]
    cmd += ["--out", model, "--report", report]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    assert (json.loads(model.read_text()), json.loads(report.read_text())) == fit(rows)
    report.write_text("keep me")
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, check=False)
    assert result.returncode != 0 and report.read_text() == "keep me"
