import csv
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest

from tools.window_summary import main, summarize

FIXED = dict(
    net="wan", users=4, seed=1, policy="fixed", system_tps=10, goodput_rps=0,
    p95_latency_ms=100, p95_ttft_ms=30, rounds128=20, wan_bytes128=1024,
    mean_l=4, mean_d=2, edge_util=0.5, cloud_util=0.3,
)
JOINT = dict(FIXED, policy="joint", system_tps=20, p95_latency_ms=90, rounds128=18)


def sweep(*rows):
    source = StringIO()
    writer = csv.DictWriter(source, fieldnames=list(FIXED))
    writer.writeheader()
    writer.writerows(rows)
    source.seek(0)
    return source


def test_cli_means_and_paired_gain_range(tmp_path):
    source = sweep(
        dict(FIXED, seed=2, system_tps=30, p95_latency_ms=300, rounds128=40),
        JOINT,
        FIXED,
        dict(
            JOINT, seed=2, system_tps=24, goodput_rps=2, p95_latency_ms=210,
            p95_ttft_ms=50, rounds128=30, wan_bytes128=2048, mean_l=6, mean_d=4,
            edge_util=0.7, cloud_util=0.7,
        ),
    )
    raw, output = tmp_path / "test.csv", tmp_path / "comparisons.csv"
    raw.write_text(source.read(), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-B", "-m", "tools.window_summary", raw, output],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    with output.open(encoding="utf-8", newline="") as f:
        fixed, joint = csv.DictReader(f)
    assert (joint.pop("net"), joint.pop("users"), joint.pop("policy")) == (
        "wan", "4", "joint"
    )
    # Gains of +100% and -20% give a ratio of means of +10%, not +40%.
    assert {k: float(v) for k, v in joint.items()} == pytest.approx(
        dict(
            n=2, system_tps=22, goodput_rps=1, p95_latency_ms=150, p95_ttft_ms=40,
            rounds128=24, wan_bytes128=1536, mean_l=5, mean_d=3, edge_util=0.6,
            cloud_util=0.5, gain_pct=10, gain_min_pct=-20, gain_max_pct=100,
            p95_change_pct=-25, rounds_change_pct=-20, goodput_delta_rps=1,
        )
    )
    assert fixed["policy"] == "fixed" and fixed["n"] == "2"
    assert float(fixed["system_tps"]) == 20
    for key in joint.keys() - FIXED.keys() - {"n"}:
        assert float(fixed[key]) == 0


def test_scenarios_and_additional_policies():
    rows = []
    for net, users, tps in [("wan", 4, 10), ("wan", 8, 20), ("lan", 4, 40)]:
        base = dict(FIXED, net=net, users=users, system_tps=tps, goodput_rps=3)
        rows.extend([base, dict(JOINT, net=net, users=users), dict(base, policy="l")])
    result = summarize(sweep(*rows))
    assert len(result) == 9
    assert all(row["n"] == 1 for row in result)
    assert all(row["gain_pct"] == 0 for row in result if row["policy"] == "l")
    joint = {(r["net"], r["users"]): r for r in result if r["policy"] == "joint"}
    assert joint["wan", 4]["gain_pct"] == 100
    assert joint["wan", 8]["gain_pct"] == 0
    assert joint["lan", 4]["gain_pct"] == -50
    assert joint["lan", 4]["goodput_delta_rps"] == -3


@pytest.mark.parametrize("change", [{"seed": 2}, {"users": 8}, {"net": "lan"}])
def test_missing_additional_policy_in_one_group(change):
    source = sweep(
        FIXED, JOINT, dict(FIXED, **change), dict(JOINT, **change),
        dict(JOINT, policy="extra", **change),
    )
    with pytest.raises(ValueError, match="missing.*extra"):
        summarize(source)


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([], "empty"),
        ([FIXED], "joint"),
        ([JOINT], "fixed"),
        ([FIXED, dict(JOINT, seed=2)], "missing"),
        ([FIXED, JOINT, JOINT], "duplicate"),
        ([FIXED, dict(JOINT, edge_util="NaN")], "edge_util"),
        ([FIXED, dict(JOINT, mean_l="inf")], "mean_l"),
        ([FIXED, dict(JOINT, p95_ttft_ms="")], "p95_ttft_ms"),
        ([FIXED, dict(JOINT, seed="NaN")], "seed"),
        ([dict(FIXED, system_tps=0), JOINT], "system_tps"),
    ],
)
def test_reject_invalid_sweeps(rows, error):
    with pytest.raises(ValueError, match=error):
        summarize(sweep(*rows))


def test_bad_header_does_not_truncate_output(tmp_path, capsys):
    raw, output = tmp_path / "test.csv", tmp_path / "comparisons.csv"
    raw.write_text("net,users,seed,policy\n", encoding="utf-8")
    output.write_text("previous", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main([str(raw), str(output)])
    assert exc.value.code != 0
    assert "missing columns" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "previous"
