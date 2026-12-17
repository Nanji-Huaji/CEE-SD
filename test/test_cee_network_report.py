"""Local-only tests of the four-group network report."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools import cee_network_report as report
from tools import cee_temperature_report as temperature

NET = dict(bw_mbps=20, ntt_ms=50, queue_ms=50, mode="static")
V3, FIXED, CAL, NEW = (
    "v3:rejection",
    "fixed:shared_match",
    "calibrated:shared_match",
    "new:shared_match",
)


def row(i, t, group, scenario):
    arm, verification = group.split(":")
    n = i + 2
    tokens = 4 * (i + 1)
    seconds = 2 + 4 * i
    actions = {}
    if group in (V3, NEW):
        actions = {
            "main": {
                "threshold": [0.8 if i else 0.5] * (n - 1) + [0.99],
                "topk": [1 if group == NEW else 32] * n,
            },
            "little": {"threshold": [0.7 if i else 0.4] * (n - 1) + [0.9]},
        }
    return dict(
        scenario=scenario,
        network=dict(NET, ignored=arm),
        arm=arm,
        verification=verification,
        split="test",
        index=i,
        prompt_id=f"p{i}",
        prompt_len=100 + i,
        seed=10_000_000 + i * 100 + round(t * 10),
        temp=t,
        repeat=1,
        gen_ids=list(range(tokens)),
        correct=i == 0,
        generated_tokens=tokens,
        little_forward_times=2 * n,
        draft_forward_times=2 * n,
        target_forward_times=n,
        little_generated_tokens=2 * n,
        little_accepted_tokens=n,
        draft_generated_tokens=3 * n,
        draft_accepted_tokens=n + i,
        edge_cloud_data_bytes=100 + 200 * i,
        edge_end_data_bytes=25 * n,
        time=seconds,
        computation_time=seconds,
        communication_time=0.25 * n,
        queuing_time=0.25 * n,
        wall_time=seconds + 0.5 * n,
        actions=actions,
    )


def grid(questions=(0, 1), temps=(0, 0.7), scenario="A"):
    return [
        row(i, t, group, scenario)
        for i in questions
        for t in temps
        for group in (V3, FIXED, CAL, NEW)
    ]


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def contrasts(data):
    return {(p["base"], p["candidate"]): p for p in data["paired"]}


def test_cli_merges_by_scenario_not_input_path(tmp_path):
    a = grid()
    b = grid((3,), (0,), "B")
    for r in b:
        r["network"]["bw_mbps"] = 5
    write(tmp_path / "rows.jsonl", reversed(a[::2]))
    part = write(tmp_path / "part.jsonl", [*b, *a[1::2]])
    out = tmp_path / "out.json"
    groups = tmp_path / "groups.csv"
    paired = tmp_path / "paired.csv"
    subprocess.run(
        [
            sys.executable,
            "-B",
            report.__file__,
            "--out",
            out,
            "--csv",
            groups,
            "--paired-csv",
            paired,
            tmp_path,
            part,
        ],
        cwd=tmp_path,
        check=True,
    )
    data = json.loads(out.read_text())
    assert data == report.make_report([part, tmp_path])
    assert data["bootstrap"] == {"unit": "question", "samples": 10_000, "seed": 1234}
    first, second = (data["scenarios"][s] for s in ("A", "B"))
    assert first == report.make_report([write(part, a)])["scenarios"]["A"]
    assert first["network"] == NET
    assert second["network"] == dict(NET, bw_mbps=5)
    assert list(first["temperatures"]) == ["0.0", "0.7"]
    assert first["pooled"]["positive"] == first["temperatures"]["0.7"]
    assert first["pooled"]["all"]["temperatures"] == [0, 0.7]
    assert first["pooled"]["all"]["questions"] == 2
    assert first["pooled"]["all"]["rows_per_arm"] == 4
    assert list(second["pooled"]) == ["all"]
    assert second["pooled"]["all"]["questions"] == 1
    with groups.open(newline="") as stream:
        stats = list(csv.DictReader(stream))
    with paired.open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(stats) == 6 * 4 and len(pairs) == 6 * 5
    assert {r["temperature"] for r in stats} == {"0.0", "0.7", "all", "positive"}
    assert {r["group"] for r in stats} == {V3, FIXED, CAL, NEW}
    assert all(float(r["wan_bytes_per_token_low95_pct"]) == 0 for r in pairs)


def test_directed_ratios_and_thresholds_exclude_each_last_action(tmp_path):
    rows = grid(temps=(0.7,))
    for r in rows:
        if r["arm"] == "new":
            sec = 3 if r["index"] else 4
            wall = sec + 0.5 * r["target_forward_times"]
            r.update(time=sec, computation_time=sec, wall_time=wall)
            r["edge_cloud_data_bytes"] = 600 if r["index"] else 50
            if not r["index"]:
                r["generated_tokens"] = 3
                r["gen_ids"].pop()
    scenario = report.make_report([write(tmp_path / "data", rows)])["scenarios"]["A"]
    data = scenario["pooled"]["all"]
    g = data["groups"][NEW]
    assert g["generated_tokens"] == 11 and g["mean_output_tokens"] == 5.5
    assert g["rounds_per_128_tokens"] == 128 * 5 / 11
    assert g["edge_end_data_bytes"] == 125 and g["edge_cloud_data_bytes"] == 650
    assert g["edge_end_bytes_per_token"] == 125 / 11
    assert g["per_128"]["edge_cloud_data_bytes"] == 128 * 650 / 11
    assert g["per_128"]["queuing_time"] == 128 * 1.25 / 11
    assert g["little_accept_rate"] == 0.5 and g["draft_accept_rate"] == 6 / 15
    assert g["effective_decisions_per_policy"] == 3
    assert g["little_threshold_mean"] == pytest.approx((0.4 + 2 * 0.7) / 3)
    assert g["main_threshold_mean"] == pytest.approx((0.5 + 2 * 0.8) / 3)
    for name in (FIXED, CAL):
        fixed = data["groups"][name]
        assert fixed["threshold_source"] == "configuration"
        assert fixed["little_threshold_mean"] == 0.6
        assert fixed["main_threshold_mean"] == 0.7
    pairs = contrasts(data)
    assert set(pairs) == {(V3, NEW), (FIXED, NEW), (CAL, NEW), (V3, FIXED), (V3, CAL)}
    p = pairs[V3, NEW]
    assert p["exact_sequences"] == 1
    # Two questions: each all-one-question resample has probability 1/4.
    expected = {
        "decode_tps": ((11 / 7) / (12 / 8), -62.5, 100),
        "protocol_tps": ((11 / 9.5) / (12 / 10.5), -55, 100 * (7.5 / 4.5 - 1)),
        "estimated_tps": (11 / 12, -25, 0),
        "wan_bytes_per_token": ((650 / 11) / (400 / 12), -100 / 3, 100),
    }
    for metric, (ratio, lo, hi) in expected.items():
        assert p[metric]["change_pct"] == pytest.approx(100 * (ratio - 1))
        assert p[metric]["question_bootstrap_95_pct"] == pytest.approx([lo, hi])


def test_positive_and_all_resample_whole_questions_with_all_temperatures(tmp_path):
    rows = grid(questions=(0, 1, 2, 3), temps=(0, 0.2, 0.7))
    for r in rows:
        if r["temp"]:
            # Within each question, swap the two positive temperatures for new.
            high = (r["temp"] == 0.7) ^ (r["arm"] == "new")
            scale = (r["index"] + 2) if high else 1
            for field in ("time", "communication_time", "edge_cloud_data_bytes"):
                r[field] *= scale
            r["wall_time"] = r["time"] + r["communication_time"] + r["queuing_time"]
            r["computation_time"] = r["time"]
    s = report.make_report([write(tmp_path / "data", reversed(rows))])["scenarios"]["A"]
    assert contrasts(s["temperatures"]["0.2"])[V3, NEW]["decode_tps"]["change_pct"] < 0
    assert s["pooled"]["positive"]["temperatures"] == [0.2, 0.7]
    for section in s["pooled"].values():
        p = contrasts(section)[V3, NEW]
        for metric in report.METRICS:
            assert p[metric]["change_pct"] == pytest.approx(0)
            assert p[metric]["question_bootstrap_95_pct"] == pytest.approx([0, 0])


def test_one_round_has_no_effective_decision(tmp_path):
    rows = grid((0,), (0,))
    for r in rows:
        r["target_forward_times"] = 1
        for policy in r["actions"].values():
            for values in policy.values():
                values.pop()
    data = report.make_report([write(tmp_path / "data", rows)])
    g = data["scenarios"]["A"]["pooled"]["all"]["groups"][NEW]
    assert g["effective_decisions_per_policy"] == 0
    assert g["main_threshold_mean"] is g["little_threshold_mean"] is None


@pytest.mark.parametrize(
    "change, error",
    [
        ({"scenario": ""}, "scenario"),
        ({"network": dict(NET, queue_ms=0)}, "inconsistent network"),
        ({"network": dict(NET, mode="trace")}, "inconsistent network"),
        ({"network": dict(NET, ntt_ms=-1)}, "ntt_ms"),
        ({"network": dict(NET, bw_mbps=0)}, "bw_mbps"),
        ({"network": {}}, "bw_mbps"),
        ({"split": "train"}, "split"),
        ({"repeat": 2}, "repeat"),
        ({"seed": 77}, "seed"),
        ({"temp": 0.8}, "missing"),
        ({"prompt_id": "different"}, "prompt_id"),
        ({"prompt_len": 22}, "prompt_len"),
        ({"verification": "rejection"}, "unexpected group"),
        ({"actions": {}}, "policies"),
        ({"edge_cloud_data_bytes": 0}, "WAN"),
        ({"wall_time": 0}, "timing"),
    ],
)
def test_reject_invalid_data(tmp_path, change, error):
    rows = grid()
    rows[-1].update(change)
    with pytest.raises(ValueError, match=error):
        report.make_report([write(tmp_path / "data", rows)])


def test_invalid_grid_or_action_history(tmp_path):
    rows = grid()
    part = write(tmp_path / "part", rows)
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="no measurements"):
        report.make_report([part, write(other, [])])
    with pytest.raises(ValueError, match="duplicate"):
        report.make_report([part, write(other, [dict(rows[0], seed=99)])])
    for n in (1, 4):  # Missing one arm, or a whole (question, T) slot.
        with pytest.raises(ValueError, match="missing"):
            report.make_report([write(other, rows[:-n])])
    with pytest.raises(ValueError, match="ambiguous prompt_id"):
        report.make_report([write(other, [dict(r, prompt_id="x") for r in rows])])
    rows[-1]["actions"]["main"]["threshold"].pop()
    with pytest.raises(ValueError, match="threshold history"):
        report.make_report([write(other, rows)])


def test_previous_heldout_and_legacy_subset(tmp_path):
    archive = Path(__file__).resolve().parents[1] / "experiments/exp/cee_temp_20261215"
    paths = [archive / d / "rows.jsonl" for d in ("legacy", "heldout")]
    if not all(p.is_file() for p in paths):
        pytest.skip("local temperature measurements unavailable")
    ids, selected = set(), []
    for path in paths:
        with path.open() as stream:
            for r in map(json.loads, stream):
                if len(ids) < 3:
                    ids.add(r["index"])
                if r["index"] not in ids or r["temp"] not in (0, 0.2, 0.7):
                    continue
                if f"{r['arm']}:{r['verification']}" in (V3, FIXED, CAL, NEW):
                    selected.append(dict(r, scenario="archive", network=NET))
    assert len(selected) == 3 * 3 * 4
    write(tmp_path / "rows.jsonl", selected)
    actual = report.make_report([tmp_path])["scenarios"]["archive"]["pooled"]["all"]
    old = temperature.make_report([tmp_path], pooled={"all": [0, 0.2, 0.7]})
    expected = old["pooled"]["all"]
    for name, stats in expected["groups"].items():
        assert stats.items() <= actual["groups"][name].items()
    pair = contrasts(actual)[FIXED, NEW]
    reference = contrasts(expected)[FIXED, NEW]
    for metric in temperature.TIMES:
        assert pair[metric] == reference[metric]
