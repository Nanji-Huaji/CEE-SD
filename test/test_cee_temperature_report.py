"""Offline fixtures for mixed CEE measurement directories."""

import json
import subprocess
import sys

import pytest

from tools import cee_temperature_report as report


def row(i=0, rep=1, arm="fixed", verification="token_match"):
    seconds = ((1, 3), (6, 10))[i][rep - 1]
    rounds = 1 + i
    tokens = 2 + 4 * i
    return dict(
        arm=arm,
        verification=verification,
        temp=0.7,
        split="test",
        index=i,
        prompt_id=f"p{i}",
        repeat=rep,
        seed=1234 + i,  # Timed repeats can reuse a seed.
        correct=i == 0,
        gen_ids=list(range(tokens)),
        generated_tokens=tokens,
        little_forward_times=2 + 6 * i,
        draft_forward_times=1 + 5 * i,
        target_forward_times=rounds,
        little_generated_tokens=2 + 6 * i,
        little_accepted_tokens=1 + i,
        draft_generated_tokens=2 + 6 * i,
        draft_accepted_tokens=1 + 3 * i,
        edge_cloud_data_bytes=100 * rounds,
        edge_end_data_bytes=25 * rounds,
        time=seconds,
        computation_time=seconds - 0.5,
        communication_time=0.3 * rounds,
        edge_end_comm_time=0.05 * rounds,
        queuing_time=0.2 * rounds,
        wall_time=seconds - 0.5 + 0.5 * rounds,
        throughput=999,  # Never average precomputed rates.
    )


def write_rows(path, rows):
    path.mkdir(exist_ok=True)
    (path / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return path


def test_cli_pools_all_repeats_and_reprices_only_compute(tmp_path):
    rows = [row(i, rep) for i in (0, 1) for rep in (1, 2)]
    greedy = dict(row(), temp=0, arm="v3", index=9, prompt_id="g")
    a = write_rows(tmp_path / "a", [greedy, rows[1], rows[2]])
    b = write_rows(tmp_path / "b", [rows[3], rows[0]])
    out = tmp_path / "summary.json"
    subprocess.run(
        [sys.executable, report.__file__, "--out", out, a, b], cwd=tmp_path, check=True
    )
    data = json.loads(out.read_text())
    assert data == report.make_report([b, a])
    assert "pooled" not in data
    greedy = data["temperatures"]["0.0"]
    assert greedy["questions"] == greedy["repeats"] == 1
    assert list(greedy["groups"]) == ["v3:token_match"] and not greedy["paired"]
    temp = data["temperatures"]["0.7"]
    assert temp["questions"] == temp["repeats"] == 2
    g = temp["groups"]["fixed:token_match"]
    assert g["rows"] == 4 and g["correct"] == 2 and g["accuracy"] == 0.5
    assert g["generated_tokens"] == 16 and g["target_forward_times"] == 6
    assert g["little_accept_rate"] == 6 / 20 and g["draft_accept_rate"] == 10 / 20
    assert g["edge_cloud_data_bytes"] == 600 and g["edge_end_data_bytes"] == 150
    assert g["wan_bytes_per_token"] == 600 / 16
    assert g["rounds_per_128_tokens"] == 128 * 6 / 16
    assert g["edge_end_comm_time"] == pytest.approx(0.3)
    assert g["decode_tps"] == 16 / 20 and g["protocol_tps"] == 16 / 21
    c = data["compute_costs"]
    # 14 Draft calls: six verifications and eight extensions, all on question 1.
    compute = 20 * c["little"] + 8 * c["draft"] + 6 * (c["draft_verify"] + c["target"])
    assert g["estimated_computation_time"] == pytest.approx(compute)
    assert g["estimated_wall_time"] == pytest.approx(compute + 3)
    assert g["estimated_tps"] == pytest.approx(16 / (compute + 3))


def test_all_pairs_resample_questions_not_rows(tmp_path):
    base = [row(i, rep, verification="rejection") for i in (0, 1) for rep in (1, 2)]
    # Swapping durations within a question must yield exactly zero paired change.
    match = [dict(r, verification="token_match", repeat=3 - r["repeat"]) for r in base]
    new = []
    for r in base:
        i = r["index"]
        ids = r["gen_ids"][: 5 if i else 2]
        seconds = r["time"] * (0.5 if i else 2)
        new.append(
            dict(r, arm="new", time=seconds, gen_ids=ids, generated_tokens=len(ids))
        )
    a = write_rows(tmp_path / "a", [*base, *reversed(match)])
    b = write_rows(tmp_path / "b", new)
    temp = report.make_report([a, b])["temperatures"]["0.7"]
    pairs = {(p["base"], p["candidate"]): p for p in temp["paired"]}
    assert len(pairs) == 3
    swapped = pairs["fixed:rejection", "fixed:token_match"]
    for key in ("decode_tps", "protocol_tps", "estimated_tps"):
        assert swapped[key] == {"change_pct": 0, "question_bootstrap_95_pct": [0, 0]}
    changed = pairs["fixed:rejection", "new:rejection"]
    assert swapped["exact_sequences"] == 4 and changed["exact_sequences"] == 2
    local = changed["decode_tps"]
    assert local["change_pct"] == pytest.approx(100 * ((14 / 16) / (16 / 20) - 1))
    assert local["question_bootstrap_95_pct"] == pytest.approx([-50, 200 / 3])
    assert changed["estimated_tps"]["change_pct"] == pytest.approx(-12.5)


def test_pool_keeps_all_temperatures_and_repeats_of_each_question(tmp_path):
    rows = []
    # Reverse four timings per question. Only a whole-question draw cancels them.
    for slot, seconds in enumerate((1, 3, 6, 10)):
        for i in (0, 1):
            for arm, time in (("fixed", seconds), ("v3", (10, 6, 3, 1)[slot])):
                r = row(i, slot % 2 + 1, arm)
                time *= i + 1
                r.update(
                    temp=0.7 if slot >= 2 else 0,
                    seed=100 * i + slot,
                    time=time,
                    computation_time=time,
                    wall_time=time + 0.5 * (i + 1),
                )
                rows.append(r)
    rows[-1]["gen_ids"][-1] = 99
    path = write_rows(tmp_path, reversed(rows))
    data = report.make_report([path], pooled={"both": [0, 0.7]})
    first = data["temperatures"]["0.0"]["paired"][0]
    last = data["temperatures"]["0.7"]["paired"][0]
    assert first["exact_sequences"] == 4 and last["exact_sequences"] == 3
    assert first["decode_tps"]["change_pct"] == -75
    assert last["decode_tps"]["change_pct"] == 300
    both = data["pooled"]["both"]
    assert both["questions"] == 2 and both["repeats"] == 4
    g = both["groups"]["fixed:token_match"]
    assert g["rows"] == 8 and g["decode_tps"] == 32 / 60
    assert g["wan_bytes_per_token"] == 1200 / 32
    assert g["rounds_per_128_tokens"] == 128 * 12 / 32
    pair = both["paired"][0]
    assert pair["exact_sequences"] == 7
    for key in report.TIMES:
        assert pair[key] == {"change_pct": 0, "question_bootstrap_95_pct": [0, 0]}


def test_custom_pool_only_checks_selected_temperatures(tmp_path):
    rows = [row(), row(0, 2), dict(row(), temp=0), dict(row(1), temp=1, arm="v3")]
    path = write_rows(tmp_path, rows)
    data = report.make_report([path], pooled={"custom": [0, 0.7]})
    p = data["pooled"]["custom"]
    assert p["questions"] == 1 and p["repeats"] == 3
    assert p["groups"]["fixed:token_match"]["rows"] == 3
    assert "v3:token_match" in data["temperatures"]["1.0"]["groups"]


def test_cli_pool_includes_train_unseen_and_all(tmp_path):
    train, unseen = [0, 0.2, 0.5, 0.7, 1], [0.3, 0.6, 0.8]
    rows = [dict(row(), temp=t) for t in train + unseen]
    path = write_rows(tmp_path, rows)
    out = tmp_path / "summary.json"
    subprocess.run(
        [sys.executable, report.__file__, "--pool", "--out", out, path], check=True
    )
    data = json.loads(out.read_text())
    assert len(data["temperatures"]) == 8
    expected = {"train": train, "unseen": unseen, "all": sorted(train + unseen)}
    for name, temps in expected.items():
        p = data["pooled"][name]
        assert p["temperatures"] == temps and p["questions"] == 1
        assert p["groups"]["fixed:token_match"]["rows"] == len(temps)
        assert not p["paired"]


@pytest.mark.parametrize(
    "extra, temps",
    [
        ({}, []),
        ({}, [0.7, 0.7]),
        ({}, [0.7, 0.8]),
        ({}, [False, 0.7]),
        ({"arm": "v3"}, [0, 0.7]),
        ({"verification": "rejection"}, [0, 0.7]),
        ({"index": 8, "prompt_id": "p8"}, [0, 0.7]),
        ({"prompt_id": "other"}, [0, 0.7]),
    ],
)
def test_invalid_temperature_pools(tmp_path, extra, temps):
    path = write_rows(tmp_path, [row(), dict(row(), temp=0, **extra)])
    assert len(report.make_report([path])["temperatures"]) == 2
    with pytest.raises(ValueError):
        report.make_report([path], pooled={"selected": temps})


def test_duplicate_measurement_across_directories(tmp_path):
    a = write_rows(tmp_path / "a", [row()])
    b = write_rows(tmp_path / "b", [dict(row(), seed=999)])
    with pytest.raises(ValueError, match="duplicate"):
        report.make_report([a, b])


@pytest.mark.parametrize(
    "change",
    [
        {"split": "valid"},
        {"prompt_id": "other"},
        {"index": 7},
        {"seed": 9},
        {"temp": 0.8},
        {"repeat": 3},
        {"repeat": 1, "seed": 99},
    ],
)
def test_pairing_is_strict(tmp_path, change):
    rows = [row(i, r, arm) for i in (0, 1) for r in (1, 2) for arm in ("v3", "new")]
    rows[-1].update(change)
    with pytest.raises(ValueError):
        report.make_report([write_rows(tmp_path, rows)])


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [row(), row(0, 2), row(1)],
        [dict(row(), repeat=2)],
        [row(), dict(row(1), prompt_id="p0")],
        [row(), dict(row(), prompt_id="p1")],
        [dict(row(), temp=float("nan"))],
        [dict(row(), temp=True)],
        [dict(row(), repeat=0)],
        [dict(row(), seed=1.5)],
        [dict(row(), gen_ids=[])],
        [dict(row(), draft_forward_times=0)],
        [dict(row(), little_accepted_tokens=3)],
        [dict(row(), wall_time=10)],
        [dict(row(), edge_end_comm_time=-1)],
        [dict(row(), time=float("inf"))],
    ],
)
def test_invalid_single_group(tmp_path, rows):
    with pytest.raises(ValueError):
        report.make_report([write_rows(tmp_path, rows)])
