"""Synthetic timed rows and a stub ledger, without models or a WAN trace."""

import hashlib
import json

import pytest

from tools import cee_route_report as report


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    splits = [["warmup", 0, "warmup", 20]]
    for name, size in (("train", 400), ("test", 32)):
        splits.extend([name, i, f"{name}-{i}", 20 + i] for i in range(size))
    digest = hashlib.sha256(json.dumps(splits).encode()).hexdigest()
    monkeypatch.setattr(report, "SPLIT_SHA256", digest)
    trace = tmp_path / "trace"
    trace.write_bytes(b"fixture")
    monkeypatch.setattr(report, "TRACE", trace)
    inputs = dict(
        splits=splits,
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
        gpu="CPU",
        torch="2.6",
        cuda="12",
        window=5,
        topk=32,
        capacity=608,
        argv=[str(tmp_path)],
    )
    (tmp_path / "inputs.json").write_text(json.dumps(inputs))
    rows = []
    for rep, order in enumerate((report.ROUTES, report.ROUTES[::-1]), 1):
        for _, i, pid, _ in splits[-32:]:
            for route in order:
                full = route == "full"
                count = 1 if i else 32
                ids = [3, 2, 1, 0] * count
                if i == 1 and route == "edge_cloud":
                    ids[1] = 9
                rounds = [
                    dict(
                        inner=5 if full else 0,
                        inner_accepted=2 if full else 0,
                        outer=8 if full else 5,
                        outer_accepted=3,
                        committed=4,
                    )
                    for _ in range(count)
                ]
                seconds = rep * (2 if full else 1)
                rows.append(
                    dict(
                        repeat=rep,
                        route=route,
                        index=i,
                        prompt_id=pid,
                        gen_ids=ids,
                        argmax=ids.copy(),
                        correct=i > 1,
                        rounds=rounds,
                        time=2 * seconds,
                        computation_time=seconds,
                        first_compute_s=0.1 * rep,
                    )
                )
    return tmp_path, rows


def _run(root, rows):
    (root / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return report.make_report(root)


def test_pooled_rates_and_paired_question_replay(experiment, monkeypatch):
    root, rows = experiment
    calls = []

    def bill(route, prompt_len, rounds, *, mode, topk, offset):
        calls.append((route, prompt_len, mode, topk, offset))
        return dict(
            edge_end_data_bytes=prompt_len,
            edge_cloud_data_bytes=10 if mode == "ids" else 20,
            edge_end_comm_time=0.1,
            edge_cloud_comm_time=0.3 + offset,
            queuing_time=0.05 * len(rounds),
            first_communication_time=0.2,
            bandwidth_mbps_mean=20,
        )

    monkeypatch.setattr(report, "bill", bill)
    data = _run(root, rows)
    assert str(root) not in json.dumps(data) and "test-0" not in json.dumps(data)
    assert data["request_oracle"] is None  # different responses
    subset = data["sensitivity"]["identical_output_oracle"]
    assert subset["questions"] == 31
    assert subset["fastest_counts"] == dict(full=0, end_cloud=31, edge_cloud=0)
    full = data["routes"]["full"]
    assert full["proposals_per_pass"]["outer"] == dict(
        proposed=504, accepted=189, rejections=63
    )
    assert data["routes"]["edge_cloud"]["proposals_per_pass"]["inner"]["proposed"] == 0
    wall = 32 * (3 + 0.1 + 0.3) + 0.05 * 63
    assert full["per_pass"] == pytest.approx(
        dict(
            generated_tokens=252,
            rounds=63,
            at_128=1,
            correct=30,
            time=192,
            computation_time=96,
            wall_time=wall,
            edge_end_comm_time=3.2,
            edge_cloud_comm_time=9.6,
            queuing_time=3.15,
            edge_end_data_bytes=sum(range(20, 52)),
            edge_cloud_data_bytes=640,
        )
    )
    assert full["tokens_per_round"] == 4
    assert full["argmax_checked_tokens"] == 504
    assert full["decode_tps"] == 252 / 192
    assert full["protocol_tps"] == pytest.approx(252 / wall)
    assert full["mean_ttft_s"] == pytest.approx(0.4)
    assert data["output"]["full:end_cloud"]["identical"] == 32
    assert data["output"]["full:edge_cloud"] == {
        "identical": 31,
        "first_diff": {1: [1, 2, 9]},
    }
    offsets = [(i * 37 + 11) % 145 for i in range(32)]
    for r in report.ROUTES:
        assert data["sensitivity"]["ids"][r]["edge_cloud_data_bytes"] == 320
        assert [c for c in calls if c[0] == r] == [
            (r, 20 + i, mode, 32, shift[i])
            for mode, shift in [
                ("honest", [0] * 32),
                ("ids", [0] * 32),
                ("honest", offsets),
            ]
            for i in range(32)
        ]
    assert data["sensitivity"]["shifted"]["full"]["protocol_tps"] == pytest.approx(
        252 / (wall + sum(offsets))
    )
    for r in report.ROUTES[1:]:
        delta = data["paired"][r]
        assert delta["decode_tps"]["question_bootstrap_95_pct"] == [100, 100]
        assert delta["protocol_tps"]["change_pct"] == pytest.approx(
            100 * (wall / (wall - 48) - 1)
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("index", 9),
        ("prompt_id", "train-0"),
        ("repeat", 2),
        ("route", "edge_cloud"),
        ("argmax", [0]),
        ("correct", 1),
        ("time", float("nan")),
        ("first_compute_s", 5),
    ],
)
def test_rejects_bad_row(experiment, field, value):
    root, rows = experiment
    rows[0][field] = value
    with pytest.raises(ValueError):
        _run(root, rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("committed", 3),
        ("outer", 7),
        ("inner", 0),
        ("inner_accepted", -1),
        ("outer_accepted", 9),
    ],
)
def test_rejects_invalid_rounds(experiment, field, value):
    root, rows = experiment
    rows[0]["rounds"][0][field] = value
    with pytest.raises(ValueError, match="window"):
        _run(root, rows)


def test_local_wan_trace_has_to_match_the_measurement(experiment):
    root, rows = experiment
    (root / "trace").write_bytes(b"another run")
    with pytest.raises(ValueError, match="trace digest"):
        _run(root, rows)


def test_request_oracle_uses_both_passes_and_one_route_per_question():
    # The first pass alone suggests that Full always wins. Across both passes,
    # the hindsight choice takes 1+2 seconds vs. 1+4 for the best fixed route.
    def rows(*times):
        return [{"gen_ids": [1, 2], "wall_time": t} for t in times]

    runs = {
        "full": (rows(1, 1), rows(1, 7)),
        "edge_cloud": (rows(5, 2), rows(5, 2)),
        "end_cloud": (rows(3, 4), rows(3, 4)),
    }
    oracle = report._request_oracle(runs)
    assert oracle["questions"] == 2
    assert oracle["fixed_protocol_tps"]["full"] == 4 / 5
    assert oracle["best_fixed"] == "full"
    assert oracle["fastest_counts"] == {"full": 1, "edge_cloud": 1, "end_cloud": 0}
    assert oracle["protocol_tps"] == 4 / 3
    assert oracle["gain_over_best_fixed_pct"] == pytest.approx(100 * 2 / 3)


def test_queue_tie_holds_ntt_fixed_and_compares_rates():
    def summary(tokens, rounds, non_queue):
        return {
            "per_pass": dict(
                generated_tokens=tokens,
                rounds=rounds,
                wall_time=non_queue + rounds * 0.05,
                queuing_time=rounds * 0.05,
            )
        }

    # 2.00 vs 1.75 s per 100 tokens, but End-Cloud needs 10 more rounds.
    main = dict(
        full=summary(100, 10, 2),
        end_cloud=summary(50, 10, 0.875),
        edge_cloud=summary(100, 20, 2.25),
    )
    diag = report._queue_only(main)
    assert diag["zero_queue_protocol_tps"]["full"] == 50
    assert diag["algebraic_tie_with_full_s_per_round"] == pytest.approx(
        {"end_cloud": 0.025, "edge_cloud": -0.025}
    )


def test_checks_both_repeats_and_manifest(experiment):
    root, rows = experiment
    with pytest.raises(ValueError):
        _run(root, rows[:-1])
    rows[-1]["gen_ids"][0] = rows[-1]["argmax"][0] = 77
    with pytest.raises(ValueError, match="inconsistent repeat"):
        _run(root, rows)
    path = root / "inputs.json"
    inputs = json.loads(path.read_text())
    inputs["splits"][0][-1] += 1
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match="manifest"):
        _run(root, rows)
