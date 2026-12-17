"""CPU-only synthetic decodes, using the actual phase-one plans and WAN20 ledger."""

import hashlib
import json

import pytest

from tools import cee_phase1_report as report
from tools.cee_phase1_plan import dimensions, plans


def _row(plan, rep, i):
    rounds = []
    for j, route in enumerate((plan.routes[0], plan.routes[-1], plan.routes[-1])):
        catchup = {}
        if j == 1 and len(plan.routes) > 1:
            if plan.routes[0] == "end_cloud":
                catchup = {"draft": 20 + i + 2}
            if plan.routes[0] == "edge_cloud":
                catchup = {"little": 20 + i + 2}
        full = route == "full"
        rounds.append(
            dict(
                route=route,
                catchup=catchup,
                inner=plan.window if full else 0,
                inner_accepted=int(full),
                outer=plan.window + (2 if full else 0),
                outer_accepted=1,
                committed=2,
            )
        )
    ids = list(range(6))
    seconds = rep * (2 if plan.name == "full-5" else 1)
    if plan.name == "edge_cloud-5" or (plan.name == "end_cloud-5" and i == 0):
        ids[-1] = 77
        seconds = 200  # Must count in the total but not the equal-output comparison.
    return dict(
        plan=plan.name,
        index=i,
        prompt_id=f"test-{i}",
        repeat=rep,
        correct=i % 2 == 0,
        gen_ids=ids,
        argmax=ids.copy(),
        time=seconds + 0.1,
        computation_time=seconds,
        first_compute_s=0.1 * rep,
        sync_s=0.02 * rep if rounds[1]["catchup"] else 0,
        rounds=rounds,
    )


def _fixture(root, monkeypatch, suite="smoke"):
    splits = [["test", i, f"test-{i}", 20 + i] for i in range(32)]
    digest = hashlib.sha256(json.dumps(splits).encode()).hexdigest()
    monkeypatch.setattr(report, "SPLIT_SHA256", digest)
    design = plans(suite)
    inputs = dict(
        suite=suite,
        plans=[vars(p) for p in design],
        splits=splits,
        trace_sha256=report.TRACE_SHA256,
        topk=32,
        capacity=608,
        gpu="fixture",
        torch="2.6",
        cuda="12",
    )
    (root / "inputs.json").write_text(json.dumps(inputs))
    n, repeats = dimensions(suite)
    return [
        _row(p, rep, i)
        for rep in range(1, repeats + 1)
        for i in range(n)
        for p in (design if rep == 1 else design[::-1])
    ]


def _run(root, rows):
    (root / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return report.make_report(root)


def test_smoke_replays_switch_and_catchup_once(tmp_path, monkeypatch):
    rows = _fixture(tmp_path, monkeypatch)
    data = _run(tmp_path, rows)
    assert len(data["plans"]) == 9
    assert sum(p["per_pass"]["switches"] for p in data["plans"].values()) == 6
    name = "end_cloud-to-full"
    plan = data["plans"][name]
    cost = report.bill_plan(20, next(r["rounds"] for r in rows if r["plan"] == name))
    p = plan["per_pass"]
    assert p["catchup_tokens"] == 22 and p["sync_s"] == 0.02
    assert p["switch_control_bytes"] == 16
    assert p["edge_end_data_bytes"] == 176 + 96 + 2 * 88
    assert p["edge_cloud_data_bytes"] == 176 + 80 + 2 * 96
    assert p["rounds"] == 3 and p["correct"] == 1
    assert plan["protocol_tps"] == pytest.approx(
        6 / (1 + sum(cost[k] for k in report.LINKS))
    )
    assert plan["mean_ttft_s"] == pytest.approx(
        0.1 + cost["first_communication_time"] + 0.05
    )
    assert plan["honest"]["edge_cloud_data_bytes"] > p["edge_cloud_data_bytes"]
    assert data["paired_vs_full_5"][name]["identical_only"] is None


def test_no_fictitious_switch_after_first_round_eos(tmp_path, monkeypatch):
    rows = _fixture(tmp_path, monkeypatch)
    for row in rows:
        row.update(rounds=row["rounds"][:1], sync_s=0, gen_ids=[0], argmax=[0])
        row["rounds"][0]["committed"] = 1
    for plan in _run(tmp_path, rows)["plans"].values():
        p = plan["per_pass"]
        assert p["switches"] == p["catchup_tokens"] == p["switch_control_bytes"] == 0


def test_full_pairs_both_orders_on_identical_outputs_only(tmp_path, monkeypatch):
    rows = _fixture(tmp_path, monkeypatch, "full")
    data = _run(tmp_path, rows)
    assert len(data["plans"]) == 21
    full = data["plans"]["full-5"]
    assert full["argmax_checked_tokens"] == 2 * 32 * 6
    assert full["per_pass"]["computation_time"] == 32 * 3
    assert full["per_pass"]["correct"] == 16
    assert data["plans"]["edge_cloud-to-full"]["per_pass"]["sync_s"] == pytest.approx(
        32 * 0.03
    )
    other = data["plans"]["end_cloud-5"]
    assert other["per_pass"]["computation_time"] == 31 * 1.5 + 200
    pairs = data["paired_vs_full_5"]
    assert pairs["edge_cloud-5"]["identical_only"] is None
    pair = pairs["end_cloud-5"]
    assert pair["first_diff"] == {0: [5, 5, 77]} and pair["identical"] == 31
    # Remove precisely question 0, keeping the two opposite-order timings.
    expected = {}
    for name in ("full-5", "end_cloud-5"):
        first = next(r for r in rows if r["plan"] == name)
        cost = report.bill_plan(20, first["rounds"])
        total = data["plans"][name]["per_pass"]["wall_time"]
        expected[name] = (
            total
            - (3 if name == "full-5" else 200)
            - sum(cost[k] for k in report.LINKS)
        )
    assert pair["identical_only"]["change_pct"] == pytest.approx(
        100 * (expected["full-5"] / expected["end_cloud-5"] - 1)
    )
    rows[-1]["correct"] = not rows[-1]["correct"]
    with pytest.raises(ValueError, match="inconsistent repeat"):
        _run(tmp_path, rows)


@pytest.mark.parametrize(
    "where,changes",
    [
        (None, {"sync_s": 0}),
        (None, {"sync_s": float("nan")}),
        (None, {"sync_s": 0.95}),
        (None, {"correct": 1}),
        (None, {"argmax": [0]}),
        (None, {"index": 1}),
        (0, {"catchup": {"draft": 20}}),
        (0, {"outer_accepted": 2}),
        (1, {"catchup": {"little": 22}}),
        (1, {"catchup": {"draft": 21}}),
        (1, {"route": "end_cloud"}),
        (2, {"outer": 6}),
        (2, {"committed": 1}),
    ],
)
def test_reject_forged_rows(tmp_path, monkeypatch, where, changes):
    rows = _fixture(tmp_path, monkeypatch)
    row = next(r for r in rows if r["plan"] == "end_cloud-to-full")
    (row if where is None else row["rounds"][where]).update(changes)
    with pytest.raises(ValueError):
        _run(tmp_path, rows)


def test_reject_wrong_order_count_or_manifest(tmp_path, monkeypatch):
    rows = _fixture(tmp_path, monkeypatch)
    for wrong in (rows[:-1], rows + rows[:1], rows[::-1]):
        with pytest.raises(ValueError):
            _run(tmp_path, wrong)
    path = tmp_path / "inputs.json"
    original = json.loads(path.read_text())
    for field in ("splits", "plans", "trace_sha256", "capacity", "topk"):
        path.write_text(json.dumps({**original, field: None}))
        with pytest.raises(ValueError):
            _run(tmp_path, rows)
