"""Hand-worked WAN20 ledgers for prearranged greedy route changes."""

import pytest

from tools.cee_route_cost import bill, bill_plan


def _step(route):
    return dict(
        route=route,
        catchup={},
        inner=2 if route == "full" else 0,
        inner_accepted=1 if route == "full" else 0,
        outer=3,
        outer_accepted=2,
        committed=3,
    )


@pytest.mark.parametrize("route", ["full", "end_cloud", "edge_cloud"])
def test_unchanged_plan_matches_id_bill_and_observer_exactly(route):
    rows = [_step(route), dict(_step(route), committed=1)]
    fixed = [
        {k: v for k, v in r.items() if k not in ("route", "catchup")} for r in rows
    ]
    old, new = [], []
    expected = bill(
        route, 4, fixed, mode="ids", offset=3, on_settled=lambda *x: old.append(x)
    )
    result = bill_plan(4, rows, offset=3, on_settled=lambda *x: new.append(x))
    assert result == dict(expected, switch_control_bytes=0)
    assert new == old


def test_all_six_switches_piggyback_on_previous_lan_without_resetting_wan():
    full, end, edge = "full", "end_cloud", "edge_cloud"
    rows = [_step(r) for r in (full, end, edge, full, edge, end, end, full)]
    rows[3]["catchup"] = {"little": 3}
    events = []

    def observe(lan, wan, queue):
        assert lan["round_idx"] == wan["round_idx"] == len(events) + 1
        assert queue == 0.05
        events.append((lan["data_size_bytes"], wan["data_size_bytes"]))
        lan.clear()
        wan.clear()
        return full  # Advice cannot change the prearranged schedule.

    result = bill_plan(4, rows, offset=144, on_settled=observe)
    # Prompt 48 B on each hop. At every step WAN carries 3 IDs, one extra
    # and two headers. LAN uses 72/64/40 B for Full/End/Edge plus each Plan.
    assert events == [
        (88, 112),
        (80, 64),
        (56, 64),
        (88, 64),
        (56, 64),
        (64, 64),
        (80, 64),
        (72, 64),
    ]
    assert result["switch_control_bytes"] == 96
    assert result["edge_end_data_bytes"] == 632
    assert result["edge_cloud_data_bytes"] == 560
    assert result["queuing_time"] == 0.4
    assert result["edge_end_comm_time"] == pytest.approx(9 * 0.000317 + 632 * 8 / 563e6)
    # Four rounds in the last 200 ms sample, four after wraparound.
    last = 20.63282035012325
    assert result["edge_cloud_comm_time"] == pytest.approx(
        0.4 + 304 * 8e-6 / last + 256 * 8e-6 / 2
    )
    assert result["bandwidth_mbps_mean"] == pytest.approx((last + 2) / 2)
    assert result["first_communication_time"] == pytest.approx(
        0.050634 + 136 * 8 / 563e6 + 112 * 8e-6 / last
    )
    rows[3]["catchup"] = {}
    assert result == bill_plan(4, rows, offset=144)


def test_honest_preserves_rejections_and_completes_only_actual_full_commits():
    rows = [_step(r) for r in ("full", "edge_cloud", "end_cloud", "full")]
    rows[-1]["committed"] = 1  # Capped; the existing indexed token suffices.
    events = []

    def record(lan, wan, queue):
        events.append((lan["data_size_bytes"], wan["data_size_bytes"]))

    result = bill_plan(4, rows, mode="honest", topk=2, on_settled=record)
    # 32 B prompt, 20 B per rejection. Full local 64 + (16 or 0) for
    # missing IDs; Full WAN 62 + 16 forwarded. Each change costs 16 locally.
    assert events == [(96, 110), (44, 62), (78, 62), (64, 78)]
    assert result["switch_control_bytes"] == 48
    assert result["edge_end_data_bytes"] == 314
    assert result["edge_cloud_data_bytes"] == 312
    assert bill_plan(4, rows[:1], mode="honest", topk=2)["edge_end_data_bytes"] == 112


@pytest.mark.parametrize(
    "invalid",
    [
        {"route": "cloud_end"},
        {"route": None},
        {"catchup": []},
        {"catchup": {1: 2}},
        {"catchup": {"draft": -1}},
        {"catchup": {"little": True}},
        {"catchup": {"draft": 1.5}},
        {"inner_accepted": 1},
        {"outer_accepted": 4},
        {"committed": 1},
        {"committed": True},
    ],
)
def test_malformed_plan_rejected_before_any_observation(invalid):
    rows = [_step("full"), _step("edge_cloud") | invalid, _step("end_cloud")]
    events = []
    with pytest.raises(ValueError, match="round 2"):
        bill_plan(4, rows, on_settled=lambda *x: events.append(x))
    assert not events
