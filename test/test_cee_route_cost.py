"""Fixed-route WAN20 bills, checked against small hand-worked requests."""

import pytest

from src.communication import configure_ntt_trace
from tools.cee_route_cost import bill


def _round(outer, accepted, committed, inner=0, inner_accepted=0):
    return dict(
        inner=inner,
        inner_accepted=inner_accepted,
        outer=outer,
        outer_accepted=accepted,
        committed=committed,
    )


def test_full_rejections_charge_both_residuals_and_historical_forwarding():
    result = bill("full", 3, [_round(5, 4, 5, inner=3, inner_accepted=1)])
    # k=32: 130 B indices/tail, 70 B rejection reply on each link.
    # Local: prompt 24, proposal 30, correction 12, rejection 200, final 12.
    # WAN: prompt 24, forwarded pair 16, all candidates 50, reply 12+200.
    # The prompt is a separate local exchange. WAN starts at the 2 Mbps floor.
    local = 0.000634 + 278 * 8 / 563e6
    wan = 0.05 + 302 * 8 / 2e6
    assert result == {
        "edge_end_data_bytes": 278,
        "edge_cloud_data_bytes": 302,
        "edge_end_comm_time": pytest.approx(local),
        "edge_cloud_comm_time": pytest.approx(wan),
        "queuing_time": 0.05,
        "first_communication_time": pytest.approx(local + wan),
        "bandwidth_mbps_mean": pytest.approx(2),
    }


@pytest.mark.parametrize(
    "route,local,first_local", [("end_cloud", 138, 86), ("edge_cloud", 56, 36)]
)
def test_short_paths_relay_once_and_use_real_commit_length(route, local, first_local):
    # Prompt 24, rejection round 30+12+20, accepted but capped round 40+12.
    # Only Edge-Cloud replaces these exchanges locally by 12 and 20 B.
    rows = [_round(3, 0, 1), _round(4, 4, 2)]
    result = bill(route, 3, rows, topk=2)
    assert result["edge_cloud_data_bytes"] == 138
    assert result["edge_end_data_bytes"] == local
    assert result["edge_end_comm_time"] == pytest.approx(0.000951 + local * 8 / 563e6)
    assert result["edge_cloud_comm_time"] == pytest.approx(0.1 + 138 * 8 / 2e6)
    assert result["queuing_time"] == 0.1
    assert result["first_communication_time"] == pytest.approx(
        0.050634 + first_local * 8 / 563e6 + 86 * 8 / 2e6
    )


@pytest.mark.parametrize(
    "route,local", [("full", 200), ("end_cloud", 184), ("edge_cloud", 128)]
)
def test_ids_send_framed_proposals_and_only_committed_tokens(route, local):
    # On WAN: prompt frame 40, proposal/reply 56+24 then 48+16 (capped,
    # no bonus). Terminal needs complete commits of 56 and 32 B except
    # on End-Cloud; Full also sends Little proposals of 40 and 32 B.
    rows = [_round(5, 4, 5), _round(4, 4, 2)]
    if route == "full":
        rows[0].update(inner=3, inner_accepted=1)
        rows[1].update(inner=2, inner_accepted=2)
    result = bill(route, 3, rows, mode="ids")
    assert result["edge_cloud_data_bytes"] == 184
    assert result["edge_end_data_bytes"] == local
    assert result == bill(route, 3, rows, mode="ids", topk=1024)


def test_paired_offset_advances_only_with_wan_time():
    # Scaled away_p1 run 6: sample 0 = 2, samples 1 and 2 below (Mbps).
    # Starting at sample 1, four short exchanges fit before the next 0.2 s
    # boundary. Counting queue time as WAN time would cross after only two.
    first, second = 4.687993488342685, 9.191898267317322
    rows = [_round(1, 1, 2)] * 5
    result = bill("end_cloud", 4, rows, offset=1)
    assert result["bandwidth_mbps_mean"] == pytest.approx((4 * first + second) / 5)
    assert result["edge_cloud_comm_time"] == pytest.approx(
        0.25 + 120 * 8e-6 / first + 22 * 8e-6 / second
    )
    assert result["queuing_time"] == 0.25
    assert bill("end_cloud", 4, rows, offset=1) == result


def test_external_ping_trace_cannot_silently_change_fixed_wan_latency():
    configure_ntt_trace([42.0])
    try:
        with pytest.raises(RuntimeError, match="50 ms"):
            bill("edge_cloud", 3, [_round(2, 1, 2)])
    finally:
        configure_ntt_trace([])


@pytest.mark.parametrize(
    "bad",
    [
        {"route": "cloud_end"},
        {"mode": "legacy"},
        {"prompt_len": 0},
        {"prompt_len": False},
        {"topk": 0},
        {"topk": 1.5},
        {"offset": True},
        {"offset": -1},
        {"offset": 145},
        {"rounds": []},
        {"rounds": (_round(2, 0, 1),)},
    ],
)
def test_invalid_request_rejected(bad):
    request = dict(route="end_cloud", prompt_len=1, rounds=[_round(2, 0, 1)])
    with pytest.raises(ValueError):
        bill(**(request | bad))


@pytest.mark.parametrize(
    "route,rows",
    [
        ("full", [None]),
        ("full", [{"inner": 1}]),
        ("end_cloud", [dict(_round(1, 0, 1), k=32)]),
        ("full", [_round(1, 0, 1)]),
        ("full", [_round(4, 0, 1, inner=1, inner_accepted=2)]),
        ("full", [_round(2, 0, 1, inner=2, inner_accepted=2)]),
        ("edge_cloud", [_round(3, 0, 1, inner=1)]),
        ("end_cloud", [_round(1, 0, 1, inner_accepted=1)]),
        ("end_cloud", [_round(0, 0, 1)]),
        ("end_cloud", [_round(1, 2, 1)]),
        ("end_cloud", [_round(1, -1, 1)]),
        ("end_cloud", [_round(1, 1, True)]),
        ("end_cloud", [_round(1, 1, 0)]),
        ("end_cloud", [_round(1, 0, 2)]),
        ("end_cloud", [_round(2, 2, 1), _round(1, 1, 2)]),
    ],
)
def test_inconsistent_or_incomplete_decisions_rejected(route, rows):
    with pytest.raises(ValueError, match="round 1"):
        bill(route, 3, rows)
