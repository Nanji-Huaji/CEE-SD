"""Causal, per-request routing decisions from synthetic settled transfers."""

import numpy as np
import pytest

from tools import cee_router as routing


def link(i, size, ms_per_kb, ntt_ms):
    tx = size * ms_per_kb / 1e6
    return dict(
        round_idx=i, data_size_bytes=size, tx_time=tx, transfer_time=tx + ntt_ms / 1000
    )


def observe(router, i, lan=2, wan=4, queue=0.03):
    router.observe(link(i, 1000, lan, 1), link(i, 2000, wan, 9), queue)


def profiles(switch=None):
    return {
        "full": routing.RouteProfile(48, 4, 2000, 2000, switch_ms=100),
        "end_cloud": routing.RouteProfile(32, 4, 1000, 1000, switch_ms=switch),
        "edge_cloud": routing.RouteProfile(12, 2, 500, 500, switch_ms=0),
    }


def test_need_four_consecutive_rounds_and_fresh_observations():
    router = routing.GlobalRouter()
    candidates = profiles(0)
    for i in range(1, 5):
        assert router.suggest(i, "full", candidates).route == "full"
        observe(router, i)
    for _ in range(2):  # A suggestion is not an action or an observation.
        result = router.suggest(5, "full", candidates)
        assert result.route == "end_cloud" and result.reason
        assert result.ms_per_token == pytest.approx(
            {"full": 25, "end_cloud": 19.5, "edge_cloud": 27.5}
        )
    observe(router, 4)
    assert router.suggest(6, "full", candidates).route == "full"
    assert routing.GlobalRouter().suggest(5, "full", candidates).route == "full"


@pytest.mark.parametrize("bad", ["gap", "mismatch", "bytes", "tx", "ntt", "queue"])
def test_invalid_or_missing_round_cannot_trigger_switch(bad):
    router = routing.GlobalRouter()
    for i in (1, 2, 3):
        observe(router, i)
    i = 5 if bad == "gap" else 4
    lan, wan = link(i, 1000, 2, 1), link(i, 2000, 4, 9)
    if bad == "mismatch":
        wan["round_idx"] = 3
    elif bad == "bytes":
        lan["data_size_bytes"] = 0
    elif bad == "tx":
        wan["tx_time"] = float("nan")
    elif bad == "ntt":
        lan["transfer_time"] = lan["tx_time"] / 2
    router.observe(lan, wan, -1 if bad == "queue" else 0.03)
    assert router.suggest(i + 1, "full", profiles(0)).route == "full"


@pytest.mark.parametrize(
    "switch,expected",
    [(None, "full"), (20, "full"), (19, "end_cloud"), (18, "end_cloud")],
)
def test_missing_or_expensive_catchup_and_default_margin(switch, expected):
    router = routing.GlobalRouter()
    for i in range(1, 5):
        observe(router, i)
    # With 4 tokens each, compare 100 ms to 78 + switch: 2%, 3% or 4% saved.
    assert router.suggest(5, "full", profiles(switch)).route == expected


@pytest.mark.parametrize(
    "lan,wan,queue,full,edge",
    [(40, 4, 0.03, 44, 37), (2, 40, 0.03, 43, 36.5), (2, 4, 0, 17.5, 12.5)],
)
def test_persistence_uses_last_link_rates_and_queue(lan, wan, queue, full, edge):
    router = routing.GlobalRouter()
    for i in (1, 2, 3):
        observe(router, i)
    observe(router, 4, lan, wan, queue)
    result = router.suggest(5, "full", profiles())
    assert result.route == "edge_cloud"
    assert result.ms_per_token["full"] == pytest.approx(full)
    assert result.ms_per_token["edge_cloud"] == pytest.approx(edge)


def test_forecast_sees_only_last_four_normalized_payload_times_without_ntt():
    seen = []

    def forecast(history):
        seen.append(np.asarray(history).copy())
        return np.array([2, 40])

    router = routing.GlobalRouter(forecast)
    for i in range(1, 6):
        observe(router, i, lan=i, wan=i + 10)
    result = router.suggest(6, "full", profiles())
    np.testing.assert_allclose(seen[-1], [[2, 3, 4, 5], [12, 13, 14, 15]])
    assert result.route == "edge_cloud"
    assert result.ms_per_token["edge_cloud"] == pytest.approx(36.5)


def test_custom_margin_and_short_route_as_current():
    router = routing.GlobalRouter(margin=0.10)
    for i in range(1, 5):
        observe(router, i)
    assert router.suggest(5, "full", profiles(18)).route == "full"  # only 4%
    assert router.suggest(5, "edge_cloud", profiles(0)).route == "end_cloud"


def test_nonfinite_forecast_cannot_trigger_switch():
    router = routing.GlobalRouter(lambda history: np.array([float("nan"), 40]))
    for i in range(1, 5):
        observe(router, i)
    assert router.suggest(5, "full", profiles(0)).route == "full"
