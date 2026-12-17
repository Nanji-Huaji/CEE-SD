"""Causal link prediction, copy isolation, and route examples on CPU."""

import numpy as np
import pytest

from tools.cee_route_cost import bill
from tools.cee_router import HISTORY, GlobalRouter, LinkMLP, RouteProfile
from tools.cee_router_shadow import demo, example_profiles, fit_links, replay_request


def _round(accepted=3):
    return dict(
        inner=0,
        inner_accepted=0,
        outer=5,
        outer_accepted=accepted,
        committed=accepted + 1,
    )


@pytest.fixture(scope="module")
def model():
    return fit_links()


def test_observer_is_post_flush_excludes_local_prompt_and_cannot_rebill():
    events = []

    def observe(lan, wan, queue_s):
        events.append((lan.copy(), wan.copy(), queue_s))
        lan.clear()
        wan.update(data_size_bytes=1, tx_time=1000, transfer_time=1000)
        return "edge_cloud"  # advice does not execute a switch

    args = ("end_cloud", 17, [_round(), _round(5)])
    assert bill(*args, on_settled=observe) == bill(*args)
    assert len(events) == 2
    for i, (lan, wan, queue_s) in enumerate(events, 1):
        assert lan["round_idx"] == wan["round_idx"] == i
        assert queue_s == 0.05
        assert lan["data_size_bytes"] == (262 if i == 1 else 62)
        assert wan["data_size_bytes"] == (262 + 17 * 8 if i == 1 else 62)
        assert wan["transfer_time"] - wan["tx_time"] == pytest.approx(0.05)
        assert lan["transfer_time"] - lan["tx_time"] == pytest.approx(0.000317)


def test_mlp_is_shared_scale_equivariant_and_bounded(model):
    flat = np.array([[0.1] * HISTORY, [2.3] * HISTORY])
    np.testing.assert_allclose(model(flat), flat[:, -1])
    x = np.array([[0.4, 2.0, 1.0, 0.1], [0.4, 2.0, 1.0, 0.1]])
    y = model(x)
    assert y[0] == y[1] and y[0] != x[0, -1]
    assert 0.5 <= y[0] / x[0, -1] <= 2
    np.testing.assert_allclose(model(3 * x), 3 * y)


@pytest.mark.parametrize("runs", [[], [[1, 2, 3], [4, 5]], [[5, 6, 0, 4, 3]]])
def test_no_windows_spanning_runs_or_invalid_rates(runs):
    with pytest.raises(ValueError):
        LinkMLP(runs)


def test_held_out_suffix_does_not_change_prior_prediction(model):
    def run(suffix):
        rounds = [_round()] * HISTORY + [_round(suffix)]
        costs, rows = replay_request(
            model, "end_cloud", 100, rounds, example_profiles(2)
        )
        assert costs == bill("end_cloud", 100, rounds)
        assert len(rows) == 1  # precisely one usable plan; none after terminal
        _, size, mlp, baseline = rows[0]
        assert baseline[0] == pytest.approx(4.0)  # prior WAN sample was 2 Mbps
        return size, mlp[0], mlp[2]

    reject, accept = run(0), run(5)
    assert reject[0] != accept[0] and reject[1:] == accept[1:]


def test_example_routes_and_explicit_reentry_cost(model):
    assert demo(model, 563, 50, 2)["route"] == "full"
    assert demo(model, 563, 0, 2)["route"] == "end_cloud"
    assert demo(model, 0.2, 0, 2)["route"] == "edge_cloud"
    assert demo(model, 563, 0, 20)["route"] == "full"
    assert demo(model, 563, 0, None)["route"] == "full"


def test_zero_margin_tie_and_invalid_profiles():
    router = GlobalRouter(margin=0)
    bill("end_cloud", 2, [_round()] * HISTORY, on_settled=router.observe)
    p = RouteProfile(5, 2, 50, 50, 0)
    assert router.suggest(5, "full", {"end_cloud": p, "full": p}).route == "full"
    with pytest.raises(ValueError):
        RouteProfile(5, 0, 50, 50)
    with pytest.raises(ValueError):
        RouteProfile(5, 2, 50, 50, -1)
