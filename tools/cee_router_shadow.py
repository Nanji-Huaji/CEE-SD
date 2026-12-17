"""CPU-only telemetry replay. Recommendations never affect decoding or billing."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.communication import CommunicationSimulator
from src.trace_io import read_trace_file
from tools.arp_gpu_report import load_rows
from tools.cee_route_cost import _honest, bill
from tools.cee_route_report import SPLIT_SHA256, TRACE, _runs
from tools.cee_router import HISTORY, ROUTES, GlobalRouter, LinkMLP, RouteProfile

TRAIN_TRACE = Path(TRACE).with_name("away_p2.list")
COST = Path("configs/compute_cost_model_qwen15.json")


def fit_links():
    # Fit once, share the frozen predictor but NOT observation state.
    return LinkMLP(read_trace_file(str(TRAIN_TRACE), i) for i in range(1, 7))


def example_profiles(switch_ms):
    """Illustrative window-5 forecasts, not fitted route or switch costs."""
    cost = json.loads(COST.read_text())
    little, draft, target = (1000 * cost[k] for k in ("little", "draft", "target"))
    # Assume 3 inner accepts, 4 outer on Full; 3 on the short routes.
    full = dict(inner=5, inner_accepted=3, outer=9, outer_accepted=4, committed=5)
    short = dict(outer=5, outer_accepted=3, committed=4)
    result = {}
    for route, row, compute in (
        ("full", full, 5 * little + 6 * draft + target),
        ("end_cloud", short, 5 * little + target),
        ("edge_cloud", short, 5 * draft + target),
    ):
        lan, wan = _honest(route, row, 32)
        result[route] = RouteProfile(compute, row["committed"], lan, wan, switch_ms)
    return result


def demo(model, lan_mbps, queue_ms, switch_ms):
    """Constant-link stress cases starting on Full, with explicit assumptions."""
    profiles = example_profiles(switch_ms)
    router = GlobalRouter(model)
    sim = CommunicationSimulator(
        20,
        lan_mbps,
        20,
        ntt_ms_edge_end=0.317,
        ntt_ms_edge_cloud=50,
        min_bandwidth_mbps=0,
    )
    for i in range(1, HISTORY + 1):
        sim.set_round(i)
        sim.simulate_transfer(profiles["full"].lan_bytes, "edge_end")
        sim.simulate_transfer(profiles["full"].wan_bytes, "edge_cloud")
        router.observe(
            sim.stats["edge_end"][-1], sim.stats["edge_cloud"][-1], queue_ms / 1000
        )
    return dict(
        lan_mbps=lan_mbps,
        queue_ms=queue_ms,
        switch_ms=switch_ms,
        **asdict(router.suggest(HISTORY + 1, "full", profiles)),
    )


def replay_request(model, route, prompt_len, rounds, profiles):
    """Pair predictions with the next actual transmission, never an alternative."""
    routers = (GlobalRouter(model), GlobalRouter())
    predictions, records = [], []

    def settled(lan, wan, queue):
        i = wan["round_idx"]
        if predictions:
            # Realized size is an evaluation weight only, not a predictor input.
            actual = wan["tx_time"] * 1e6 / wan["data_size_bytes"]
            records.append((actual, wan["data_size_bytes"], *predictions))
            predictions.clear()
        for router in routers:
            start = perf_counter_ns()
            if not router.observe(lan, wan, queue):
                raise ValueError("Invalid settled round")
            if i == len(rounds):
                continue  # No Plan after the last commit.
            advice = router.suggest(i + 1, route, profiles)
            elapsed_us = (perf_counter_ns() - start) / 1000
            if i >= HISTORY:
                if advice.tx_ms_per_kb is None:
                    raise ValueError("Missing next-round forecast")
                predictions.append((advice.tx_ms_per_kb[1], elapsed_us, advice.route))

    costs = bill(route, prompt_len, rounds, on_settled=settled)
    return costs, records


def evaluate(root, model):
    meta = json.loads((root / "inputs.json").read_text())
    if (
        hashlib.sha256(json.dumps(meta["splits"]).encode()).hexdigest() != SPLIT_SHA256
        or meta["trace_sha256"] != hashlib.sha256(Path(TRACE).read_bytes()).hexdigest()
        or (meta["window"], meta["topk"], meta["capacity"]) != (5, 32, 608)
    ):
        raise ValueError("Expected the fixed three-route WAN20 manifest")
    prompts = [p for p in meta["splits"] if p[0] == "test"]
    path = root / "rows.jsonl"
    runs = _runs(load_rows(path), prompts)
    # Score each distinct path once. The reverse-order repeat is identical.
    # No measured re-entry profiles exist; this is a link forecast test only.
    profiles = example_profiles(None)
    records = []
    for route in ROUTES:
        for row, prompt in zip(runs[route][0], prompts, strict=True):
            costs, observations = replay_request(
                model, route, prompt[-1], row["rounds"], profiles
            )
            if costs != bill(route, prompt[-1], row["rounds"]):
                raise AssertionError("Observer changed the bill")
            records.extend(observations)
    result = dict(
        requests=len(prompts) * len(ROUTES),
        predictions=len(records),
        rows_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        trace_sha256=meta["trace_sha256"],
    )
    for index, name in enumerate(("mlp", "last_value")):
        errors, times = [], []
        for actual, size, *predictions in records:
            estimate, elapsed_us, _ = predictions[index]
            errors.append(abs(estimate - actual) * size)  # ms/kB * B = us
            times.append(elapsed_us)
        result[name] = dict(
            wan_tx_mae_us=float(np.mean(errors)),
            observe_plan_median_us=float(np.median(times)),
            observe_plan_p95_us=float(np.percentile(times, 95)),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routes", type=Path, help="WAN20 route directory for optional replay"
    )
    args = parser.parse_args()
    model = fit_links()
    report = {
        "train_trace_sha256": hashlib.sha256(TRAIN_TRACE.read_bytes()).hexdigest(),
        "illustrative_only": [
            demo(model, *case)
            for case in (
                (563, 50, 2),
                (563, 0, 2),
                (0.2, 0, 2),
                (563, 0, 20),
            )
        ],
    }
    if args.routes:
        report["forecast_only"] = evaluate(args.routes, model)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
