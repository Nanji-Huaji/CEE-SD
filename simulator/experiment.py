"""Paired sweeps and conservation checks for the shared-serving DES."""

import csv
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

from tools.ce_arch_cost import COST, counters, price

from .engine import Config, Engine, Result
from .pricing import SinglePrices
from .protocol import compile_trace
from .traces import load_traces


def baseline_check(rows):
    """Exact regression against the previous additive, zero-queue bill."""
    cost = json.loads(COST.read_bytes())
    single = SinglePrices()
    errors = []
    for row in rows:
        p = compile_trace(row, buffer_ar=True)
        x = Engine([p], Config(requests=1), single).run().completed[0]
        ref = price(counters(row, cost), "b20-n50-q0")
        err = abs(x.latency - ref["estimate_s"] * 1000)
        if (err > 1e-6 or x.wan_bytes != ref["wan_bytes"]
                or x.lan_bytes != ref["lan_bytes"] or x.delivered != p.tokens
                or x.edge_wait or x.cloud_wait or x.link_wait):
            raise RuntimeError(f"Bill mismatch: {p.arm}/{p.index}/{p.temp}")
        errors.append(err)
    return {"checked": len(errors), "max_absolute_ms": max(errors)}


def describe_request(r):
    t = r.first - r.arrival
    if not 0 < t <= r.latency or r.delivered != r.plan.tokens:
        raise RuntimeError("Broken token accounting")
    if not r.plan.stream:
        bill = (r.end_ms + r.edge_ms + r.cloud_ms + r.edge_wait + r.cloud_wait
                + r.link_wait + r.wire_ms)
        if not math.isclose(r.latency, bill, abs_tol=1e-5):
            raise RuntimeError("Unattributed request time")
    return dict(rid=r.rid, user=r.user, edge=r.edge, index=r.plan.index,
                temp=r.plan.temp, window=r.plan.window, tokens=r.delivered,
                arrival_ms=r.arrival, finish_ms=r.finish, latency_ms=r.latency,
                ttft_ms=t, tpot_ms=(r.latency-t)/max(1, r.delivered-1),
                end_ms=r.end_ms, edge_ms=r.edge_ms, cloud_ms=r.cloud_ms,
                edge_wait_ms=r.edge_wait, cloud_wait_ms=r.cloud_wait,
                kv_wait_ms=r.kv_wait, link_wait_ms=r.link_wait,
                lan_bytes=r.lan_bytes, wan_bytes=r.wan_bytes)


def _p95(values):
    return sorted(values)[math.ceil(len(values)*0.95)-1]


def summarize(result: Result, cfg: Config, slo_ms: float):
    rows = [describe_request(r) for r in result.completed]
    span = result.stop - result.start
    if span <= 0 or len(rows) < cfg.requests or (cfg.rate and len(rows) != cfg.requests):
        raise RuntimeError("Invalid measurement interval")
    toks = result.tokens_in_window
    completed_tokens = sum(r["tokens"] for r in rows)
    if cfg.rate and completed_tokens != toks:
        raise RuntimeError("Open-loop token mismatch after drain")
    lat = [r["latency_ms"] for r in rows]
    detail = dict(
        mode="poisson" if cfg.rate else "closed", users=None if cfg.rate else cfg.users,
        rate=cfg.rate or None, requests=len(rows), tokens=toks,
        completed_tokens=completed_tokens, span_s=span / 1000,
        system_tps=1000*toks/span, request_rps=1000*len(rows)/span,
        user_tps=1000*toks/span/cfg.users if not cfg.rate else None,
        mean_latency_ms=fmean(lat), p95_latency_ms=_p95(lat),
        p95_ttft_ms=_p95([r["ttft_ms"] for r in rows]),
        goodput_rps=1000*sum(x <= slo_ms for x in lat)/span,
        slo_ms=slo_ms, outstanding_at_last_arrival=result.backlog if cfg.rate else None,
        drain_s=(result.stop-result.last_arrival)/1000 if cfg.rate else None,
        pre_drain_rps=(result.served_before_drain*1000/result.last_arrival
                       if cfg.rate and result.last_arrival else None),
    )
    for col in ("ttft_ms", "tpot_ms", "end_ms", "edge_ms", "cloud_ms",
                "edge_wait_ms", "cloud_wait_ms", "kv_wait_ms", "link_wait_ms",
                "lan_bytes", "wan_bytes"):
        detail["mean_" + col] = fmean(r[col] for r in rows)
    for role in ("edge", "cloud"):
        names = [k for k in result.devices if k.startswith(role)]
        devs = [result.devices[k] for k in names]
        calls = sum(sum(d.histogram.values()) for d in devs)
        members = sum(sum(b*n for b, n in d.histogram.items()) for d in devs)
        util = [result.busy_ms[k] / span for k in names]
        detail.update({
            role + "_util": min(1., fmean(util)),
            role + "_max_util": min(1., max(util)),
            role + "_peak_kv": max(d.peak for d in devs),
            role + "_batches": calls,
            role + "_mean_batch": members / calls if calls else 0,
            role + "_mixed_batches": sum(d.mixed for d in devs),
        })
    return detail, rows


def run_sweep(raw: Path, out: Path, *, prices, cfg: Config, policies, temps,
              users, rates, slo_ms, lut=None):
    """Run a finite, draining open workload or steady fixed-concurrency sweeps."""
    if not (users or rates) or not 0 < slo_ms < math.inf:
        raise ValueError("Specify a workload and a positive SLO")
    if any(not 0 < rate < math.inf for rate in rates):
        raise ValueError("Poisson rates must be positive and finite")
    configs = [replace(cfg, users=n) for n in users]
    configs += [replace(cfg, rate=rate, warmup=0) for rate in rates]
    out.mkdir(parents=True, exist_ok=False)
    files = ("inputs.json", "choices.json", "rows.jsonl", "done.json")
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [COST, *(raw / name for name in files)]
    }
    if lut:
        hashes["lut"] = hashlib.sha256(lut.read_bytes()).hexdigest()
    meta = dict(
        configurations=[asdict(c) for c in configs], prices=type(prices).__name__,
        policies=policies, temps=temps, sha256=hashes, no_contention={},
    )
    if lut:
        meta.update(profile=prices.metadata, holdout=prices.validate())
    with (
        (out / "summary.csv").open("x", newline="") as f,
        (out / "requests.csv").open("x", newline="") as g,
    ):
        summary = requests = None
        case = 0
        for policy in policies:
            for arm, rows in load_traces(raw, policy, temps).items():
                meta["no_contention"][f"{policy}/{arm}"] = baseline_check(rows)
                plans = [compile_trace(r) for r in rows]
                for config in configs:
                    result = Engine(plans, config, prices).run()
                    stats, records = summarize(result, config, slo_ms)
                    key = dict(case=case, policy=policy, arm=arm, batch=cfg.batch,
                               edges=cfg.edges, seed=cfg.seed)
                    if summary is None:
                        summary = csv.DictWriter(f, fieldnames=[*key, *stats])
                        requests = csv.DictWriter(g, fieldnames=["case", *records[0]])
                        summary.writeheader()
                        requests.writeheader()
                    summary.writerow({**key, **stats})
                    requests.writerows(dict(case=case, **r) for r in records)
                    case += 1
                print(f"{policy} {arm}: {len(configs)} cases complete", flush=True)
    (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
