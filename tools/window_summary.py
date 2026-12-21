"""Summarize a window sweep against fixed within each (net, users) scenario.

n counts paired seeds. Percent changes compare arithmetic means, except for
the TPS gain range, which compares policies within each seed.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean
from typing import TextIO

METRICS = (
    "system_tps",
    "goodput_rps",
    "p95_latency_ms",
    "p95_ttft_ms",
    "rounds128",
    "wan_bytes128",
    "mean_l",
    "mean_d",
    "edge_util",
    "cloud_util",
)


def _read_pairs(source: TextIO):
    reader = csv.DictReader(source, strict=True)
    header = reader.fieldnames or []
    missing = {"net", "users", "seed", "policy", *METRICS}.difference(header)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    if len(set(header)) != len(header):
        raise ValueError("duplicate column names")

    scenarios = {}
    policies = {"fixed", "joint"}
    for row in reader:
        line = reader.line_num
        if None in row or None in row.values():
            raise ValueError(f"line {line}: wrong number of fields")
        net, policy = row["net"].strip(), row["policy"].strip()
        if any(key.lower() in ("", "nan") for key in (net, policy)):
            raise ValueError(f"line {line}: invalid net or policy")
        try:
            users, seed = int(row["users"]), int(row["seed"])
        except ValueError as exc:
            raise ValueError(f"line {line}: invalid users or seed") from exc
        values = {}
        for name in METRICS:
            try:
                value = float(row[name])
            except ValueError as exc:
                raise ValueError(f"line {line}: invalid {name}") from exc
            if not math.isfinite(value):
                raise ValueError(f"line {line}: non-finite {name}")
            values[name] = value

        seeds = scenarios.setdefault((net, users), {})
        pair = seeds.setdefault(seed, {})
        if policy in pair:
            raise ValueError(f"line {line}: duplicate {(net, users, seed, policy)}")
        pair[policy] = values
        policies.add(policy)

    if not scenarios:
        raise ValueError("empty sweep")
    for (net, users), seeds in scenarios.items():
        for seed, pair in seeds.items():
            missing = policies.difference(pair)
            if missing:
                raise ValueError(f"{(net, users, seed)}: missing {sorted(missing)}")
    return scenarios, ["fixed", *sorted(policies - {"fixed"})]


def _change(values: dict, fixed: dict, name: str) -> float:
    if fixed[name] <= 0:
        raise ValueError(f"fixed {name} must be positive to compute percent change")
    return 100 * (values[name] / fixed[name] - 1)


def summarize(source: TextIO) -> list[dict]:
    scenarios, policies = _read_pairs(source)
    result = []
    for (net, users), seeds in sorted(scenarios.items()):
        means = {
            policy: {
                name: fmean(pair[policy][name] for pair in seeds.values())
                for name in METRICS
            }
            for policy in policies
        }
        fixed = means["fixed"]
        for policy, avg in means.items():
            gains = [
                _change(pair[policy], pair["fixed"], "system_tps")
                for pair in seeds.values()
            ]
            result.append(
                {
                    "net": net,
                    "users": users,
                    "policy": policy,
                    "n": len(seeds),
                    **avg,
                    "gain_pct": _change(avg, fixed, "system_tps"),
                    "gain_min_pct": min(gains),
                    "gain_max_pct": max(gains),
                    "p95_change_pct": _change(avg, fixed, "p95_latency_ms"),
                    "rounds_change_pct": _change(avg, fixed, "rounds128"),
                    "goodput_delta_rps": avg["goodput_rps"] - fixed["goodput_rps"],
                }
            )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("comparisons", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.sweep.open(encoding="utf-8-sig", newline="") as source:
            rows = summarize(source)
        with args.comparisons.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
