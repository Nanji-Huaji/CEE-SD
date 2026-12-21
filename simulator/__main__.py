"""Replay paired Qwen1.5 workloads under shared edge and cloud scheduling."""

import argparse
from pathlib import Path

from .engine import Config
from .experiment import run_sweep
from .pricing import MeasuredPrices, SinglePrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path,
        default=Path("experiments/exp/ce_arch_20261217/runs/trial-02/raw"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", default=["validated", "anchor"])
    parser.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.2, 0.8])
    parser.add_argument(
        "--users", type=int, nargs="+",
        help="fixed total concurrency levels",
    )
    parser.add_argument(
        "--rates", type=float, nargs="+",
        help="Poisson requests/s, system-wide",
    )
    parser.add_argument("--requests", type=int, default=288)
    parser.add_argument(
        "--warmup", type=int, default=144,
        help="minimum closed-loop completions to discard",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--slo-ms", type=float, default=10000.0,
        help="end-to-end deadline for goodput",
    )
    parser.add_argument("--edges", type=int, default=1)
    parser.add_argument(
        "--lut", type=Path,
        help="profile both shared devices using this measured grid",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--batch-tokens", type=int, default=1024)
    parser.add_argument(
        "--edge-kv", type=int, default=65536,
        help="KV token capacity per edge",
    )
    parser.add_argument(
        "--cloud-kv", type=int,
        help="KV token slots (24576 with --lut, else 65536)",
    )
    parser.add_argument("--wan-mbps", type=float, default=20)
    parser.add_argument(
        "--wan-rtt", type=float, default=50,
        help="round-trip propagation (ms), without queueing",
    )
    parser.add_argument("--lan-mbps", type=float, default=563)
    parser.add_argument("--lan-rtt", type=float, default=0.317)
    opt = parser.parse_args()
    if opt.cloud_kv is None:
        # BF16 Qwen1.5-7B: 512 KiB per KV slot. Avoid budgeting 32 GiB for
        # KV alone on a 32 GiB card when comparing shared GPU profiles.
        opt.cloud_kv = 24576 if opt.lut else 65536
    cfg = Config(**{
        k: v for k, v in vars(opt).items()
        if k in Config.__annotations__ and k != "users"
    })
    users = opt.users or ([] if opt.rates else [1, 2, 4, 8, 16, 32, 64])
    prices = MeasuredPrices(opt.lut) if opt.lut else SinglePrices()
    if cfg.batch > prices.max_batch:
        parser.error("max batch exceeds measured range; supply a suitable --lut")
    run_sweep(
        opt.raw, opt.out, prices=prices, cfg=cfg, policies=opt.policies, lut=opt.lut,
        temps=opt.temps, users=users, rates=opt.rates or [], slo_ms=opt.slo_ms,
    )


if __name__ == "__main__":
    main()
