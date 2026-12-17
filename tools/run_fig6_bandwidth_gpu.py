"""Closed-loop Llama/GSM8K diagnostic on ONE already-reserved GPU; no provisioning.

Default: print commands only. Run from the project checkout with its environment:
  .venv/bin/python tools/run_fig6_bandwidth_gpu.py --samples 8 --bandwidths 0.5 46
  .venv/bin/python tools/run_fig6_bandwidth_gpu.py --samples 80 --execute

Add --execute to the first command for an 8-question smoke test. Before running,
stage the three model directories listed in configs/model_repos.json, both Llama
ARP heads under src/SpecDec_pp/checkpoints/acc_head and the two v3 policy files.
Copy the targets of any local symlinks, not just the links. Prepare the GSM8K
main/test split and the project's GPU environment as described in the README.

Independent diagnostic (fixed links, not the stochastic paper timing suite).
Expose one assigned GPU. Every arm launches a fresh decoder; no RL training or
replay. The script neither provisions nor shuts down the rental. Save the output
directory and stop the instance using the provider's billing controls.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from bisect import bisect_left
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
AGENTS = Path("checkpoints/rl_agents")
MAIN = AGENTS / "main/tiny-llama-1.1b--to--llama-2-13b/latest.pth"
LITTLE = AGENTS / "little/llama-68m--to--tiny-llama-1.1b/latest.pth"
HASHES = {
    MAIN: "e3df8c7f3bc5decf6a01fac4673dd3f077f3d1d4449fd1e43564419891e88c84",
    LITTLE: "4a08e73ac4688acb9688902921bd22c539a0389b1efe121e6db3b30a25bd7502",
}
BINS = ("[0,1]", "(1,2]", "(2,4]", "(4,6]", "(6,8]", "(8,10]")
UPPER = (1, 2, 4, 6, 8, 10)


def command(bw, n, cell, *, legacy_linear=False):
    scales = ("linear", "linear") if legacy_linear else ("log", "centi")
    # 'honest' fixes accounting only. Unlike 'paper_table5' it does NOT
    # silently enable a stochastic link. Only edge_cloud_bandwidth varies.
    args = f"""--protocol honest --eval_mode adaptive_tridecoding --model_source local
        --little_model llama-68m --draft_model tiny-llama-1.1b
        --target_model llama-2-13b --model_dtype bf16 --little_quantization none
        --draft_quantization none --target_quantization none
        --use_rl_adapter --disable_rl_update --rl_action_space topk_thr
        --state_bw_scaling {scales[0]} --state_latency_scaling {scales[1]}
        --main_rl_path {MAIN} --main_rl_best_path {MAIN}
        --little_rl_path {LITTLE} --little_rl_best_path {LITTLE}
        --edge_cloud_bandwidth {bw} --edge_end_bandwidth 563 --cloud_end_bandwidth 46
        --ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317 --batch_delay 0.05
        --min_bandwidth_mbps 0.1 --comm_bw_model fluid
        --transfer_top_k 300 --transfer_top_k_cap 0
        --small_draft_threshold 0.6 --draft_target_threshold 0.7
        --gamma 3 --gamma1 16 --gamma2 16 --seed 1234 --random_sample --sample_seed 1234
        --num_shots 3 --num_samples_per_task 1 --temp 0 --max_tokens 128
        --eval_data_num {n} --use_cuda_graph --dump_network_stats"""
    return [
        sys.executable,
        "eval/eval_gsm8k.py",
        *shlex.split(args),
        "--exp_name",
        str(cell),
    ]


def jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_weights():
    for name, expected in HASHES.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen checkpoint hash mismatch: {name}")


def collect(cell, bw, n):
    prefix = "adaptive_tridecoding_gsm8k"
    ids = [
        hashlib.sha256(r["question"].encode()).hexdigest()
        for r in jsonl(cell / (prefix + ".jsonl"))
    ]
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError(f"Missing or repeated GSM8K questions in {cell}")
    trace = jsonl(cell / "actions.jsonl")
    groups = []
    for name, step, b, t in [
        ("rl_adapter_main", 7352, bw, 50),
        ("rl_adapter_little", 7449, 563, 0.317),
    ]:
        group = [r for r in trace if r["agent"] == name]
        if not group or any(
            not (
                r["training"] is False
                and r["task"] == "gsm8k"
                and r["step"] == step
                and math.isclose(r["bw_mbps"], b)
                and math.isclose(r["ntt_ms"], t)
            )
            for r in group
        ):
            raise ValueError(
                f"{cell}: wrong or missing frozen {name} trace / units / link settings"
            )
        groups.append(group)
    main = groups[0]
    metrics = json.loads((cell / (prefix + "_metrics.json")).read_text())
    order = [r for _, r in metrics["comm_trace_edge_cloud"]]
    if not (
        len(main) == len(groups[1]) == metrics["target_forward_times"] == len(order)
        and order
        and order[0] == 1
        and order.count(1) == n
        and all(b == 1 or b == a + 1 for a, b in pairwise(order))
    ):
        raise ValueError(f"{cell}: action/round/prompt alignment failed")
    buckets = [[] for _ in BINS]
    outside = 0
    q = -1
    with (cell / "main_decisions.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "question_sha256",
                "round",
                "edge_cloud_mbps",
                "entropy_nats",
                "action_idx",
                "selected_topk",
                "selected_threshold",
            ]
        )
        for round_no, r in zip(order, main, strict=True):
            q += int(round_no == 1)
            h = float(r["entropy"])
            if not math.isfinite(h) or h < 0:
                raise ValueError(f"Invalid entropy: {h}")
            writer.writerow(
                [ids[q], round_no, bw, h, r["action_idx"], r["topk"], r["threshold"]]
            )
            i = bisect_left(UPPER, h)
            if i < len(BINS):
                buckets[i].append(r)
            else:
                outside += 1  # Report raw H>10, do not clip it into the last bin.
    rows = [
        (
            bw,
            label,
            len(rs),
            fmean(r["topk"] for r in rs) if rs else None,
            fmean(r["threshold"] for r in rs) if rs else None,
        )
        for label, rs in zip(BINS, buckets, strict=True)
    ]
    return rows, ids, outside


def plot(rows, out, n, overflow):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    bandwidths = list(dict.fromkeys(r[0] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for ax, col, title, cmap in zip(
        axes,
        [3, 4, 2],
        [
            "Mean selected top-k",
            "Mean ARP stopping threshold",
            "Number of main decisions",
        ],
        ["Blues", "Purples", "Greys"],
        strict=True,
    ):
        v = np.array([r[col] for r in rows], float).reshape(len(bandwidths), len(BINS))
        kw = dict(vmin=0, vmax=1) if col == 4 else dict(vmin=0)
        im = ax.imshow(v, cmap=cmap, aspect="auto", **kw)
        for (i, j), x in np.ndenumerate(v):
            text = (
                "—"
                if np.isnan(x)
                else (
                    f"{x:.2f}" if col == 4 else f"{x:.1f}" if col == 3 else str(int(x))
                )
            )
            color = "white" if np.isfinite(x) and im.norm(x) > 0.58 else "#202936"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)
        ax.set(
            xticks=range(len(BINS)),
            xticklabels=BINS,
            yticks=range(len(bandwidths)),
            yticklabels=[f"{b:g}" for b in bandwidths],
            xlabel="Draft entropy (nats)",
            title=title,
        )
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Fixed edge–cloud bandwidth (Mbps)")
    fig.suptitle(
        f"CEE-SD · closed-loop GPU diagnostic | {n} matched GSM8K questions per arm\n"
        "Frozen Llama main policy · dashes = no observations · "
        f"H > 10 excluded: {sum(overflow.values())} decisions",
        fontsize=12,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"fig6_closed_loop.{ext}", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument(
        "--legacy-linear",
        action="store_true",
        help="Reproduce historical linear/linear inputs instead of v3 log/centi.",
    )
    ap.add_argument(
        "--bandwidths", nargs="+", type=float, default=[0.5, 1, 5, 10, 20, 46]
    )
    ap.add_argument(
        "--out", type=Path, help="A NEW output directory; never append to an old run."
    )
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Run on the assigned local GPU (never rents one).",
    )
    a = ap.parse_args()
    if (
        not 1 <= a.samples <= 1319
        or len(set(a.bandwidths)) != len(a.bandwidths)
        or not all(math.isfinite(b) and b >= 0.1 for b in a.bandwidths)
    ):
        ap.error("Use 1–1319 questions and unique, finite bandwidths >=0.1 Mbps.")
    out = (
        a.out
        or ROOT
        / "experiments/fig6_gpu"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ).resolve()
    jobs = []
    for b in a.bandwidths:
        cell = out / f"bw_{b}"
        argv = command(b, a.samples, cell, legacy_linear=a.legacy_linear)
        jobs.append((b, cell, argv))
        trace_path = shlex.quote(str(cell / "actions.jsonl"))
        print(f"RL_ACTION_TRACE={trace_path} {shlex.join(argv)}", flush=True)
    if not a.execute:
        return
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        ap.error("Expose exactly one reserved BF16-capable GPU (CUDA_VISIBLE_DEVICES).")
    check_weights()
    out.mkdir(parents=True, exist_ok=False)
    ref, rows, overflow = None, [], {}
    for b, cell, argv in jobs:
        cell.mkdir()
        env = {**os.environ, "RL_ACTION_TRACE": str(cell / "actions.jsonl")}
        with (cell / "eval.log").open("x") as log:
            subprocess.run(
                argv,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        summary, ids, overflow[b] = collect(cell, b, a.samples)
        if ref is not None and ids != ref:
            raise ValueError(
                "Question order changed across bandwidths; do not pool the traces."
            )
        ref = ids
        rows.extend(summary)
    check_weights()
    with (out / "bins.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "edge_cloud_mbps",
                "entropy_bin_nats",
                "n",
                "mean_selected_topk",
                "mean_selected_threshold",
            ]
        )
        w.writerows(rows)
    (out / "run.json").write_text(
        json.dumps(
            dict(
                kind="closed-loop GPU, fixed simulated links; not paper timing",
                gpu=torch.cuda.get_device_name(),
                torch_version=torch.__version__,
                samples=a.samples,
                bandwidths=a.bandwidths,
                commands=[argv for _, _, argv in jobs],
                question_sha256=ref,
                checkpoint_sha256={str(k): v for k, v in HASHES.items()},
                entropy_over_10=overflow,
            ),
            indent=2,
        )
    )
    plot(rows, out, a.samples, overflow)
    print("Figures, binned CSV and per-arm raw traces:", out)


if __name__ == "__main__":
    main()
