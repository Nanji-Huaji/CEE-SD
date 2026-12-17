"""Average the six archived CPU replay bands and plot a descriptive entropy trend.

Each band gets 1/6 weight *within* each bin. For the Gaussian kernel smoother
(h=1 nat, as in the 20-Mbps plot), bin weights are the counts of matched decision
windows, not six independent replications. Dots: means of actual replay outputs.
Line: smoothed equal-band mean. Ribbon: pointwise min/max of the six smoothed
curves, not a confidence interval. No inference on empty bins or new decoding.

Run with the project environment: python -B path/to/plot_trend.py
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "entropy_bins.csv"
STEM = OUT / "fig6_multiband_mean_trend"
BANDS = (0.5, 1, 5, 10, 20, 46)
BINS = ("[0,1]", "(1,2]", "(2,4]", "(4,6]", "(6,8]", "(8,10]")
EDGES = np.array([0, 1, 2, 4, 6, 8, 10], dtype=float)
MID = (EDGES[:-1] + EDGES[1:]) / 2
H = 1.0
INK, MUTED = "#1D3341", "#4B6370"
COLORS = ("#166D7F", "#894776")
LIGHT = ("#C4DFE4", "#E9D4E1")


def load():
    manifest = json.loads((OUT.parent / "manifest.json").read_text(encoding="utf-8"))
    if (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        != manifest["artifact_sha256"][SOURCE.name]
    ):
        raise ValueError("Replay table differs from its manifest.")
    with SOURCE.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == "paper_cli_linear"]
    index = {(float(r["bandwidth_mbps"]), r["entropy_bin"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {(b, s) for b in BANDS for s in BINS}:
        raise ValueError("Expected exactly one record for every bandwidth and bin.")
    counts = np.array([[int(index[b, s]["n"]) for s in BINS] for b in BANDS])
    if not (
        np.all(counts == counts[0])
        and np.array_equal(counts[0], [803, 342, 221, 36, 8, 0])
    ):
        raise ValueError("Band counts do not describe the expected matched contexts.")
    val = np.full((len(BANDS), len(BINS), 2), np.nan)
    for ib, b in enumerate(BANDS):
        for j, s in enumerate(BINS):
            pair = [index[b, s][k] for k in ("mean_topk", "mean_threshold")]
            if counts[ib, j]:
                val[ib, j] = list(map(float, pair))
                if not np.isfinite(val[ib, j]).all():
                    raise ValueError(f"Missing means for populated bin {b}, {s}")
            elif pair != ["NA", "NA"]:
                raise ValueError(f"Empty bin {b}, {s} must remain NA.")
    return counts[0], val


def equal_mean(v):
    # Preserves constants exactly when the six bandwidths agree.
    return v[0] + np.mean(v - v[0], axis=0)


def smooth(n, values):
    ok = n > 0
    x = MID[ok]
    grid = np.linspace(x[0], x[-1], 261)
    weight = n[ok] * np.exp(-0.5 * ((grid[:, None] - x) / H) ** 2)
    weight /= weight.sum(axis=1, keepdims=True)
    per_band = weight @ values[:, ok, :]
    average = weight @ equal_mean(values[:, ok, :])
    np.testing.assert_allclose(average, equal_mean(per_band), atol=1e-12, rtol=0)
    return grid, average, per_band.min(axis=0), per_band.max(axis=0)


def write_csv(n, values, grid, y, lo, hi):
    means = equal_mean(values)
    with STEM.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "record_type",
                "bandwidths_mbps_equal_weight",
                "entropy_nats",
                "entropy_bin",
                "n_distinct_windows",
                "n_replay_outputs",
                "topk_mean",
                "topk_min_over_bands",
                "topk_max_over_bands",
                "threshold_mean",
                "threshold_min_over_bands",
                "threshold_max_over_bands",
                "kernel_width_nats",
            ]
        )
        bands = ";".join(map(str, BANDS))
        for j, (s, count) in enumerate(zip(BINS, n, strict=True)):
            if count:
                triples = np.stack(
                    [means[j], values[:, j].min(axis=0), values[:, j].max(axis=0)],
                    axis=1,
                )
                w.writerow(
                    [
                        "replay_bin_mean",
                        bands,
                        MID[j],
                        s,
                        count,
                        len(BANDS) * count,
                        *triples.flatten(),
                        "",
                    ]
                )
            else:
                w.writerow(["empty_bin", bands, MID[j], s, 0, 0, *(["NA"] * 6), ""])
        for xi, yi, low, high in zip(grid, y, lo, hi, strict=True):
            triples = np.stack([yi, low, high], axis=1)
            w.writerow(
                ["fitted_trend", bands, f"{xi:.4f}", "", "", "", *triples.flatten(), H]
            )


def draw(n, values, grid, y, lo, hi):
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    fig = plt.figure(figsize=(8.5, 6.8), facecolor="white")
    left, width = 0.123, 0.833
    fig.text(left, 0.94, "跨带宽平均的策略趋势", fontsize=22, color=INK, weight="bold")
    fig.text(
        left,
        0.889,
        "冻结策略离线回放   /   边云带宽：0.5、1、5、10、20、46 Mbps，每档等权",
        color=MUTED,
        fontsize=11,
    )
    handles = [
        Line2D(
            [],
            [],
            color="none",
            marker="o",
            mfc=INK,
            mec="white",
            ms=7,
            label="六档分箱均值",
        ),
        Line2D([], [], color=INK, lw=2.5, label="平均趋势"),
        Patch(facecolor="#D7E3E7", edgecolor="none", label="六档拟合曲线的范围"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(left - 0.01, 0.843),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=9.7,
        columnspacing=1.7,
    )
    means = equal_mean(values)
    ok = n > 0
    for j, (bottom, label, ylim, yticks) in enumerate(
        [
            (0.565, "平均 top-k", (-6, 214), (0, 50, 100, 150, 200)),
            (0.278, "平均停止阈值", (0, 0.63), (0, 0.2, 0.4, 0.6)),
        ]
    ):
        ax = fig.add_axes((left, bottom, width, 0.233))
        color = COLORS[j]
        ax.set(xlim=(0, 10), ylim=ylim, yticks=yticks, xticks=EDGES)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B9C5C9")
        ax.tick_params(axis="y", colors=MUTED, length=0, pad=5)
        ax.tick_params(
            axis="x",
            labelbottom=(j == 1),
            length=3 if j == 1 else 0,
            color="#A6B8C0",
            labelcolor=MUTED,
        )
        ax.set_ylabel(label, color=color, labelpad=8, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E8EB", lw=0.7)
        for i in np.flatnonzero(~ok):
            ax.axvspan(
                EDGES[i], EDGES[i + 1], facecolor="#F1F3F4", linewidth=0, zorder=1
            )
            ax.text(
                MID[i],
                ylim[0] + 0.51 * (ylim[1] - ylim[0]),
                "无样本",
                ha="center",
                color="#6A7C85",
                fontsize=10,
            )
        ax.fill_between(
            grid, lo[:, j], hi[:, j], color=LIGHT[j], edgecolor="none", zorder=2
        )
        ax.plot(grid, y[:, j], color=color, lw=2.5, solid_capstyle="round", zorder=3)
        ax.scatter(
            MID[ok],
            means[ok, j],
            s=39,
            facecolor=INK,
            edgecolor="white",
            lw=0.85,
            zorder=4,
        )
        for i in np.flatnonzero(ok):
            xi, yi = MID[i], means[i, j]
            diff = yi - np.interp(xi, grid, y[:, j])
            dy = -14 if diff < -0.025 * (ylim[1] - ylim[0]) else 7
            if yi < ylim[0] + 0.12 * (ylim[1] - ylim[0]):
                dy = 7
            text = f"{yi:.1f}".removesuffix(".0") if j == 0 else f"{yi:.3f}"
            ax.annotate(
                text,
                (xi, yi),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=INK,
                zorder=5,
                bbox=dict(
                    boxstyle="round,pad=.09", facecolor="white", lw=0, alpha=0.84
                ),
            )
    fig.text(
        left + width / 2, 0.201, "草稿熵（nats）", ha="center", color=INK, fontsize=11
    )
    strip = fig.add_axes((left, 0.13, width, 0.042))
    strip.axis("off")
    strip.set(xlim=(0, 10), ylim=(0, 1))
    for i, count in enumerate(n):
        face = "#EAF2F2" if count else "#F1F3F4"
        strip.add_patch(
            Rectangle(
                (EDGES[i], 0),
                EDGES[i + 1] - EDGES[i],
                1,
                facecolor=face,
                edgecolor="white",
                lw=1,
            )
        )
        strip.text(
            MID[i],
            0.5,
            str(count),
            ha="center",
            va="center",
            color=INK if count else MUTED,
        )
    fig.text(
        left - 0.012,
        0.151,
        "每档窗口数",
        color=MUTED,
        ha="right",
        va="center",
        fontsize=8.7,
    )
    fig.text(
        left,
        0.083,
        "六档回放同一批 40 道 GSM8K 题的 1,410 个决策窗口。色带为带宽间差异，不是置信区间。",
        fontsize=8.9,
        color=MUTED,
    )
    fig.text(
        left,
        0.044,
        "点位于熵区间中点；曲线按窗口数加权平滑（高斯核，h = 1 nat），不向无数据区间外推。",
        fontsize=8.9,
        color=MUTED,
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(STEM.with_suffix(f".{ext}"), dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    n, values = load()
    result = smooth(n, values)
    write_csv(n, values, *result)
    draw(n, values, *result)
