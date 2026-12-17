"""Plot a descriptive trend from the five existing nonempty 20-Mbps bin means.

Run: python -B fit_trend.py (no GPU). Each mean is located at its entropy-bin
midpoint, not an individual decision. For H in [0.5, 7] the fitted value is
sum(n_i * K_i(H) * mean_i) / sum(n_i * K_i(H)), K_i=exp(-.5*((H-x_i)/h)^2).
Use h=1 nat (the median nonempty bin half-width); no monotonicity constraint,
extrapolation, uncertainty band, or new decoding. Empty bins are kept as NA.
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "entropy_bins.csv"
STEM = "fig6_20mbps_trend"
BINS = ("[0,1]", "(1,2]", "(2,4]", "(4,6]", "(6,8]", "(8,10]")
EDGES = np.array([0, 1, 2, 4, 6, 8, 10], dtype=float)
INK, MUTED = "#1E3542", "#526873"
BLUE, PURPLE = "#1A7084", "#864C83"


def read_means():
    with SOURCE.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == "paper_cli_linear"
                and float(r["bandwidth_mbps"]) == 20]
    if [r["entropy_bin"] for r in rows] != list(BINS):
        raise ValueError("Source bins or order changed.")
    n = np.array([int(r["n"]) for r in rows])
    values = np.array([[float(r[key]) if r[key] != "NA" else np.nan
                        for key in ("mean_topk", "mean_threshold")] for r in rows])
    if (np.any(n < 0) or not np.array_equal(np.isfinite(values),
                                             np.repeat((n > 0)[:, None], 2, axis=1))):
        raise ValueError("Counts and means do not agree.")
    return rows, n, values


def fit(n, values):
    ok = n > 0
    x = (EDGES[:-1] + EDGES[1:]) / 2
    h = float(np.median(np.diff(EDGES)[ok] / 2))
    support = x[ok]
    grid = np.linspace(support.min(), support.max(), 261)
    weights = n[ok] * np.exp(-0.5 * ((grid[:, None] - support) / h) ** 2)
    fitted = (weights / weights.sum(axis=1, keepdims=True)) @ values[ok]
    return x, h, grid, fitted


def export_data(rows, x, h, grid, fitted):
    dst = HERE / f"{STEM}.csv"
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["record_type", "wan_mbps", "entropy_nats", "entropy_bin",
                    "n_decisions", "topk", "stopping_threshold", "kernel_h_nats"])
        for r, xi in zip(rows, x, strict=True):
            tag = "replay_bin_mean" if int(r["n"]) else "empty_bin"
            w.writerow([tag, 20, xi, r["entropy_bin"], r["n"], r["mean_topk"],
                        r["mean_threshold"], ""])
        for xi, (k, t) in zip(grid, fitted, strict=True):
            w.writerow(["fitted_trend", 20, f"{xi:.4f}", "", "", k, t, h])


def draw(n, values, x, h, grid, fitted):
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback"],
                         "font.size": 10, "axes.unicode_minus": False, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.15, 6.35), facecolor="white")
    left, width = .118, .845
    fig.text(left, .935, "20 Mbps 下的策略趋势", fontsize=22, color=INK, weight="bold")
    fig.text(left, .883, f"固定策略离线回放   /   40 道 GSM8K 题   /   {n.sum():,} 次主控制器决策",
             fontsize=11, color=MUTED)
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec="white", ms=7, label="分箱均值"),
               Line2D([], [], color=BLUE, lw=2.5, label="按决策数加权的平滑趋势")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(left-.008, .833),
               ncol=2, frameon=False, fontsize=10, labelcolor=INK, columnspacing=1.7)

    ok = n > 0
    for j, (bottom, color, label, ylim, ticks) in enumerate([
        (.555, BLUE, "平均 top-k", (-6, 190), [0, 50, 100, 150]),
        (.267, PURPLE, "平均停止阈值", (0, .63), [0, .2, .4, .6]),
    ]):
        ax = fig.add_axes((left, bottom, width, .235))
        ax.set(xlim=(0, 10), ylim=ylim, yticks=ticks, xticks=EDGES)
        ax.tick_params(axis="x", labelbottom=(j == 1), length=3 if j == 1 else 0,
                       color="#A9B5BC", labelcolor=MUTED)
        ax.tick_params(axis="y", colors=MUTED, length=0, pad=5)
        ax.set_ylabel(label, color=color, labelpad=8, fontsize=11)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B6C3CA")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4E9EB", lw=.7)
        for i in np.flatnonzero(~ok):
            ax.axvspan(EDGES[i], EDGES[i+1], color="#F1F4F5", ec="none", zorder=1)
            ax.text(x[i], ylim[0] + .51 * (ylim[1]-ylim[0]), "无样本", ha="center",
                    va="center", fontsize=10, color="#637984")
        ax.plot(grid, fitted[:, j], color=color, lw=2.6, solid_capstyle="round", zorder=3)
        ax.scatter(x[ok], values[ok, j], s=40, facecolor=INK, edgecolor="white", lw=.85, zorder=4)
        for xi, yi in zip(x[ok], values[ok, j], strict=True):
            vfit = np.interp(xi, grid, fitted[:, j])
            dy = -14 if yi < vfit - .06 * (ylim[1] - ylim[0]) else 7
            if yi < ylim[0] + .12 * (ylim[1] - ylim[0]):
                dy = 7
            text = f"{yi:.1f}".removesuffix(".0") if j == 0 else f"{yi:.3f}"
            ax.annotate(text, (xi, yi), xytext=(0, dy), textcoords="offset points",
                        ha="center", fontsize=8.4, color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=.11", facecolor="white", alpha=.85, lw=0))
    fig.text(left + width / 2, .188, "草稿熵（nats）", color=INK, ha="center", fontsize=11)

    strip = fig.add_axes((left, .104, width, .047))
    strip.set(xlim=(0, 10), ylim=(0, 1)); strip.axis("off")
    for i, count in enumerate(n):
        face = "#EBF3F3" if count else "#F1F4F5"
        strip.add_patch(Rectangle((EDGES[i], 0), EDGES[i+1] - EDGES[i], 1,
                                  facecolor=face, edgecolor="white", linewidth=1.1))
        strip.text(x[i], .5, f"{count}", ha="center", va="center", color=INK if count else MUTED,
                   fontsize=10)
    fig.text(left-.011, .127, "决策数", color=MUTED, ha="right", va="center", fontsize=9)
    fig.text(left, .044, f"点位于各熵区间中点；曲线为高斯核平滑（h = {h:g} nat），仅在有数据的中点范围内绘制。",
             color=MUTED, fontsize=8.7)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    rows, n, values = read_means()
    x, h, grid, fitted = fit(n, values)
    export_data(rows, x, h, grid, fitted)
    draw(n, values, x, h, grid, fitted)
