"""Render one measured row of the published CPU replay; never run a new decode."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parent
BINS = ("[0,1]", "(1,2]", "(2,4]", "(4,6]", "(6,8]", "(8,10]")
VARIANT = "paper_cli_linear"
BLUE, PINK = "#17699A", "#A93A78"
INK, SECONDARY, MUTED = "#192F3D", "#485F6D", "#6B7D86"


def select(name, mbps):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["variant"] == VARIANT
                and float(r["bandwidth_mbps"]) == mbps]


def render(mbps):
    rows = select("entropy_bins.csv", mbps)
    overall, = select("bandwidth_summary.csv", mbps)
    assert [r["entropy_bin"] for r in rows] == list(BINS)
    n = [int(r["n"]) for r in rows]
    assert sum(n) == int(overall["n"])
    values = {}
    for field in ["mean_topk", "mean_threshold"]:
        assert all((r[field] == "NA") == (count == 0) for r, count in zip(rows, n, strict=True))
        vals = [float(r[field]) if count else math.nan for r, count in zip(rows, n, strict=True)]
        weighted = math.fsum(x*c for x, c in zip(vals, n, strict=True) if c) / sum(n)
        assert math.isclose(weighted, float(overall[field]), rel_tol=1e-12)
        values[field] = vals
    k, threshold = values["mean_topk"], values["mean_threshold"]

    out = ROOT / f"{mbps:g}mbps"
    out.mkdir(exist_ok=True)
    base = out / f"fig6_{mbps:g}mbps_replay"
    with base.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False})
    fig, left = plt.subplots(figsize=(7.4, 4.65))
    fig.subplots_adjust(left=.115, right=.885, top=.76, bottom=.235)
    right = left.twinx()
    x = list(range(len(BINS)))
    ceiling = max(50., 50.*math.ceil(1.14*max(v for v in k if math.isfinite(v))/50.))
    left.set(xlim=(-.45, len(BINS)-.55), ylim=(0, ceiling), ylabel="Mean selected top-k")
    right.set(ylim=(0, 1), ylabel="Mean stopping threshold")
    left.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    right.set_yticks([0, .25, .5, .75, 1]); right.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    for ax, edge, color in [(left, "left", BLUE), (right, "right", PINK)]:
        ax.spines[["top", "right" if edge == "left" else "left"]].set_visible(False)
        ax.spines[edge].set_color(color)
        ax.spines["bottom"].set_color("#AAB5BD")
        ax.tick_params(axis="y", colors=color, length=3, labelsize=9)
        ax.yaxis.label.set_color(color)
        ax.yaxis.labelpad = 6
    left.set_axisbelow(True)
    left.grid(axis="y", color="#DFE5E8", linewidth=.65)
    for j, count in enumerate(n):
        if not count:
            left.axvspan(j-.45, j+.45, facecolor="#F2F4F6", edgecolor="none", zorder=0)
            left.text(j, ceiling*.57, "No data", color=MUTED, ha="center", va="center", fontsize=9)
    line_k, = left.plot(x, k, color=BLUE, marker="o", ms=5, lw=2, label="Selected top-k")
    line_t, = right.plot(x, threshold, color=PINK, marker="^", ms=5.5, lw=1.9,
                         ls=(0, (4, 2)), label="Stopping threshold")
    for j, count in enumerate(n):
        if count:
            k_offset = (9, 5) if k[j] < 0.08 * ceiling else (0, 7)
            left.annotate(f"{k[j]:.1f}".removesuffix(".0"), (j, k[j]), xytext=k_offset,
                          textcoords="offset points", ha="center", color=BLUE, fontsize=8)
            # Keep low-valued labels above their separate threshold markers.
            offset = 7 if threshold[j] < .17 else -14
            right.annotate(f"{threshold[j]:.3f}", (j, threshold[j]), xytext=(0, offset),
                           textcoords="offset points", ha="center", color=PINK, fontsize=8)
    left.tick_params(axis="x", length=0, pad=6, colors=SECONDARY)
    left.set_xticks(x, [f"{b.replace(',', ', ')}\nn = {num:,}" for b, num in zip(BINS, n, strict=True)])
    left.set_xlabel("Draft entropy range (nats)", color=INK, labelpad=6)
    fig.text(.08, .925, f"CEE-SD strategy at {mbps:g} Mbps", fontsize=18, weight="bold", color=INK)
    fig.text(.08, .866, f"Offline policy replay  ·  {sum(n):,} decision windows from 40 GSM8K questions  ·  20 ms",
             fontsize=10, color=SECONDARY)
    fig.legend(handles=[line_k, line_t], loc="center", bbox_to_anchor=(.50, .811), ncol=2,
               fontsize=9, frameon=False, columnspacing=1.8, handlelength=2.6)
    fig.text(.08, .038, "n = recorded decisions in each bin. Only the edge–cloud bandwidth input was changed.",
             fontsize=8.3, color=SECONDARY)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(base.with_suffix(f".{ext}"), dpi=260, facecolor="white")
    plt.close(fig)
    print(f"{base} · {sum(n)} decisions · top-k={overall['mean_topk']} · threshold={overall['mean_threshold']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mbps", type=float, nargs="?", default=20, choices=(.5, 1, 5, 10, 20, 46))
    render(parser.parse_args().mbps)
