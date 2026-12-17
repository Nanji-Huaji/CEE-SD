"""Draw the primary figure from its own binned CSV, never from a diagnostic policy."""
import csv
from pathlib import Path


def make_figure(folder):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FormatStrFormatter

    with (folder / 'entropy_bins.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert {r['variant'] for r in rows} == {'paper_cli_linear'}
    data = {(r['entropy_bin'], float(r['bandwidth_mbps'])): r for r in rows}
    bws = sorted({k[1] for k in data})
    bins = list(dict.fromkeys(r['entropy_bin'] for r in rows))
    ns = [int(data[b, bws[0]]['n']) for b in bins]
    assert len(data) == len(rows) == len(bws) * len(bins)
    assert all(int(data[b, w]['n']) == n for b, n in zip(bins, ns) for w in bws)
    ink, muted = '#172d3c', '#415868'
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'pdf.fonttype': 42,
                         'axes.unicode_minus': False, 'hatch.linewidth': 0.38})
    fig = plt.figure(figsize=(12, 5.95), facecolor='white')
    fig.text(.040, .927, 'Frozen policy choices across bandwidths', fontsize=23, weight='bold')
    fig.text(.041, .871, f'Offline frozen-policy replay   ·   {sum(ns):,} fixed contexts from 40 GSM8K questions   ·   Source link: 0.5 Mbps, NTT 20 ms',
             fontsize=12.1, color=muted)
    fig.add_artist(plt.Line2D([.04, .974], [.838, .838], color='#d7e0e4', lw=1.0,
                              transform=fig.transFigure))

    bottom, height = .258, .462
    label = fig.add_axes([.041, bottom, .121, height])
    label.set(xlim=(0, 1), ylim=(len(bins) - .5, -.5)); label.set_axis_off()
    label.text(0, 1.044, 'Entropy bin', transform=label.transAxes, fontsize=11.4, weight='bold')
    label.text(.99, 1.044, 'n', transform=label.transAxes, fontsize=11.4,
               fontstyle='italic', ha='right', weight='bold')
    for j, (b, n) in enumerate(zip(bins, ns)):
        label.text(0, j, b.replace(',', ', '), va='center', fontsize=12.1, color=ink if n else muted)
        label.text(.99, j, str(n), va='center', ha='right', fontsize=11.7, color=muted)

    panels = [(.181, 'A', 'Mean top-k', 'mean_topk', '.1f', (0, 220), [0, 110, 220], '%d',
               ['#edf7f4', '#c6e2db', '#85c0b1', '#418d80', '#135c54']),
              (.598, 'B', 'Mean stopping threshold', 'mean_threshold', '.3f', (.1, .6), [.1, .35, .6], '%.2f',
               ['#f4f0f9', '#dfd1ee', '#b7a3d0', '#8d75ae', '#564477'])]
    width = .376
    for left, tag, title, field, fmt, limits, ticks, tickfmt, palette in panels:
        cmap = LinearSegmentedColormap.from_list(field, palette)
        norm = Normalize(*limits)
        fig.text(left + .002, .782, tag, weight='bold', fontsize=12.2, color=palette[-1],
                 ha='left', va='center', bbox=dict(facecolor=palette[0], edgecolor='none',
                                                  boxstyle='round,pad=0.26,rounding_size=0.12'))
        fig.text(left + .030, .782, title, weight='bold', fontsize=14.1, va='center')
        ax = fig.add_axes([left, bottom, width, height])
        ax.set(xlim=(-.5, len(bws) - .5), ylim=(len(bins) - .5, -.5), yticks=[])
        ax.set_xticks(range(len(bws)), [f'{b:g}' for b in bws])
        ax.tick_params(axis='x', length=0, pad=5.5, labelsize=11.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, b in enumerate(bins):
            for j, w in enumerate(bws):
                value = data[b, w][field]
                missing = value == 'NA'
                assert missing == (ns[i] == 0)
                c = '#f1f3f5' if missing else cmap(norm(float(value)))
                kw = dict(edgecolor='#d7dde1', hatch='///', lw=0) if missing else dict(edgecolor='none')
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=c, **kw))
                # Put legible numerals on both light and dark backgrounds.
                rgb = mpl.colors.to_rgb(c)
                lum = sum(wt * ((s + .055) / 1.055) ** 2.4 if s > .04045 else wt * s / 12.92
                          for wt, s in zip((.2126, .7152, .0722), rgb))
                textcolor = muted if missing else ('#ffffff' if lum < .22 else '#12242f')
                ax.text(j, i, 'NA' if missing else format(float(value), fmt), ha='center', va='center',
                        fontsize=11.4, fontstyle='italic' if missing else 'normal', color=textcolor)
        for j in range(1, len(bws)):
            ax.axvline(j - .5, color='white', lw=1.5)
        for i in range(1, len(bins)):
            ax.axhline(i - .5, color='white', lw=1.5)
        ax.set_xlabel('Edge–cloud bandwidth (Mbps)', fontsize=11.8, labelpad=5)
        # Independent color keys, scaled to the observed means rather than the discrete action grid.
        bar = fig.add_axes([left + width * .62, .751, width * .37, .009])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar,
                          orientation='horizontal', ticks=ticks, format=FormatStrFormatter(tickfmt))
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=7.7, pad=1.1, colors=muted)

    fig.add_artist(plt.Line2D([.04, .974], [.144, .144], color='#d7e0e4', lw=1.0,
                              transform=fig.transFigure))
    fig.text(.041, .096, 'Cells are arithmetic means of selected actions.  n = decisions in each bin at every bandwidth; NA = empty bin.',
             color=muted, fontsize=10.9)
    fig.text(.041, .048, 'Paper checkpoint with linear CLI inputs. Only bandwidth changes; no end-to-end decoding or performance measurement.',
             color=muted, fontsize=10.9)
    fig.savefig(folder / 'bandwidth_replay.png', dpi=230, metadata={'Software': 'Matplotlib'})
    fig.savefig(folder / 'bandwidth_replay.pdf', metadata={'Title': 'Offline frozen-policy bandwidth replay',
                'Creator': 'plot_replay.py', 'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    import os
    import tempfile
    folder = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='.plot-tmp-', dir=folder) as tmp:
        os.environ.update(TMPDIR=tmp, XDG_CACHE_HOME=tmp, MPLCONFIGDIR=tmp, MPLBACKEND='Agg')
        make_figure(folder)
