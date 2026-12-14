"""One function per notebook figure. Colours: dataviz reference palette (categorical slots in fixed order).
Datasets keep one colour everywhere; the four selections use blue / orange / aqua + grey (interior = reference).

Usage: import bd_plots as P; P.plot_error_rates(frames)
"""
import matplotlib.pyplot as plt
import numpy as np

from bd_analysis import OUTCOMES, e1_table, error_table, stream_profile, sweep_table
from bd_data import DATASETS

TEXT, TEXT_2, MUTED, GRID = '#191919', '#666666', '#9c9c9c', '#e6e6e6'
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
DS_COLOR = dict(zip(DATASETS, SLOTS))
SET_STYLE = {'DLAE boundary': ('#257de0', 'o'), 'margin-matched': ('#f47230', 's'),
             'random-matched': ('#00b894', 'D'), 'interior': ('#9c9c9c', '|')}
OUTCOME_COLOR = {'fixed': '#257de0', 'broken': '#f47230', 'both right': '#d9d9d9', 'both wrong': '#7a7a7a'}


def _style(ax, grid='x'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _end_labels(ax, xs, ys, names, gap=0.05):
    """Direct labels at line ends, nudged apart vertically so they never overlap (gap = fraction of the y range)."""
    lo, hi = ax.get_ylim()
    step = gap * (hi - lo)
    order = sorted(range(len(ys)), key=lambda k: ys[k])
    placed = []
    for k in order:
        y = ys[k] if not placed else max(ys[k], placed[-1] + step)
        placed.append(y)
        ax.annotate(names[k], (xs[k], ys[k]), xytext=(xs[k], y), textcoords='data', fontsize=7.5, color=TEXT_2,
                    va='center', ha='left')


def _labels(frames):
    return [DATASETS[ds]['label'] for ds in frames]


def plot_error_rates(frames, title=None):
    """Ramen error rate per selection (dot plot, one row per dataset)."""
    t = error_table(frames)
    names = _labels(frames)
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(names) + 1.6))
    for k, (name, (color, marker)) in enumerate(SET_STYLE.items()):
        sub = t[t.set == name].set_index('dataset').loc[names]
        y = np.arange(len(names)) + (k - 1.5) * 0.13
        ax.scatter(sub['error %'], y, color=color, marker=marker, s=60 if marker != '|' else 160,
                   lw=2 if marker == '|' else 0.8, edgecolor='white' if marker != '|' else None, zorder=3, label=name)
    b = t[t.set == 'DLAE boundary'].set_index('dataset').loc[names]
    for i, (n, e) in enumerate(zip(b['images'], b['error %'])):
        ax.annotate(f"{n.split(' (')[0]} flagged", (e, i - 0.2), xytext=(6, 0), textcoords='offset points',
                    fontsize=8, color=TEXT_2, va='center')
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Ramen error rate in the set (%)", color=TEXT_2)
    ax.set_xlim(0, 100)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=4, handletextpad=0.3)
    ax.set_title(title or 'Ramen errs far more on DLAE boundary points than inside classes', loc='left', color=TEXT,
                 fontsize=11, pad=26)
    fig.tight_layout()
    return fig


def plot_outcomes(counts, title=None):
    """Outcome vs zero-shot as stacked horizontal bars (share of each group), counts in the hover-free labels."""
    rows = [(DATASETS[ds]['label'], g, counts[ds].loc[g]) for ds in counts for g in ('boundary', 'interior')
            if g in counts[ds].index]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.3))
    for i, (ds, g, c) in enumerate(rows):
        total, left = c.sum(), 0.0
        for out in OUTCOMES:
            w = 100 * c[out] / total
            ax.barh(i, w, left=left, color=OUTCOME_COLOR[out], edgecolor='white', lw=2, height=0.72,
                    label=out if i == 0 else None)
            if out in ('fixed', 'broken') and w >= 3:
                ax.text(left + w / 2, i, f'{w:.0f}%', ha='center', va='center', fontsize=7.5,
                        color='white')
            left += w
        ax.text(101, i, f'n = {total:,}', va='center', fontsize=7.5, color=TEXT_2)
    ax.set_yticks(range(len(rows)), [f'{ds} · {g}' for ds, g, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel('share of the group (%)', color=TEXT_2)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.45, -0.12 - 0.3 / len(rows)))
    ax.set_title(title or "Ramen's fixed and broken images are concentrated on boundary points", loc='left',
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


def plot_e1(frames, title=None):
    """Exploratory E1: DLA-on-Ramen minus Ramen (domain-averaged points) against the noise floor."""
    t = e1_table(frames)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.axvline(0, color=MUTED, lw=1)
    for i, r in t.iterrows():
        ax.plot([-r.floor, r.floor], [i, i], color=GRID, lw=8, solid_capstyle='butt', zorder=1)
        ax.scatter(r['Δ points'], i, color=SLOTS[0], s=70, zorder=3, edgecolor='white')
        ax.annotate(f"{r['Δ points']:+.2f} ({r['Δ images (pooled)']} images)", (r['Δ points'], i), xytext=(0, 9),
                    textcoords='offset points', ha='center', fontsize=8, color=TEXT_2)
    ax.set_yticks(y, t.dataset)
    ax.set_ylim(len(t) - 0.5, -0.9)
    ax.set_xlabel('accuracy change vs Ramen (points, domain-averaged); grey band = ± noise floor', color=TEXT_2)
    _style(ax)
    ax.set_title(title or 'E1: predicting with the DLA-adjusted class instead of Ramen\'s', loc='left', color=TEXT,
                 fontsize=11)
    fig.tight_layout()
    return fig


def plot_sweep(sweep):
    """Boundary share and E1 gain over alpha, one line per dataset (two panels, one measure each)."""
    t = sweep_table(sweep)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [('boundary %', 'boundary points after adaptation (%)'),
              ('error boundary %', 'Ramen error rate on boundary points (%)'),
              ('E1 Δ points', 'DLA on Ramen − Ramen (points)')]
    for ax, (col, label) in zip(axes, panels):
        for ds, sub in t.groupby('dataset', sort=False):
            key = next(k for k, v in DATASETS.items() if v['label'] == ds)
            ax.plot(sub['α'], sub[col], color=DS_COLOR[key], lw=2, marker='o', ms=5)
            pre = sub[sub['pre-registered']]
            ax.scatter(pre['α'], pre[col], s=110, facecolor='none', edgecolor=DS_COLOR[key], lw=1.5, zorder=4)
        ends = t[t['α'] == t['α'].max()]
        _end_labels(ax, [a + 0.1 for a in ends['α']], list(ends[col]), list(ends['dataset']))
        if col == 'E1 Δ points':
            ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlabel('α (ring = pre-registered)', color=TEXT_2)
        ax.set_title(label, loc='left', fontsize=10, color=TEXT)
        ax.set_xlim(0.3, 4.3)
        _style(ax, grid='y')
    fig.tight_layout()
    return fig


def plot_stream(frames, bins=25):
    """Boundary share along the stream (DLAE's prior warms up from uniform)."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ends = []
    for ds, df in frames.items():
        p = stream_profile(df, bins)
        x = 100 * p['position'] / len(df)
        ax.plot(x, p['boundary %'], color=DS_COLOR[ds], lw=2)
        ends.append((x.iloc[-1] + 2, p['boundary %'].iloc[-1], DATASETS[ds]['label']))
    _end_labels(ax, *map(list, zip(*ends)))
    ax.set_xlabel('position in the stream (%)', color=TEXT_2)
    ax.set_ylabel('boundary points (%)', color=TEXT_2)
    ax.set_xlim(0, 115)
    _style(ax, grid='y')
    ax.set_title('Share of boundary points along the stream', loc='left', color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig
