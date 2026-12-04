"""
Figures for the DINO-keys experiment (one function per figure, matplotlib, static).

    fig = plot_gain_vs_floor(table, floor)            # table: DinoKeysExperiment.table(...)
    fig = plot_domain_delta(delta, delta_images)       # analysis.per_domain(...)[1], analysis.per_domain_images(...)
    fig = plot_true_share(share_table)                 # analysis.true_share_table(...)
    fig = plot_share_over_stream(rolling)              # analysis.share_over_stream(...)

Palette copied from new_experiments/ramen_analysis.py (already validated; not imported, to avoid loading torch).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

TEXT, TEXT_2, MUTED, GRID, SURFACE, NEUTRAL = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb', '#f0efec'
BLUE, ORANGE, AQUA, RED = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
CATEGORICAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#4a3aa7']
RUN_COLORS = {'dk_off': '#8a8984', 'dk_dino': CATEGORICAL[0], 'dk_dino_search': CATEGORICAL[1],
              'dk_dino_weight': CATEGORICAL[2], 'dk_dino_bmatch': CATEGORICAL[3],
              'dk_clip_bsharp': CATEGORICAL[4], 'dk_clip_b10': CATEGORICAL[5]}
DIV = LinearSegmentedColormap.from_list('div_red_blue', [RED, NEUTRAL, BLUE])   # red = worse than Ramen

from analysis import LABELS  # noqa: E402


def _style(ax, grid='y'):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_gain_vs_floor(table, floor, title):
    """Accuracy minus Ramen per run (dot), shaded band = ± noise floor."""
    runs = [r for r in table.index if r not in ('NoAdapt', 'Ramen')]
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(runs) + 1.4))
    ax.axvspan(-floor, floor, color=NEUTRAL, zorder=0)
    ax.axvline(0, color=MUTED, lw=1)
    for y, r in enumerate(runs):
        row = table.loc[r]
        ax.scatter(row['vs_ramen'], y, s=80, color=RUN_COLORS.get(r, BLUE), edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{row['vs_ramen']:+.2f} pts ({int(row['vs_ramen_images']):+,} images)",
                    (row['vs_ramen'], y), xytext=(0, 9), textcoords='offset points', ha='center',
                    fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(runs)), [LABELS.get(r, r) for r in runs], fontsize=8, color=TEXT)
    ax.set_ylim(-0.6, len(runs) - 0.2)
    lim = max(floor * 1.5, np.abs(table.loc[runs, 'vs_ramen']).max() * 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel('domain-averaged accuracy minus Ramen (points); grey band = ± noise floor', fontsize=8, color=TEXT_2)
    _style(ax, grid='x')
    ax.set_title(title, fontsize=9.5, color=TEXT, loc='left', wrap=True)
    fig.tight_layout()
    return fig


def plot_domain_delta(delta, delta_images, title):
    """Heatmap: accuracy minus Ramen per domain (rows) and run (columns), cells labelled with points and images."""
    d = delta.drop(index='domain average', errors='ignore').drop(columns='dk_off', errors='ignore')
    fig, ax = plt.subplots(figsize=(1.6 * d.shape[1] + 1.5, 0.45 * d.shape[0] + 1.3))
    m = max(np.abs(d.to_numpy()).max(), 1e-6)
    ax.imshow(d.to_numpy(), cmap=DIV, norm=TwoSlopeNorm(0, -m, m), aspect='auto')
    for i, dom in enumerate(d.index):
        for j, r in enumerate(d.columns):
            ax.text(j, i, f'{d.loc[dom, r]:+.2f}\n{int(delta_images.loc[dom, r]):+,}', ha='center', va='center',
                    fontsize=7.5, color=TEXT)
    ax.set_xticks(range(d.shape[1]), [LABELS.get(r, r) for r in d.columns], fontsize=8, rotation=20, ha='right')
    ax.set_yticks(range(d.shape[0]), d.index, fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10, color=TEXT, loc='left')
    fig.tight_layout()
    return fig


def plot_true_share(share, title):
    """Dot plot: share of retrieval weight on same-true-label entries, per domain, one marker per run."""
    fig, ax = plt.subplots(figsize=(7, 0.45 * share.shape[0] + 1.4))
    offsets = np.linspace(-0.25, 0.25, share.shape[1])
    for off, r in zip(offsets, share.columns):
        ax.scatter(share[r] * 100, np.arange(share.shape[0]) + off, s=60, color=RUN_COLORS.get(r, BLUE), edgecolor=SURFACE,
                   linewidth=1.5, zorder=3, label=LABELS.get(r, r))
    ax.set_yticks(range(share.shape[0]), share.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('% of retrieval weight on entries with the query\'s true label (uses true labels)', fontsize=8,
                  color=TEXT_2)
    _style(ax, grid='x')
    ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    ax.set_title(title, fontsize=10, color=TEXT, loc='left')
    fig.tight_layout()
    return fig


def plot_share_over_stream(rolling, title):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for r in rolling.columns:
        ax.plot(rolling.index, rolling[r] * 100, lw=2, color=RUN_COLORS.get(r, BLUE), label=LABELS.get(r, r))
    ax.set_xlabel('stream position (image)', fontsize=8, color=TEXT_2)
    ax.set_ylabel('% weight on same true label', fontsize=8, color=TEXT_2)
    _style(ax)
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title(title, fontsize=10, color=TEXT, loc='left')
    fig.tight_layout()
    return fig
