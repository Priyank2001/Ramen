"""
One function per figure of 01_imagenet_hubness.ipynb. Each takes the tables from analysis.py and returns the figure.

    from plots import hub_share
    hub_share(profile_table)   # uses the repo palette (new_experiments/ramen_analysis.py)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ramen_analysis import AQUA, BLUE, MUTED, ORANGE, SURFACE, TEXT, TEXT_2  # noqa: E402  (palette + rcParams)

SINK, OTHER, HUB2HUB = '#eda100', AQUA, MUTED   # error groups
TRUE, ZS, RAMEN = MUTED, ORANGE, BLUE          # true share / zero-shot / Ramen


def _dot(ax, x, y, color, label=None, s=64):
    ax.scatter(x, y, s=s, color=color, edgecolor=SURFACE, linewidth=2, zorder=3, label=label)


def hub_share(profile):
    """Dumbbell per domain: true share of the 10 most-predicted classes -> share of predictions they receive."""
    p = profile.reset_index(drop=True)
    y = np.arange(len(p))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(p) + 1.2))
    ax.hlines(y, p.hub_true_share_pct, p.hub_share_pct, color=MUTED, lw=2, zorder=1)
    _dot(ax, p.hub_true_share_pct, y, TRUE, 'true share of those 10 classes')
    _dot(ax, p.hub_share_pct, y, ZS, 'share of zero-shot predictions')
    for yi, r in zip(y, p.itertuples()):
        ax.text(max(r.hub_share_pct, r.hub_true_share_pct) + 0.8, yi,
                f'{r.top_hub} ({r.top_hub_pred:,} pred / {r.top_hub_true} true)', va='center', fontsize=8, color=TEXT_2)
    ax.set_yticks(y, p.label)
    ax.set_xlim(0, p.hub_share_pct.max() + 22)
    ax.set_xlabel('% of the domain\'s images (top hub in brackets)')
    ax.set_title('Hubness is a corruption effect: clean ImageNet\'s top-10 classes take 2.3% of predictions, noise 34–40%')
    ax.legend(loc='lower right')
    return fig


def alignment(align):
    """Dot plot: rank (of 1,000, log scale) of each corruption's top hub by alignment with the corruption's mean feature."""
    a = align.reset_index(drop=True)
    y = np.arange(len(a))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(a) + 1.2))
    ax.axvline(500, color=MUTED, lw=1, ls='--')
    ax.text(500, len(a) - 0.4, 'random class (median 500)', fontsize=8, color=TEXT_2, ha='center')
    _dot(ax, a.rank_by_mean, y, ZS)
    for yi, r in zip(y, a.itertuples()):
        ax.text(r.rank_by_mean * 1.25, yi, f'{r.top_hub} ({r.top_hub_pred:,} predictions): rank {r.rank_by_mean}',
                va='center', fontsize=8, color=TEXT if r.rank_by_mean == 1 else TEXT_2,
                fontweight='bold' if r.rank_by_mean == 1 else 'normal')
    ax.set_xscale('log')
    ax.set_xlim(0.7, 4000)
    ax.set_yticks(y, a.domain)
    ax.set_xlabel(r'rank of the top hub by $w_c^\top \mu_d$ (1 = most aligned of 1,000; no labels used)')
    ax.set_title('The large sinks are the class most aligned with the corruption\'s mean image feature (7 of 15)')
    return fig


def error_split(sink):
    """Stacked horizontal bars: each corruption's zero-shot errors split into sink / hub-to-hub / other (counts)."""
    s = sink.reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(s) + 1.2))
    left = np.zeros(len(s))
    for col, color, lab in (('sink', SINK, 'sink error (into a top-10 class)'), ('hub_to_hub', HUB2HUB, 'hub to hub'),
                            ('other', OTHER, 'other error')):
        ax.barh(y, s[col], left=left, color=color, height=0.7, edgecolor=SURFACE, linewidth=2, label=lab)
        left += s[col].values
    for yi, r in zip(y, s.itertuples()):
        ax.text(r.wrong + 60, yi, f'{r.sink:,} of {r.wrong:,} ({r.sink_pct_of_wrong:.0f}%)', va='center', fontsize=8,
                color=TEXT_2)
    ax.set_yticks(y, s.domain)
    ax.set_xlim(0, s.wrong.max() * 1.3)
    ax.set_xlabel('zero-shot errors (of 5,000 images per corruption)')
    ax.set_title('Sinks hold 40–46% of the errors under noise, 38% under contrast, 5% under brightness')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
    return fig


def rank_dumbbell(sink):
    """Dumbbell: median rank of the true class, other errors -> sink errors, per corruption (log scale)."""
    s = sink.reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(s) + 1.2))
    ax.hlines(y, s.median_rank_other, s.median_rank_sink, color=MUTED, lw=2, zorder=1)
    _dot(ax, s.median_rank_other, y, OTHER, 'other errors')
    _dot(ax, s.median_rank_sink, y, SINK, 'sink errors')
    for yi, r in zip(y, s.itertuples()):
        ax.text(max(r.median_rank_sink, r.median_rank_other) * 1.2, yi,
                f'next guess right {r.top1_after_hub_removal_pct:.0f}% of {r.sink:,}', va='center', fontsize=8,
                color=TEXT_2)
    ax.set_xscale('log')
    ax.set_xlim(1.5, 1500)
    ax.set_yticks(y, s.domain)
    ax.set_xlabel('median rank of the true class among 1,000 (zero-shot cosine)')
    ax.set_title('Sink images have lost their class: true class at median rank 68–100 under noise/contrast/elastic')
    ax.legend(loc='lower right')
    return fig


def fix_by_rank(t):
    """Dots: Ramen fix rate (seed 0) within true-rank bins, sink vs other errors, labelled with counts."""
    bins = list(dict.fromkeys(t.rank_bin))
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for grp, color, dx in (('other', OTHER, -0.08), ('sink', SINK, 0.08)):
        g = t[t.group == grp].set_index('rank_bin').reindex(bins)
        ok = g.errors.values > 0
        ax.plot(x[ok] + dx, g.fix_pct.values[ok], color=color, lw=2, zorder=2)
        _dot(ax, x[ok] + dx, g.fix_pct.values[ok], color, f'{grp} errors')
        for xi, r in zip(x[ok] + dx, g[ok].itertuples()):
            ax.text(xi, r.fix_pct + (1.5 if grp == 'sink' else -3.2), f'{r.fixed:,}/{r.errors:,}', fontsize=7.5,
                    color=TEXT_2, ha='center')
    ax.set_xticks(x, bins)
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_ylim(-3, t.fix_pct.max() + 5)
    ax.set_xlabel('zero-shot rank of the true class')
    ax.set_ylabel('% fixed by Ramen (seed 0)')
    ax.set_title('At the same true-class rank, Ramen fixes sink errors more often than other errors')
    ax.legend()
    return fig


def ramen_hub(rt):
    """Dumbbell per corruption: predictions into the zero-shot top hub, zero-shot -> Ramen (seed 0)."""
    r = rt[rt.seed == 0].reset_index(drop=True)
    y = np.arange(len(r))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(r) + 1.2))
    ax.hlines(y, r.top_hub_pred_ramen, r.top_hub_pred_zs, color=MUTED, lw=2, zorder=1)
    _dot(ax, r.top_hub_pred_zs, y, ZS, 'zero-shot')
    _dot(ax, r.top_hub_pred_ramen, y, RAMEN, 'Ramen (seed 0)')
    for yi, row in zip(y, r.itertuples()):
        ax.text(max(row.top_hub_pred_zs, row.top_hub_pred_ramen) + 25, yi,
                f'{row.top_hub}: {row.top_hub_pred_zs:,} → {row.top_hub_pred_ramen:,}', va='center', fontsize=8,
                color=TEXT_2)
    ax.set_yticks(y, r.domain)
    ax.set_xlim(0, r.top_hub_pred_zs.max() * 1.45)
    ax.set_xlabel('images predicted as the corruption\'s zero-shot top hub (of 5,000)')
    ax.set_title('Ramen empties the noise and contrast sinks; frost, snow, fog and glass-blur sinks survive')
    ax.legend(loc='lower right')
    return fig
