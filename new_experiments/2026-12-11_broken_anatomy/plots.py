"""One function per notebook figure (repo palette from ramen_analysis). Each takes BrokenProfile objects or their tables.

    from plots import plot_composition; plot_composition(summary_df)
"""
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, '..')
from ramen_analysis import BLUE, RED, MUTED, GRID, TEXT_2, NEUTRAL, _top_legend  # noqa: E402  (also sets rcParams)

GROUP_COLORS = {'both_right': NEUTRAL, 'fixed': BLUE, 'broken': RED, 'both_wrong': '#c9c8c3'}
GROUP_LABELS = {'both_right': 'both right', 'fixed': 'fixed (ZS wrong → Ramen right)',
                'broken': 'broken (ZS right → Ramen wrong)', 'both_wrong': 'both wrong'}


def plot_composition(summ):
    """Stacked horizontal bars: share of images in each zero-shot/Ramen outcome, per dataset, with counts."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, row in enumerate(summ.itertuples()):
        left = 0
        for g in GROUP_COLORS:
            n = getattr(row, g); w = 100 * n / row.images
            ax.barh(i, w, left=left, color=GROUP_COLORS[g], edgecolor='white', label=GROUP_LABELS[g] if i == 0 else None)
            if g in ('fixed', 'broken') and w >= 6:
                ax.text(left + w / 2, i, f'{n:,}\n{w:.1f}%', ha='center', va='center', fontsize=7.5,
                        color='white')
            left += w
    ax.set_yticks(range(len(summ)))
    ax.set_yticklabels([f'{r.dataset}\n{r.fixed:,} fixed · {r.broken:,} broken' for r in summ.itertuples()], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel('% of images (pooled over the stream)'); ax.grid(axis='y', visible=False)
    ax.set_title('Ramen fixes 2–5× more images than it breaks on every dataset', pad=28)
    _top_legend(ax, ncol=4)
    return fig


def plot_conf_ecdf(profiles):
    """ECDF of zero-shot top-1 probability for broken / fixed / both-right images, one panel per dataset."""
    fig, axes = plt.subplots(1, len(profiles), figsize=(3.1 * len(profiles), 3.2), sharey=True)
    for ax, p in zip(np.atleast_1d(axes), profiles):
        for g, col in [('stable', MUTED), ('fixed', BLUE), ('broken', RED)]:
            x = np.sort(p.top1(g)); y = np.arange(1, len(x) + 1) / len(x)
            lab = {'stable': 'both right', 'fixed': 'fixed', 'broken': 'broken'}[g]
            ax.plot(x, y, color=col, lw=1.8, label=f'{lab} (n={len(x):,})')
        ax.set_title(p.ds, fontsize=10); ax.set_xlim(0, 1); ax.set_xlabel('zero-shot top-1 probability')
        ax.legend(loc='lower right', fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel('fraction of images ≤ x')
    fig.suptitle('Broken images were barely right: their zero-shot confidence matches the fixed ones, '
                 'far below the both-right ones', fontsize=11, fontweight='bold', x=0.01, ha='left')
    fig.tight_layout()
    return fig


def plot_move_split(split):
    """Stacked bars: broken images by whether their class move fixes more than it breaks over the whole stream."""
    fig, ax = plt.subplots(figsize=(10, 3.0))
    parts = [('net_positive', BLUE, 'move fixes more than it breaks'), ('tie', MUTED, 'tie'),
             ('net_negative', RED, 'move breaks more than it fixes')]
    for i, row in enumerate(split.itertuples()):
        left = 0
        for k, col, lab in parts:
            n = getattr(row, f'broken_in_{k}'); w = 100 * n / row.broken
            ax.barh(i, w, left=left, color=col, edgecolor='white', label=lab if i == 0 else None)
            if w > 6:
                ax.text(left + w / 2, i, f'{n:,} ({w:.0f}%)', ha='center', va='center', fontsize=8, color='white')
            left += w
    ax.set_yticks(range(len(split))); ax.set_yticklabels(split.dataset); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel('% of broken images'); ax.grid(axis='y', visible=False)
    ax.set_title('Share of broken images inside moves that fix more than they break: high on CIFAR only',
                 pad=28)
    _top_legend(ax, ncol=3)
    return fig


def plot_domain_ratio(profiles):
    """Dot plot: fixed per broken image in each domain (reference line at 1 = break-even)."""
    rows = []
    for p in profiles:
        t = p.domains()
        for r in t.itertuples():
            rows.append((p.ds, r.domain, r.fixed / max(r.broken, 1), r.fixed, r.broken))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    names = [p.ds for p in profiles]
    jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(rows))
    for (d, name, ratio, f, b), jt in zip(rows, jitter):
        ax.scatter(ratio, names.index(d) + jt, color=BLUE, s=28, alpha=0.8, zorder=3)
    lo = min(rows, key=lambda r: r[2])
    ax.annotate(f'{lo[1]}: {lo[3]:,} fixed / {lo[4]:,} broken', (lo[2], names.index(lo[0])),
                xytext=(10, 12), textcoords='offset points', fontsize=8, color=TEXT_2,
                arrowprops=dict(arrowstyle='-', color=TEXT_2, lw=0.6))
    ax.axvline(1, color=RED, lw=1.2, ls='--'); ax.text(1.01, len(names) - 0.62, 'break-even', color=RED, fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xscale('log'); ax.set_xticks([1, 1.5, 2, 3, 4, 6]); ax.set_xticklabels(['1', '1.5', '2', '3', '4', '6'])
    ax.minorticks_off(); ax.set_xlabel('fixed images per broken image (log scale), one dot per domain')
    ax.set_title('No domain where Ramen breaks more than it fixes')
    return fig
