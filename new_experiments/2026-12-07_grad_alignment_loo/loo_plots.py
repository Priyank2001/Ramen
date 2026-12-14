"""
Figures for the leave-one-out gradient-alignment experiment (one function per figure, matplotlib, static).

Colour = which run, the same in every figure: Ramen (blue), leave-one-out (violet).

    from loo_plots import *
    plot_per_domain(c.per_domain(), c.floor)
    plot_flips(c.transitions())
    plot_dumbbell(c.paired())
    plot_stream(c.stream(window=2000))
    plot_fix_rate(c.fix_rate_deciles('Ramen'), c.fix_rate_deciles('leave-one-out'))

Palette copied from new_experiments/ramen_analysis.py (already validated; not imported, to avoid loading torch).
"""
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT_2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
BLUE, VIOLET = '#2a78d6', '#4a3aa7'
COLOR = {'Ramen': BLUE, 'leave-one-out': VIOLET}


def _style(ax, grid='x'):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def plot_per_domain(t, floor):
    """Dot plot: leave-one-out minus Ramen accuracy per corruption; the overall noise floor for scale."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(t))
    ax.axvspan(-floor, floor, color=GRID, alpha=0.6, lw=0, label=f'± noise floor of the domain average ({floor})')
    ax.axvline(0, color=MUTED, lw=1)
    ax.scatter(t['LOO - Ramen'], y, s=60, color=VIOLET, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.set_yticks(y, t.index)
    ax.set_xlabel('leave-one-out − Ramen accuracy (points)', color=TEXT_2, fontsize=9)
    mean = t['LOO - Ramen'].mean()
    ax.set_title(f'Leaving out the own entry changes the domain-averaged accuracy by {mean:+.2f} points',
                 loc='left', fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, -0.28))
    _style(ax)
    fig.tight_layout()
    return fig


def plot_flips(t):
    """Stacked horizontal bars: images whose correctness differs between the runs, by zero-shot right / wrong."""
    rows = [r for r in t.index if r != 'all']
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    y = np.arange(len(rows))
    a = t.loc[rows, 'only Ramen right'].to_numpy()
    b = t.loc[rows, 'only LOO right'].to_numpy()
    ax.barh(y, a, color=BLUE, edgecolor=SURFACE, linewidth=2, label='only Ramen right')
    ax.barh(y, b, left=a, color=VIOLET, edgecolor=SURFACE, linewidth=2, label='only leave-one-out right')
    for yi, ai, bi in zip(y, a, b):
        ax.text(ai + bi + max(a + b) * 0.01, yi, f'{ai:,} vs {bi:,} (net {bi - ai:+,})', va='center', fontsize=8,
                color=TEXT_2)
    ax.set_yticks(y, rows)
    ax.set_xlim(0, max(a + b) * 1.35)
    ax.set_xlabel('images whose correctness differs between the two runs', color=TEXT_2, fontsize=9)
    net = int(t.loc['all', 'net (LOO - Ramen)'])
    ax.set_title(f'Leave-one-out loses on zero-shot-right images, gains on wrong ones: net {net:+,} images',
                 loc='left', fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.38), ncol=2)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_dumbbell(p):
    """Dumbbell: median cos(sign step, g_ce), Ramen -> leave-one-out, per image group whose own entry was stored."""
    p = p[[o == 'own entry stored' for o in p.index.get_level_values(1)]]
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(p) + 1.6))
    y = np.arange(len(p))[::-1]
    r, l = p['median cos step, Ramen'].to_numpy(), p['median cos step, LOO'].to_numpy()
    ax.hlines(y, np.minimum(r, l), np.maximum(r, l), color=MUTED, lw=2)
    ax.scatter(r, y, s=70, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3, label='Ramen')
    ax.scatter(l, y, s=70, color=VIOLET, edgecolor=SURFACE, linewidth=2, zorder=3, label='leave-one-out')
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [f'{a} ({n:,} images)' for (a, _), n in zip(p.index, p['n'])])
    ax.set_xlabel('median cos(sign of update, true-label CE gradient)', color=TEXT_2, fontsize=9)
    ax.set_title('Without its own entry a zero-shot-right image loses a little alignment;\na wrong one does not move',
                 loc='left', fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0, -0.3), ncol=2)
    ax.set_ylim(-0.5, len(p) - 0.5)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_stream(s):
    """Lines over the stream: rolling mean cos(sign step, g_ce) per run, and the same-photo replacement share."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    for j, (name, d) in enumerate(s.items()):
        ax = axes[0, j]
        for run in ('Ramen', 'leave-one-out'):
            ax.plot(d['position'], d[run], lw=2, color=COLOR[run], label=run)
        ax.set_title(f'{name}: rolling mean cos(sign step, g_ce)', loc='left', fontsize=9, color=TEXT)
        _style(ax, 'y')
        ax2 = axes[1, j]
        ax2.plot(d['position'], d['same photo'], lw=2, color=TEXT_2)
        ax2.set_ylim(0, 1)
        ax2.set_title('share whose replacement entry is the same photo', loc='left', fontsize=9, color=TEXT)
        ax2.set_xlabel('stream position', color=TEXT_2, fontsize=9)
        _style(ax2, 'y')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('Over the stream: the gap between the runs and how often the replacement is another corruption '
                 'of the same photo', x=0.01, ha='left', fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig


def plot_fix_rate(ramen, loo):
    """Lines: fix rate of zero-shot errors per decile of cos(sign step, g_ce), both runs."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for run, t in (('Ramen', ramen), ('leave-one-out', loo)):
        ax.plot(t.index.astype(int), t['fix rate %'], lw=2, marker='o', ms=7, mec=SURFACE, mew=1.5,
                color=COLOR[run], label=run)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel('decile of cos(sign step, g_ce) among zero-shot-wrong images (1 = lowest)', color=TEXT_2,
                  fontsize=9)
    ax.set_ylabel('fixed (%)', color=TEXT_2, fontsize=9)
    ax.set_title('In both runs the fix rate rises with alignment', loc='left', fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, 'y')
    fig.tight_layout()
    return fig
