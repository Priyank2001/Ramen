"""
One function per figure (matplotlib), over ea_analysis.ArmTable objects.

    from ea_analysis import all_summaries
    from ea_plots import gain_vs_floor, purity_over_stream, fixed_broken
    tables = all_summaries()
    gain_vs_floor(tables); purity_over_stream(tables); fixed_broken(tables)
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ARM_COLORS = {'wrong_only': '#c2410c', 'random_skip': '#9ca3af', 'wrong_only_self': '#1d4ed8',
              'random_skip_self': '#60a5fa', 'ramen32': '#111827'}
ARMS_SHOWN = ('wrong_only', 'random_skip', 'wrong_only_self', 'random_skip_self')


def gain_vs_floor(tables, title=None):
    """Dot plot: accuracy change vs ramen32 per arm and dataset, shaded band = ± noise floor."""
    fig, axes = plt.subplots(1, len(tables), figsize=(3.6 * len(tables), 3.4), squeeze=False)
    for ax, (ds, t) in zip(axes[0], tables.items()):
        s = t.summary()
        ax.axvspan(-t.floor, t.floor, color='#e5e7eb', zorder=0)
        ax.axvline(0, color='#111827', lw=0.8)
        for y, arm in enumerate(ARMS_SHOWN):
            d, img = s.at[arm, 'vs_ramen32'], s.at[arm, 'vs_ramen32_img']
            ax.plot(d, y, 'o', color=ARM_COLORS[arm], ms=8)
            ax.annotate(f'{d:+.2f} ({img:+,} img)', (d, y), textcoords='offset points', xytext=(0, 8),
                        ha='center', fontsize=8)
        ax.set_yticks(range(len(ARMS_SHOWN)), ARMS_SHOWN if ax is axes[0][0] else [''] * len(ARMS_SHOWN))
        ax.set_ylim(-0.6, len(ARMS_SHOWN) - 0.3)
        ax.set_title(f'{ds} (floor ±{t.floor})', fontsize=10)
        ax.set_xlabel('accuracy vs ramen32 (points)')
    fig.suptitle(title or 'Admitting only zero-shot errors vs Ramen (seed 0; grey band = noise floor)', fontsize=11)
    fig.tight_layout()
    return fig


def purity_over_stream(tables, arms=('ramen32', 'wrong_only', 'random_skip')):
    """Line: share of cache entries whose true label = filed class, over the stream."""
    fig, axes = plt.subplots(1, len(tables), figsize=(3.6 * len(tables), 3.2), squeeze=False)
    for ax, (ds, t) in zip(axes[0], tables.items()):
        for arm in arms:
            st = t.cache_over_stream(arm)
            ax.plot(st['images'], 100 * st['purity'], color=ARM_COLORS[arm], label=arm, lw=1.4)
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel('images seen (thousands)')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:,.0f}'))
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel('cache entries filed under their true class (%)')
    axes[0][-1].legend(fontsize=8, frameon=False)
    fig.suptitle('Wrong-only admission fills the cache with mislabelled entries', fontsize=11)
    fig.tight_layout()
    return fig


def fixed_broken(tables, arms=('ramen32',) + ARMS_SHOWN):
    """Stacked horizontal bars: images fixed and broken relative to zero-shot, per arm and dataset."""
    fig, axes = plt.subplots(1, len(tables), figsize=(3.6 * len(tables), 3.2), squeeze=False)
    for ax, (ds, t) in zip(axes[0], tables.items()):
        s = t.summary().loc[list(arms)]
        n = s['n'].iloc[0]
        y = np.arange(len(arms))
        ax.barh(y, 100 * s['fixed_vs_zs'] / n, color='#16a34a', label='fixed')
        ax.barh(y, -100 * s['broken_vs_zs'] / n, color='#dc2626', label='broken')
        for yi, (f, b) in enumerate(zip(s['fixed_vs_zs'], s['broken_vs_zs'])):
            ax.annotate(f'+{f:,} / −{b:,}', (0, yi), textcoords='offset points', xytext=(0, 9), ha='center',
                        fontsize=7)
        ax.axvline(0, color='#111827', lw=0.8)
        ax.set_yticks(y, list(arms) if ax is axes[0][0] else [''] * len(arms))
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel('% of images (vs zero-shot)')
    axes[0][-1].legend(fontsize=8, frameon=False)
    fig.suptitle('Images fixed (green) and broken (red) relative to zero-shot', fontsize=11)
    fig.tight_layout()
    return fig
