"""Plotting helpers for offline 512-D VLM TTA baselines (dot plots vs noise floor, fixed/broken bars).

Usage:
    from b512_plots import plot_gain_vs_floor, plot_fixed_broken
"""
import matplotlib.pyplot as plt
import numpy as np

from b512_configs import DATASETS, METHOD_ORDER, METHODS

COLORS = {
    'tda': '#1f77b4',
    'dmn_zs': '#ff7f0e',
    'transclip_online': '#2ca02c',
    'transclip_iso': '#98df8a',
    'bca_pa': '#9467bd',
    'bca_full': '#d62728',
}


def plot_gain_vs_floor(loaded, source, title):
    """Dot plot of (method - Ramen) normalized and raw, with ±noise floor shaded per dataset."""
    ds_list = list(loaded.keys())
    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.6 * len(ds_list), 4.2), sharey=True)
    if len(ds_list) == 1:
        axes = [axes]

    y = np.arange(len(METHOD_ORDER))
    labels = [METHODS[m]['label'] for m in METHOD_ORDER]

    for ax, ds in zip(axes, ds_list):
        s = loaded[ds]['summary']
        floor = s['floor']
        vals = [s['runs'][f'{source}__{m}']['vs_ramen'] for m in METHOD_ORDER]
        d_imgs = [
            s['runs'][f'{source}__{m}']['fixed_vs_ramen'] - s['runs'][f'{source}__{m}']['broken_vs_ramen']
            for m in METHOD_ORDER
        ]
        ax.axvspan(-floor, floor, color='#e0e0e0', alpha=0.65, label='±noise floor')
        ax.axvline(0.0, color='#444444', lw=1.0, ls='--')
        for yi, m, v, di in zip(y, METHOD_ORDER, vals, d_imgs):
            ax.scatter([v], [yi], color=COLORS[m], s=70, zorder=3)
            ax.annotate(f'{v:+.2f} ({di:+,d})', (v, yi), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=7.5)
        ax.set_title(f"{DATASETS[ds]['label']}\n(floor {floor:.2f})", fontsize=10)
        ax.set_xlabel('Δ acc vs Ramen (pts)')
        ax.grid(axis='x', alpha=0.25)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    return fig


def plot_fixed_broken(loaded, ds, source):
    """Diverging horizontal bars of fixed vs broken images relative to Ramen for one dataset."""
    s = loaded[ds]['summary']
    n = s['n']
    y = np.arange(len(METHOD_ORDER))
    labels = [METHODS[m]['label'] for m in METHOD_ORDER]
    fixed = [s['runs'][f'{source}__{m}']['fixed_vs_ramen'] for m in METHOD_ORDER]
    broken = [-s['runs'][f'{source}__{m}']['broken_vs_ramen'] for m in METHOD_ORDER]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(y, fixed, color='#2ca02c', alpha=0.85, label='Fixed vs Ramen')
    ax.barh(y, broken, color='#d62728', alpha=0.85, label='Broken vs Ramen')
    ax.axvline(0, color='#333333', lw=1.0)
    for yi, f, b in zip(y, fixed, broken):
        net = f + b
        ax.text(f, yi, f' +{f:,}', va='center', ha='left', fontsize=8)
        ax.text(b, yi, f'{b:,} ', va='center', ha='right', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f'Images (out of {n:,})')
    ax.set_title(f"{DATASETS[ds]['label']} ({source} features): images fixed vs broken relative to Ramen")
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    return fig
