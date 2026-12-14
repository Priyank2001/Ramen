"""One function per notebook figure. Colour = which part of the logit change (repo palette of 2026-11-18):
top-1 / rank effect F orange, class-in-domain offset G aqua, image-specific Q2 blue, total grey-black.

Usage: from wa_plots import plot_rank_profile; plot_rank_profile(frames)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from wa_analysis import HERE, OUTCOMES

TEXT, TEXT_2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
BLUE, ORANGE, AQUA, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7'
DS_COLOR = {'ImageNetC5K': BLUE, 'DomainNet': ORANGE, 'EuroSAT': AQUA}
PART_STYLE = {'F': ('rank effect F (top-1 bonus)', ORANGE, 'o'), 'G': ('class offset G', AQUA, 's'),
              'Q2': ('image-specific Q²', BLUE, 'D'), 'delta': ('total Δ', TEXT, '|')}


def _style(ax, grid='x'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_rank_profile(frames, max_rank=20):
    fig, ax = plt.subplots(figsize=(8, 4))
    for ds in frames:
        f = np.load(os.path.join(HERE, 'results', f'{ds}_s0_rankprofile.npy'))
        counts = frames[ds]['domain_idx'].value_counts().sort_index().to_numpy()
        prof = (f * counts[:, None]).sum(0) / counts.sum()
        r = np.arange(1, min(max_rank, len(prof)) + 1)
        prof = prof[:len(r)] - prof[1]  # relative to rank 2
        ax.plot(r, prof, color=DS_COLOR[ds], lw=2, marker='o', ms=4)
        ax.annotate(f'{ds}: top-1 +{prof[0]:.2f}', (1, prof[0]), xytext=(8, 0), textcoords='offset points',
                    color=TEXT, fontsize=9, va='center')
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks([1, 2, 3, 5, 10, 15, 20])
    ax.set_xlabel('zero-shot rank of the class', color=TEXT_2)
    ax.set_ylabel('mean logit change vs rank 2', color=TEXT_2)
    ax.set_title('Ramen raises the current top-1 class more than any other rank\n'
                 '(label-free rank profile f(r), pooled over domains, seed 0)', loc='left', fontsize=11, color=TEXT)
    _style(ax, 'y')
    fig.tight_layout()
    return fig


def plot_part_split(frames, readout='A'):
    """Mean read-out of each part per outcome (means add up exactly: total = F + G + Q2)."""
    fig, axes = plt.subplots(1, len(frames), figsize=(13, 3.9))
    for ax, (ds, df) in zip(axes, frames.items()):
        g = df.groupby('outcome', observed=True)
        rows = [o for o in OUTCOMES if o in g.groups]
        y = np.arange(len(rows))[::-1]
        for k, (name, col, m) in PART_STYLE.items():
            vals = g[f'{readout}_{k}'].mean().reindex(rows).to_numpy()
            ax.scatter(vals, y, color=col, marker=m, s=60 if m != '|' else 220, label=name, zorder=3,
                       edgecolor='white' if m != '|' else None, linewidth=1.5 if m != '|' else 2.5)
        n = g.size().reindex(rows)
        ax.set_yticks(y, [f'{o}\n({n[o]:,})' for o in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(ds, loc='left', fontsize=10, color=TEXT)
        ax.set_xlabel('mean first-order CE decrease A(·)' if readout == 'A' else 'mean margin change M(·)',
                      color=TEXT_2, fontsize=9)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0))
    fig.suptitle('On zero-shot-wrong images the top-1 bonus (orange) pulls against an image-specific lift toward the '
                 'true class (blue)', x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_true_class_percentile(frames):
    fig, axes = plt.subplots(1, len(frames), figsize=(13, 3.2))
    for ax, (ds, df) in zip(axes, frames.items()):
        w = df[~df.zs_ok]
        bins = np.linspace(0, 1, 21) if df['label'].max() > 20 else np.linspace(-1 / 18, 1 + 1 / 18, 11)
        ax.hist(w['pi_Q2'], bins=bins, color=BLUE, edgecolor='white', lw=1.5)
        ax.axvline(0.5, color=TEXT, lw=1.2, ls='--')
        med, above = w['pi_Q2'].median(), int((w['pi_Q2'] > 0.5).sum())
        ax.set_title(f'{ds}: median {med:.2f}; > 0.5 on {above:,} of {len(w):,} ({above / len(w):.0%})',
                     loc='left', fontsize=9.5, color=TEXT)
        ax.set_xlabel('true-class percentile of Q² (0.5 = chance)', color=TEXT_2, fontsize=9)
        _style(ax, 'y')
    axes[0].set_ylabel('zero-shot-wrong images', color=TEXT_2)
    fig.suptitle('After removing rank and class effects, the true class still gains more than other classes '
                 'on most wrong images', x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def plot_link(frames):
    """P0: logit-space first-order CE decrease vs the probe's ||g_ce|| cos(step, g_ce), zero-shot-wrong images."""
    fig, axes = plt.subplots(1, len(frames), figsize=(13, 3.4))
    for ax, (ds, df) in zip(axes, frames.items()):
        w = df[~df.zs_ok]
        x, y = w['ce_cos'].to_numpy(), w['A_delta'].to_numpy()
        lo, hi = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
        ax.hexbin(x, y, gridsize=50, extent=(*lo, *hi), cmap='Blues', mincnt=1, bins='log')
        rho = spearmanr(x, y).statistic
        ax.set_title(f'{ds}: Spearman ρ = {rho:.2f} ({len(w):,} images)', loc='left', fontsize=9.5, color=TEXT)
        ax.set_xlabel('‖g_ce‖ · cos(sign step, g_ce)  (probe)', color=TEXT_2, fontsize=9)
        _style(ax, 'both')
    axes[0].set_ylabel('A(Δ) from cached logits', color=TEXT_2)
    fig.suptitle('The logit-space read-out tracks the parameter-space cosine (P0)', x=0.01, ha='left',
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def plot_e2(table):
    """E2: zero-shot-wrong images fixed and zero-shot-right images broken, Ramen vs without the rank effect."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    for ax, (col, title) in zip(axes, (('fixed', 'zero-shot errors fixed'), ('broken', 'zero-shot-right images broken'))):
        y = np.arange(len(table))[::-1]
        a, b = table[f'{col} Ramen'].to_numpy(), table[f'{col} no F'].to_numpy()
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=GRID, lw=3)
        ax.scatter(a, y, color=BLUE, s=60, zorder=3, label='Ramen')
        ax.scatter(b, y, color=ORANGE, s=60, zorder=3, label='Ramen − F (pooled)')
        for yi, ai, bi in zip(y, a, b):
            ax.annotate(f'{ai:,} → {bi:,}', (max(ai, bi), yi), xytext=(6, 0), textcoords='offset points',
                        va='center', fontsize=8.5, color=TEXT_2)
        ax.set_yticks(y, table.index)
        ax.set_xscale('log')
        ax.set_title(title, loc='left', fontsize=10, color=TEXT)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Removing the top-1 bonus fixes more errors but breaks more right images (E2, exploratory)',
                 x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig
