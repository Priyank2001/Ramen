"""
One function per figure for the text-weighting notebook (matplotlib; reads tables/ only).

    import tw_plots
    tw_plots.frontier('ImageNetC5K')     # idea 1: true-queue share on zero-shot-wrong images vs concentration
    tw_plots.auroc_by_domain('ImageNetC5K')
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from tw_configs import G3_DELTA, LABEL, REF_T

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, 'tables')
COLOR = {'uniform': '#222222', 'zs_prob': '#1f6fb4', 'sem_hard': '#d1495b', 'sem_soft': '#e0a100',
         'zs_prob_x_sem_soft': '#2a9d5c'}
NAME = {'uniform': 'Ramen (uniform)', 'zs_prob': 'zs_prob (T sweep)', 'sem_hard': 'semantic, hard (tau sweep)',
        'sem_soft': 'semantic, soft (tau sweep)', 'zs_prob_x_sem_soft': f'zs_prob T={REF_T:g} x soft semantic'}


def queue_mass(ds):
    return pd.read_csv(os.path.join(TABLES, f'{ds}_queue_mass.csv'))


def frontier(ds, ax=None, y='M_true_wrong', title=None):
    """Each family traced over its temperature: true-class queue share (y) against median effective #queues (x)."""
    t = queue_mass(ds)
    ax = ax or plt.subplots(figsize=(6.4, 4.2))[1]
    for fam, g in t.groupby('family', sort=False):
        g = g.sort_values('median_n_eff')
        ax.plot(g.median_n_eff, g[y], marker='o' if fam != 'uniform' else 's', ms=4 if fam != 'uniform' else 8,
                color=COLOR[fam], label=NAME[fam], lw=1.5)
    ref = t[t.name == f'zs_prob_T{REF_T:g}'].iloc[0]
    ax.scatter([ref.median_n_eff], [ref[y]], s=120, facecolors='none', edgecolors=COLOR['zs_prob'], lw=2, zorder=5)
    ax.annotate(f'T={REF_T:g}', (ref.median_n_eff, ref[y]), xytext=(6, 6), textcoords='offset points',
                color=COLOR['zs_prob'])
    ax.axvline(ref.median_n_eff, color='#999999', lw=0.8, ls=':')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('median effective number of class queues, N_eff (log)')
    ax.set_ylabel({'M_true_wrong': 'mean share on true-class queue\n(zero-shot-wrong images, log)',
                   'M_true_right': 'mean share on true-class queue\n(zero-shot-right images, log)'}[y])
    ax.set_title(title or LABEL[ds])
    ax.grid(alpha=0.3, which='both')
    return ax


def frontier_grid(datasets, y='M_true_wrong', suptitle=None):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.2), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        frontier(ds, ax=ax, y=y)
    axes[0][0].legend(fontsize=8, loc='lower left')
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def auroc_by_domain(ds, title=None):
    """AUROC(text margin) - AUROC(-H) per domain, with the pre-registered +0.02 bar."""
    t = pd.read_csv(os.path.join(TABLES, f'{ds}_auroc.csv'))
    t = t.sort_values('margin_minus_entropy')
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(t) + 1.2))
    colors = ['#333333' if d == 'pooled' else '#1f6fb4' for d in t.domain]
    ax.scatter(t.margin_minus_entropy, t.domain, color=colors, zorder=3)
    for _, r in t.iterrows():
        ax.annotate(f'{r.margin_minus_entropy:+.3f}  (n={int(r.n):,})', (r.margin_minus_entropy, r.domain),
                    xytext=(6, -3), textcoords='offset points', fontsize=8)
    ax.axvline(0, color='#999999', lw=0.8)
    ax.axvline(G3_DELTA, color='#d1495b', lw=1, ls='--', label=f'pre-registered bar +{G3_DELTA}')
    ax.set_xlabel('AUROC(text margin) - AUROC(-entropy), zero-shot correctness')
    ax.set_title(title or LABEL[ds])
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    return fig
