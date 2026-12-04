"""
Figures of the raw-gradient step sweep (one function per figure; inputs are SweepExperiment.table() frames).

    from plots import plot_accuracy_vs_eta, plot_best_gain
    plot_accuracy_vs_eta(tables, floors)     # {dataset: table}, {dataset: floor}
    plot_best_gain(tables, floors)
"""
import matplotlib.pyplot as plt
import numpy as np

from ramen_analysis import AQUA, BLUE, MUTED, ORANGE, SURFACE, TEXT_2  # shared, validated palette

from sweep_configs import RAMEN_LR


def plot_accuracy_vs_eta(tables, floors):
    """One panel per dataset: raw-gradient accuracy over eta, against Ramen (± floor) and zero-shot."""
    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4), sharey=False)
    for ax, (ds, t) in zip(np.atleast_1d(axes), tables.items()):
        g = t[t['rule'] == 'grad'].sort_values('eta')
        ramen = t.loc[f'sign_{RAMEN_LR:g}', 'acc']
        zs = t.loc['zero_shot', 'acc']
        ax.axhspan(ramen - floors[ds], ramen + floors[ds], color=BLUE, alpha=0.12, lw=0)
        ax.axhline(ramen, color=BLUE, lw=2, label=f'Ramen (sign, η={RAMEN_LR:g})')
        ax.axhline(zs, color=ORANGE, lw=2, ls='--', label='zero-shot')
        ax.plot(g['eta'], g['acc'], color=AQUA, lw=2, marker='o', ms=7, mec=SURFACE, mew=1.5,
                label='raw gradient θ₀ − η ĝ')
        best = g['acc'].idxmax()
        ax.set_xscale('log')
        lo = min(zs, g['acc'].max(), ramen) - 6
        ax.set_ylim(max(0, lo), max(ramen, g['acc'].max()) + 3)
        ax.set_title(f"{ds}\nbest η={g.loc[best, 'eta']:g}: {g.loc[best, 'vs_ramen']:+.2f} vs Ramen", fontsize=10)
        ax.set_xlabel('step size η (raw gradient)')
    np.atleast_1d(axes)[0].set_ylabel('accuracy, domain-avg (%)')
    np.atleast_1d(axes)[0].legend(fontsize=8, loc='center right', frameon=False)
    fig.suptitle('No raw-gradient step size reaches Ramen\'s sign step (shaded: Ramen ± noise floor; '
                 'curves below the band are cut off when they collapse)', x=0.01, ha='left', fontsize=12,
                 fontweight='bold')
    fig.tight_layout()
    return fig


def plot_best_gain(tables, floors):
    """Dot plot: best raw-gradient eta vs Ramen, with each dataset's noise floor."""
    rows = []
    for ds, t in tables.items():
        g = t[t['rule'] == 'grad']
        b = g['acc'].idxmax()
        ramen_correct = t.loc[f'sign_{RAMEN_LR:g}', 'correct']
        rows.append((ds, g.loc[b, 'vs_ramen'], g.loc[b, 'eta'], int(g.loc[b, 'correct'] - ramen_correct)))
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rows) + 1.2))
    for y, (ds, d, eta, dimg) in enumerate(rows):
        ax.plot([-floors[ds], floors[ds]], [y, y], color=MUTED, lw=6, alpha=0.35, solid_capstyle='butt')
        ax.scatter(d, y, s=70, color=AQUA, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f'{d:+.2f} pts ({dimg:+,} images), η={eta:g}', (d, y), xytext=(-10, 0),
                    textcoords='offset points', fontsize=8, color=TEXT_2, ha='right', va='center')
    ax.axvline(0, color=BLUE, lw=2)
    ax.set_xlim(min(r[1] for r in rows) - 4.5, max(floors.values()) + 0.3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel('best raw-gradient accuracy − Ramen (points, domain-avg); grey bar = ± noise floor')
    ax.set_title('Even the label-tuned best η stays below Ramen', fontsize=12)
    fig.tight_layout()
    return fig
