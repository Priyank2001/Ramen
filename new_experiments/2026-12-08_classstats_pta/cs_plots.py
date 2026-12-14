"""
Figures for the ClassStats-RAMEN-PTA notebook. One function per figure; each takes tables from cs_experiment.

    from cs_plots import gain_vs_floor, gamma_curves, weighting_diagnostics
    gain_vs_floor({'CIFAR10C': (table, floor), ...}, arms)
"""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {'registered': '#1f77b4', 'diagnostic': '#ff7f0e', 'control': '#7f7f7f', 'oracle': '#2ca02c', 'post hoc': '#9467bd'}


def gain_vs_floor(tables, arms):
    """Dot plot: accuracy minus Ramen (points) per dataset for the given {label: (arm, kind)}; dashed lines at +-floor."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 3.6), sharey=False)
    for ax, (ds, (t, floor)) in zip(np.atleast_1d(axes), tables.items()):
        labels = list(arms)
        for y, lab in enumerate(labels):
            arm, kind = arms[lab]
            if arm not in t.index:
                continue
            r = t.loc[arm]
            ax.plot(r.vs_ramen, y, 'o', color=COLORS[kind], ms=8)
            ax.annotate(f'{r.vs_ramen:+.2f} ({int(r.vs_ramen_img):+,} img)', (r.vs_ramen, y), xytext=(6, 4),
                        textcoords='offset points', fontsize=8)
        for x in (floor, -floor):
            ax.axvline(x, ls='--', color='k', lw=0.8)
        ax.axvline(0, color='k', lw=0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if ax is np.atleast_1d(axes)[0] else [''] * len(labels), fontsize=8)
        ax.set_title(f'{ds} (floor ±{floor})', fontsize=10)
        ax.set_xlabel('accuracy − Ramen (points, domain-avg)')
    fig.suptitle('Only the ORACLE arms beat Ramen by more than the floor; the registered method loses on every dataset',
                 fontsize=11)
    fig.tight_layout()
    return fig


def gamma_curves(tables, groups):
    """Accuracy vs gamma (blended classifier weight on the visual prototype) for each push group, per dataset."""
    gammas = [0, 0.1, 0.3, 0.5, 1]
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 3.6))
    for ax, (ds, (t, _)) in zip(np.atleast_1d(axes), tables.items()):
        for g in groups:
            ys = [t.loc[f'{g}_g{gm:g}', 'acc'] for gm in gammas if f'{g}_g{gm:g}' in t.index]
            ax.plot(gammas[:len(ys)], ys, marker='o', ms=3, label=g)
        ax.axhline(t.loc['Ramen', 'acc'], color='k', ls='--', lw=1, label='Ramen')
        ax.axhline(t.loc['NoAdapt', 'acc'], color='k', ls=':', lw=1, label='NoAdapt')
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel(r'$\gamma$ (0 = text classifier, 1 = visual means only)')
        ax.set_ylabel('accuracy % (domain-avg)')
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
    fig.suptitle(r'Blending visual means into the classifier ($\gamma>0$) hurts on CIFAR-10-C, helps on EuroSAT', fontsize=11)
    fig.tight_layout()
    return fig


def weighting_diagnostics(tables, groups, n_classes):
    """Mean alpha on the true class of zero-shot-wrong images (ORACLE diagnostic) vs chance 1/C, per group."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 3.4))
    for ax, (ds, (t, _)) in zip(np.atleast_1d(axes), tables.items()):
        vals = [t.loc[f'{g}_g0', 'alpha_true_wrong'] for g in groups]
        ax.barh(range(len(groups)), vals, color='#1f77b4')
        ax.axvline(1.0 / n_classes[ds], color='r', ls='--', lw=1, label=f'chance 1/C = {1 / n_classes[ds]:.3f}')
        for y, v in enumerate(vals):
            ax.annotate(f'{v:.3f}', (v, y), xytext=(3, -3), textcoords='offset points', fontsize=8)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(groups if ax is np.atleast_1d(axes)[0] else [''] * len(groups), fontsize=8)
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel(r'mean $\alpha_{i, y_i}$ on zero-shot-wrong images')
        ax.legend(fontsize=7)
    fig.suptitle('Label-free weightings put about chance-level weight on the true class of zero-shot-wrong images',
                 fontsize=11)
    fig.tight_layout()
    return fig
