"""One function per figure for the dino_cm mechanism notebook (matplotlib). Each takes MechReport tables.

    from mech_plots import plot_arm_gains, plot_composition, plot_stream, plot_mediation, plot_cos_parts
    plot_arm_gains(r.arm_table(), r.overview(), title='...')
"""
import matplotlib.pyplot as plt
import numpy as np

from mech_analysis import COMPOSITION

RAMEN, CM = '#2b6cb0', '#c05621'
ARM_ORDER = ['dino_cm', 'cm_clipret', 'dino_search', 'ctrl_perm', 'cm_noself', 'cm_nozsq',
             'oracle_cm_notrue', 'oracle_trueq_flat', 'oracle_randq_flat']
COMP_COLORS = ['#718096', '#2f855a', '#9ae6b4', '#c53030', '#e2e8f0']


def _grid(n, ncols=3, w=5.2, h=3.4):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis('off')
    return fig, axes.flat


def plot_arm_gains(arms, overview, title):
    """Dot plot: each arm's gain over ramen (points), dino_cm's gain G and the noise floor as reference lines."""
    labels = list(overview['Dataset'])
    fig, axes = _grid(len(labels))
    for ax, ds in zip(axes, labels):
        t = arms[arms['Dataset'] == ds].set_index('arm').loc[ARM_ORDER]
        o = overview.set_index('Dataset').loc[ds]
        yy = np.arange(len(t))[::-1]
        colors = ['#805ad5' if a.startswith('oracle') else (CM if a == 'dino_cm' else '#4a5568') for a in t.index]
        ax.scatter(t['vs_ramen'], yy, c=colors, zorder=3)
        for yv, (a, r) in zip(yy, t.iterrows()):
            ax.annotate(f"{r['vs_ramen']:+.2f} ({r['net_images']:+,})", (r['vs_ramen'], yv), xytext=(4, 3),
                        textcoords='offset points', fontsize=7)
        ax.axvline(0, color=RAMEN, lw=1, label='Ramen')
        ax.axvline(o['G (pts)'], color=CM, ls='--', lw=1, label='dino_cm (G)')
        if not np.isnan(o['floor']):
            ax.axvspan(-o['floor'], o['floor'], color='#edf2f7', zorder=0, label='± noise floor')
        ax.set_yticks(yy)
        ax.set_yticklabels(t.index, fontsize=8)
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel('accuracy vs Ramen (pts, domain-avg; net images)', fontsize=8)
    axes[0].legend(fontsize=7, loc='lower right')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_composition(comp, title):
    """Stacked horizontal bars: what the active set's weight is made of, Ramen vs dino_cm, zero-shot right / wrong."""
    labels = list(dict.fromkeys(comp['Dataset']))
    fig, axes = _grid(len(labels), w=5.6, h=2.6)
    for ax, ds in zip(axes, labels):
        t = comp[comp['Dataset'] == ds]
        names = [f"{r['set']} · {r['split'].replace('zero-shot ', 'zs ')}" for _, r in t.iterrows()]
        left = np.zeros(len(t))
        for c, col in zip(COMPOSITION, COMP_COLORS):
            v = t[c].to_numpy()
            ax.barh(names, v, left=left, color=col, label=c, edgecolor='white', lw=0.5)
            for i, (lv, vv) in enumerate(zip(left, v)):
                if vv > 0.06:
                    ax.text(lv + vv / 2, i, f'{vv:.0%}', ha='center', va='center', fontsize=7)
            left += v
        ax.set_xlim(0, 1)
        ax.set_title(ds, fontsize=10)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_stream(stream, key, ylabel, title):
    """Line over the stream (deciles): `key` for ramen vs dino_cm, solid = zero-shot wrong, dashed = zero-shot right."""
    labels = list(dict.fromkeys(stream['Dataset']))
    fig, axes = _grid(len(labels), w=4.6, h=3.0)
    for ax, ds in zip(axes, labels):
        t = stream[stream['Dataset'] == ds]
        for split, ls in (('zero-shot wrong', '-'), ('zero-shot right', '--')):
            s = t[t['split'] == split]
            for name, col in (('ramen', RAMEN), ('dino_cm', CM)):
                ax.plot(s['decile'], s[f'{key}_{name}'], ls=ls, color=col, marker='o', ms=3,
                        label=f"{name}, {split.replace('zero-shot ', 'zs ')}")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel('stream decile', fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_mediation(med, title):
    """Zero-shot-wrong images: dino_cm's fixed and broken rate vs Ramen by quintile of the share change."""
    labels = list(dict.fromkeys(med['Dataset']))
    fig, axes = _grid(len(labels), w=4.6, h=3.0)
    for ax, ds in zip(axes, labels):
        t = med[med['Dataset'] == ds]
        x = t['bin'].to_numpy()
        ax.plot(x, 100 * t['fixed_rate'], color='#2f855a', marker='o', label='fixed vs Ramen')
        ax.plot(x, 100 * t['broken_rate'], color='#c53030', marker='o', label='broken vs Ramen')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{lo:+.3f}\n…{hi:+.3f}' for lo, hi in zip(t['lo'], t['hi'])], fontsize=6)
        for xi, (_, r) in zip(x, t.iterrows()):
            ax.annotate(f"{r['fixed']:,}/{r['broken']:,}", (xi, 100 * r['fixed_rate']), xytext=(0, 4),
                        textcoords='offset points', fontsize=6, ha='center')
        ax.set_title(ds, fontsize=10)
        ax.set_ylabel('% of zero-shot-wrong images', fontsize=8)
    axes[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_cos_parts(parts, title):
    """Stacked bars: where mean cos(update, g_CE) comes from (own entry / same-label / zero-shot-queue other / rest)."""
    labels = list(dict.fromkeys(parts['Dataset']))
    fig, axes = _grid(len(labels), w=4.8, h=2.8)
    cols = {'self': '#718096', 'same': '#2f855a', 'zsq_other': '#c53030', 'rest': '#a0aec0'}
    for ax, ds in zip(axes, labels):
        t = parts[parts['Dataset'] == ds]
        names = [f"{r['set']} · {r['split'].replace('zero-shot ', 'zs ')}" for _, r in t.iterrows()]
        pos, neg = np.zeros(len(t)), np.zeros(len(t))
        for p, c in cols.items():
            v = t[p].to_numpy()
            base = np.where(v >= 0, pos, neg)
            ax.barh(names, v, left=base, color=c, label=p, edgecolor='white', lw=0.5)
            pos += np.clip(v, 0, None)
            neg += np.clip(v, None, 0)
        ax.scatter(t['total'], names, color='black', marker='|', s=120, zorder=3, label='total')
        ax.axvline(0, color='black', lw=0.6)
        ax.set_title(ds, fontsize=10)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
