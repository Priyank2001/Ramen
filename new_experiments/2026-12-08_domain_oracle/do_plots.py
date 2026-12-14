"""
One function per figure for the domain-oracle notebook (matplotlib).

    import do_plots
    do_plots.gain_vs_floor(report)        # dot plot: each run vs Ramen, floor lines
    do_plots.per_domain_gain(report)      # oracle and its control per corruption
"""
import matplotlib.pyplot as plt

COLOR = {'dom_retrieve': '#1f6fb4', 'rand_retrieve': '#9ab8d8', 'dom_weight': '#2a9d5c', 'size_weight': '#9fd3b4',
         'rand_weight': '#c9e6d3', 'dom_off': '#888888', 'NoAdapt': '#444444', 'dist_keep': '#e0a100',
         'beta2.5': '#d1495b', 'beta5': '#d1495b', 'beta10': '#d1495b', 'beta20': '#d1495b'}


def gain_vs_floor(report, title=None):
    t = report.main_table()
    t = t[t.run != 'Ramen'].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(t) + 1.4))
    ax.scatter(t['vs Ramen (pts)'], t.run, color=[COLOR.get(r, '#333333') for r in t.run], s=60, zorder=3)
    for _, r in t.iterrows():
        ax.annotate(f"{r['vs Ramen (pts)']:+.2f} pts ({r['vs Ramen (images)']:+,} img)", (r['vs Ramen (pts)'], r.run),
                    xytext=(7, -3), textcoords='offset points', fontsize=8)
    for x in (-report.floor, report.floor):
        ax.axvline(x, color='#d1495b', ls='--', lw=1)
    ax.axvline(0, color='#999999', lw=0.8)
    ax.set_xlabel(f'domain-averaged accuracy vs Ramen (points); dashed = noise floor ±{report.floor}')
    ax.set_title(title or 'Each run vs Ramen (seed 0)')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    return fig


def per_domain_gain(report, runs=('dom_retrieve', 'rand_retrieve', 'dom_weight', 'size_weight'), title=None):
    t = report.per_domain()
    gain = t[[r for r in runs if r in t]].sub(t['Ramen'], axis=0).sort_values(runs[0])
    fig, ax = plt.subplots(figsize=(7.2, 0.33 * len(gain) + 1.5))
    for i, r in enumerate(gain.columns):
        ax.scatter(gain[r], gain.index, color=COLOR[r], label=r, s=28, zorder=3, marker='os^D'[i % 4])
    ax.axvline(0, color='#999999', lw=0.8)
    ax.set_xlabel('accuracy vs Ramen on this corruption (points; 5,000 images each)')
    ax.set_title(title or 'Gain per corruption')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    return fig


def nearest_share(by_dom, chance, title=None):
    s = by_dom.sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(s) + 1.3))
    ax.barh(s.index.astype(str), s.values * 100, color='#1f6fb4')
    ax.axvline(chance * 100, color='#d1495b', ls='--', lw=1, label=f'chance ({chance:.1%})')
    ax.set_xlabel("% of a query's non-empty queues whose nearest entry has the query's corruption")
    ax.set_title(title or "Ramen's nearest entries already match the corruption above chance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
