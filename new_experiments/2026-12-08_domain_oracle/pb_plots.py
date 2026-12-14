"""
Figures for the prompt-bank screen (reads pb_tables/ only).

    import pb_plots
    pb_plots.precision_dots('ImageNetC5K', verdict)    # every score's precision@q, with base rate / image distance / G2 bar
    pb_plots.per_domain_dumbbell('ImageNetC5K', 'js_generic20_t0.05')
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, 'pb_tables')
COLOR = {'js': '#1f6fb4', 'proj': '#9ab8d8', 'image_dist': '#d1495b', 'random': '#888888'}


def scores(ds):
    return pd.read_csv(os.path.join(T, f'{ds}_scores.csv'))


def precision_dots(ds, title=None):
    t = scores(ds).sort_values('precision_at_q')
    img = float(t.loc[t.score == 'image_dist', 'precision_at_q'].iloc[0])
    base = float(t.loc[t.score == 'random', 'precision_at_q'].iloc[0])
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(t) + 1.5))
    ax.scatter(t.precision_at_q * 100, t.score, color=[COLOR[k] for k in t.kind], zorder=3, s=26)
    ax.axvline(base * 100, color='#888888', ls=':', lw=1, label=f'random = base rate ({base:.1%})')
    ax.axvline(img * 100, color='#d1495b', ls=':', lw=1, label=f'image distance ({img:.1%})')
    ax.axvline((img + 0.10) * 100, color='#d1495b', ls='--', lw=1, label=f'G2 bar: image distance + 10 pts')
    ax.axvline(50, color='#333333', ls='--', lw=0.8, label='G2 bar: 50%')
    ax.set_xlabel('precision@q: % of kept (query, entry) pairs with the same true corruption (oracle = 100%)')
    ax.set_title(title or ds)
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    return fig


def per_domain_dumbbell(ds, best, title=None):
    p = pd.read_csv(os.path.join(T, f'{ds}_per_domain.csv'))
    w = p.pivot(index='domain', columns='score', values='precision_at_q')[[best, 'image_dist', 'random']] * 100
    w = w.sort_values(best)
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(w) + 1.4))
    ax.hlines(w.index, w['image_dist'], w[best], color='#cccccc', lw=2, zorder=1)
    ax.scatter(w['random'], w.index, color=COLOR['random'], label='random (base rate)', zorder=3, s=20)
    ax.scatter(w['image_dist'], w.index, color=COLOR['image_dist'], label='image distance', zorder=3, s=26)
    ax.scatter(w[best], w.index, color=COLOR['js'], label=best, zorder=3, s=26)
    ax.set_xlabel('precision@q (%) for queries of this corruption')
    ax.set_title(title or f'{ds}: per corruption')
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    return fig
