"""Figures of 01_entropy_mix.ipynb. Usage: from em_plots import plot_gain_vs_floor; plot_gain_vs_floor(table)."""
import matplotlib.pyplot as plt
import numpy as np

from em_data import DATASETS

TEXT, TEXT_2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
ARMS = {'ent_mix': ('#2a78d6', 'o'), 'ent_mix_T0.5': ('#4a3aa7', 'D'), 'min_ent': ('#1baf7a', 's'),
        'const_mix': ('#8a8984', '^')}


def plot_gain_vs_floor(table):
    """Accuracy minus Ramen per dataset and rule, with the noise floor as a band."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ds = list(table.index)
    y = np.arange(len(ds))[::-1]
    for yi, d in zip(y, ds):
        f = DATASETS[d][1]
        ax.fill_betweenx([yi - 0.35, yi + 0.35], -f, f, color='#f0efec', zorder=0)
    for k, (arm, (col, m)) in enumerate(ARMS.items()):
        g = (table[arm] - table['ramen']).to_numpy()
        ax.scatter(g, y + (k - 1.5) * 0.15, color=col, marker=m, s=50, label=arm, zorder=3, edgecolor='white')
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [f'{d} (floor {DATASETS[d][1]})' for d in ds])
    ax.set_xlabel('accuracy − Ramen (points, domain-averaged; grey band = ± noise floor)', color=TEXT_2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', color=GRID)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    ax.set_title('No entropy-weighted mix leaves the noise band, and none beats a constant mix (seed 0)',
                 loc='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig
