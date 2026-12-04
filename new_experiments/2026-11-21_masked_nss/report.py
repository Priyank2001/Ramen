"""
Tables and figures for 01_masked_nss.ipynb, read from the finished outputs (tables/, results/ImageNetC5K_masked_niqe.npz,
logs/); nothing is re-run. The mask picture uses masked_iqa.make_masks (CPU, no images).

    from report import MaskedNSSReport
    r = MaskedNSSReport()
    r.variants(); r.knn(); r.replay(); r.verdict(); r.agreement_with_full()
    fig = r.plot_masks(); fig = r.plot_knn(); fig = r.plot_replay()
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES, RESULTS = os.path.join(HERE, 'tables'), os.path.join(HERE, 'results')
CONTROL = {'centre96': 'randbox96', 'centre136': 'randbox136', 'ring96': 'randring96', 'ring136': 'randring136'}
KEPT = {'full': 1.0, 'centre96': 0.25, 'randbox96': 0.25, 'ring96': 0.75, 'randring96': 0.75,
        'centre136': 0.5, 'randbox136': 0.5, 'ring136': 0.5, 'randring136': 0.5}  # share of the 192 x 192 NIQE crop
ROLE = {'full': 'baseline', 'centre96': 'object', 'centre136': 'object', 'ring96': 'background', 'ring136': 'background',
        'randbox96': 'control (centre96)', 'randbox136': 'control (centre136)', 'randring96': 'control (ring96)',
        'randring136': 'control (ring136)'}
PAIRS = [('ring96', 'randring96'), ('centre136', 'randbox136'), ('ring136', 'randring136'), ('centre96', 'randbox96')]

TEXT_2, MUTED, GRID, NEUTRAL = '#52514e', '#8a8984', '#e4e3df', '#f0efec'
BLUE, ORANGE, AQUA, RED = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
COLORS = {'full': '#0b0b0b', 'centre96': BLUE, 'centre136': BLUE, 'ring96': ORANGE, 'ring136': ORANGE,
          'randbox96': '#9fc3ee', 'randbox136': '#9fc3ee', 'randring96': '#f5b393', 'randring136': '#f5b393'}


def _style(ax, grid='y'):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=8)


class MaskedNSSReport:
    """Reads the screen outputs of this folder and turns them into notebook tables and figures."""

    def __init__(self):
        rd = lambda f: pd.read_csv(os.path.join(TABLES, f))  # noqa: E731
        self._knn, self._rep, self._groups, self._verdict = (
            rd('screen_knn.csv'), rd('screen_replay.csv'), rd('screen_replay_groups.csv'), rd('screen_verdict.csv'))
        self.npz_path = os.path.join(RESULTS, 'ImageNetC5K_masked_niqe.npz')

    # ------------------------------------------------------------------ data
    def data_table(self):
        f = np.load(self.npz_path)
        env = list(f['environments'])
        n_c, n_img, dim = f['full'].shape
        return pd.DataFrame({'corruptions': [n_c], 'images per corruption': [f'{n_img:,}'],
                             'images': [f'{n_c * n_img:,}'], 'descriptor dims': [dim],
                             'variants': [len([k for k in f.files if k != 'environments'])]}), env

    def variants(self):
        k = self._knn.set_index('variant')
        n = 75_000
        return pd.DataFrame({'role': pd.Series(ROLE), 'kept share of crop': pd.Series(KEPT).map('{:.0%}'.format),
                             'images with a NaN vector': [f"{int(k.at[v, 'NaN vectors'])} of {n:,}" for v in ROLE]},
                            index=list(ROLE))

    # ------------------------------------------------------------------ S1 / S2
    def knn(self):
        k = self._knn.set_index('variant').drop(columns='NaN vectors')
        k.insert(0, 'kept', pd.Series(KEPT).map('{:.0%}'.format))
        n_pairs = 75_000 * 10
        k['same-photo neighbours (of 750,000)'] = (k['10-NN same photo (leakage) %'] / 100 * n_pairs).round().astype(int)
        return k.round(2).loc[['full'] + [v for p in PAIRS for v in p]]

    def plot_knn(self):
        k = self._knn.set_index('variant')
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
        for ax, col, title in [(axes[0], '10-NN same corruption %', 'S2: same corruption among 10-NN (higher = better)'),
                               (axes[1], '10-NN same photo (leakage) %', 'S1: same photo, other corruption (content leak)')]:
            for v in ['full', *[x for p in PAIRS for x in p]]:
                ax.scatter(KEPT[v] * 100, k.at[v, col], color=COLORS[v], s=55, zorder=3,
                           marker='s' if v.startswith('rand') else 'o', label=v)
            for real, ctrl in PAIRS:
                ax.plot([KEPT[real] * 100] * 2, [k.at[real, col], k.at[ctrl, col]], color=MUTED, lw=1, zorder=2)
            ax.set_xlabel('pixels kept (% of the 192 × 192 crop)', fontsize=8)
            ax.set_title(title, fontsize=9)
            _style(ax, 'both')
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, fontsize=7.5, ncol=9, frameon=False, loc='lower center')
        fig.suptitle('Corruption identification falls with the number of kept pixels, for real masks and '
                     'random-position controls alike (circles = real mask, squares = control)', fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        return fig

    # ------------------------------------------------------------------ S3 replay
    def replay(self):
        return self._rep.set_index(['descriptor', 'lambda']).round(2)

    def verdict(self):
        v = self._verdict.set_index('variant')
        v.insert(0, 'control', pd.Series(CONTROL))
        return v.round(2)

    def plot_replay(self):
        g = self._groups
        col = 'same-corruption top8 %'
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
        full = g[g.descriptor == 'full'].groupby('lambda')[col].agg(['mean', 'min', 'max'])
        for ax, (real, ctrl) in zip(axes, PAIRS):
            for v, ls in [('full', '-'), (real, '-'), (ctrl, '--')]:
                d = full if v == 'full' else g[g.descriptor == v].groupby('lambda')[col].agg(['mean', 'min', 'max'])
                ax.plot(d.index, d['mean'], ls, color=COLORS[v], marker='o', ms=4, label=v)
                ax.fill_between(d.index, d['min'], d['max'], color=COLORS[v], alpha=0.12, lw=0)
            ax.set_xscale('symlog', linthresh=0.03)
            ax.set_xticks([0, 0.03, 0.1, 0.3], ['0', '0.03', '0.1', '0.3'])
            ax.set_xlabel('λ', fontsize=8)
            ax.set_title(f'{real} (kept {KEPT[real]:.0%})', fontsize=9)
            ax.legend(fontsize=7, frameon=False, loc='lower right')
            _style(ax, 'both')
        axes[0].set_ylabel('top-8 same-corruption share %', fontsize=8)
        fig.suptitle('S3 replay: no mask beats the full image by more than the 3-group noise (band = min–max over groups)',
                     fontsize=10)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ descriptive: is a masked vector the same signal?
    def agreement_with_full(self):
        """Per variant: Pearson r with the full-image vector, per dimension over all 75,000 images (median and 10th pct).
        Descriptive (no labels, no model). If masking only adds fitting noise, r should depend on the kept pixel count
        and be about the same for a real mask and its random-position control."""
        f = np.load(self.npz_path)
        full = f['full'].reshape(-1, f['full'].shape[-1]).astype(np.float64)
        rows = []
        for v in ROLE:
            if v == 'full':
                continue
            x = f[v].reshape(-1, full.shape[1]).astype(np.float64)
            ok = ~np.isnan(x).any(1)
            a, b = x[ok] - x[ok].mean(0), full[ok] - full[ok].mean(0)
            r = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
            rows.append({'variant': v, 'role': ROLE[v], 'kept': f'{KEPT[v]:.0%}', 'median r over 36 dims': np.median(r),
                         '10th percentile r': np.percentile(r, 10), 'images used': f'{ok.sum():,} of {len(x):,}'})
        return pd.DataFrame(rows).set_index('variant').round(3)

    # ------------------------------------------------------------------ masks
    @staticmethod
    def plot_masks():
        import torch
        from masked_iqa import CROP, VIEW, make_masks
        masks = make_masks()
        order = ['full', 'centre96', 'ring96', 'randbox96', 'randring96', 'centre136', 'ring136', 'randbox136', 'randring136']
        fig, axes = plt.subplots(1, len(order), figsize=(14, 1.9))
        for ax, name in zip(axes, order):
            m = masks[name](1, torch.device('cpu'))[0].numpy()
            ax.imshow(m, cmap='Greys_r', vmin=0, vmax=1)
            ax.add_patch(plt.Rectangle((-0.5, -0.5), CROP, CROP, fill=False, ec=RED, lw=1))
            ax.set_title(f'{name}\n{KEPT[name]:.0%} kept', fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'Keep-masks on the {VIEW} × {VIEW} view (white = kept; red = the {CROP} × {CROP} region NIQE blocks '
                     'cover); random masks move per image', fontsize=9)
        fig.tight_layout()
        return fig
