"""
Tables and figures for 01_hubness.ipynb, read from the finished outputs only (tables/, logs/sanity.log; nothing re-run).

    from report import HubnessReport
    r = HubnessReport()
    r.data_table(); r.sanity(); r.tuning(); r.zero_shot_summary(); r.ramen_level(); r.profile(); r.hub_vs_frequency()
    fig = r.plot_tuning(); fig = r.plot_zero_shot(); fig = r.plot_ramen_level(); fig = r.plot_hub_share()

Accuracy is domain-averaged (stack.domain_acc); fixed / broken / changed are image counts pooled over the stream,
against zero-shot (zero-shot level) or against the replayed Ramen predictions (Ramen level).
"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES, LOGS = os.path.join(HERE, 'tables'), os.path.join(HERE, 'logs')
DATASETS = ['ImageNetC5K', 'DomainNet', 'ImageNetVariants', 'CIFAR10C', 'CIFAR100C', 'EuroSAT']
FLOOR = {'ImageNetC5K': 0.53, 'DomainNet': 0.11, 'ImageNetVariants': 0.48, 'CIFAR10C': 0.31, 'CIFAR100C': 0.21,
         'EuroSAT': 1.51}  # 2 x Ramen range over seeds 0-4
CLASSES = {'ImageNetC5K': 1000, 'DomainNet': 345, 'ImageNetVariants': 1000, 'CIFAR10C': 10, 'CIFAR100C': 100,
           'EuroSAT': 10}
METHODS = ['csls', 'permuted csls', 'inverted softmax', 'centring']
REFS = ['pc lambda 1', 'pc lambda 2']

TEXT_2, MUTED, GRID, NEUTRAL = '#52514e', '#8a8984', '#e4e3df', '#f0efec'
BLUE, ORANGE, AQUA, RED, YELLOW, PINK = '#2a78d6', '#eb6834', '#1baf7a', '#e34948', '#eda100', '#e87ba4'
COLORS = {'csls': BLUE, 'permuted csls': MUTED, 'inverted softmax': ORANGE, 'centring': AQUA,
          'pc lambda 1': YELLOW, 'pc lambda 2': PINK, 'zero-shot': '#0b0b0b'}


def _style(ax, grid='x'):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=8)


class HubnessReport:
    """Reads this folder's tables and turns them into notebook tables and figures."""

    def __init__(self):
        rd = lambda f: pd.read_csv(os.path.join(TABLES, f))  # noqa: E731
        self.zs_runs, self.zs_summary = rd('zero_shot_runs.csv'), rd('zero_shot_summary.csv')
        self.ramen, self.tune = rd('ramen_runs.csv'), rd('tuning.csv')
        self.pc, self.prof, self.hubfreq = rd('posthoc_pc.csv'), rd('posthoc_profile.csv'), rd('posthoc_hub_vs_frequency.csv')
        with open(os.path.join(TABLES, 'frozen.json')) as f:
            self.frozen = json.load(f)

    # ------------------------------------------------------------------ data / sanity
    def data_table(self):
        z = self.zs_runs[(self.zs_runs.seed == 0) & (self.zs_runs.method == 'zero-shot')].set_index('dataset')
        ram = self.ramen[self.ramen.method == 'Ramen (replayed)'].set_index('dataset')
        rows = []
        for ds in DATASETS:
            rows.append({'dataset': ds, 'images': f"{int(z.at[ds, 'n']):,}", 'classes': CLASSES[ds],
                         'zero-shot acc %': round(z.at[ds, 'acc'], 2),
                         'Ramen acc % (seed 0)': round(ram.at[ds, 'acc'], 2) if ds in ram.index else '— (no saved features)',
                         'floor (pts)': FLOOR[ds]})
        return pd.DataFrame(rows).set_index('dataset')

    @staticmethod
    def sanity():
        pat = re.compile(r'^(\w+)\s+(zero-shot|ramen)\s+n=([\d,]+).*?== cached pred ([\d.]+)% \(([\d,]+) differ, '
                         r'largest top-2 gap ([\d.]+)\); zero-shot == CSLS\(b=0\) ([\d.]+)%')
        rows = []
        for line in open(os.path.join(LOGS, 'sanity.log')):
            m = pat.match(line.strip())
            if m:
                n, d = int(m[3].replace(',', '')), int(m[5].replace(',', ''))
                rows.append({'dataset': m[1], 'level': m[2], 'images': f'{n:,}',
                             'argmax z·W == cached prediction': f'{n - d:,} of {n:,} ({m[4]}%)',
                             'largest top-2 logit gap where they differ': float(m[6]),
                             'CSLS(β=0) == zero-shot %': float(m[7])})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ tuning
    def tuning(self):
        t = self.tune.copy()
        t['setting'] = np.where(t.family == 'csls', 'κ=' + t.kappa.astype('Int64').astype(str) + ', β=' + t.beta.astype(str),
                                'τ=' + t.tau.astype('Int64').astype(str))
        t['fixed / broken vs zero-shot'] = t.fixed.map('{:,}'.format) + ' / ' + t.broken.map('{:,}'.format)
        return t[['family', 'setting', 'acc', 'gain', 'fixed / broken vs zero-shot']].rename(
            columns={'acc': 'acc %', 'gain': 'gain (pts)'}).set_index(['family', 'setting'])

    def plot_tuning(self):
        c = self.tune[self.tune.family == 'csls'].pivot(index='kappa', columns='beta', values='gain')
        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        cmap = LinearSegmentedColormap.from_list('rb', [RED, NEUTRAL, BLUE])
        im = ax.imshow(c.values, cmap=cmap, norm=TwoSlopeNorm(0, c.values.min(), 1.0), aspect='auto')
        for i in range(c.shape[0]):
            for j in range(c.shape[1]):
                ax.text(j, i, f'{c.values[i, j]:+.2f}', ha='center', va='center', fontsize=8,
                        fontweight='bold' if (c.index[i], c.columns[j]) == (100, 0.5) else 'normal')
        ax.set_xticks(range(c.shape[1]), [f'β={b}' for b in c.columns], fontsize=8)
        ax.set_yticks(range(c.shape[0]), [f'κ={int(k)}' for k in c.index], fontsize=8)
        ax.set_title('CSLS tuning (ImageNet-C s0, gain over zero-shot):\nbest is at the grid corner κ=100, β=0.5',
                     fontsize=9)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ zero-shot level, seeds 0-4
    def pc_summary(self, level='zero-shot'):
        p = self.pc[self.pc.level == level]
        return p.groupby(['dataset', 'method']).gain.agg(['mean', 'std', lambda g: int((g > 0).sum()), 'size'])

    def zero_shot_summary(self):
        s = self.zs_summary.set_index(['dataset', 'method'])
        cells = {}
        for ds in DATASETS:
            row = {}
            for m in METHODS:
                g = s.loc[(ds, m)]
                mark = ' ✔' if g['above floor'] else ''
                star = '*' if ds == 'ImageNetC5K' and m in ('csls', 'inverted softmax') else ''
                row[m] = f"{g['gain mean']:+.2f}{star} ± {g['gain std']:.2f} ({int(g['seeds positive'])}/5){mark}"
            p = self.pc_summary()
            for m in REFS:
                g = p.loc[(ds, m)]
                row[m + ' (post-hoc ref)'] = f"{g['mean']:+.2f} ± {g['std']:.2f}"
            row['zero-shot acc %'] = round(s.loc[(ds, 'csls'), 'zero-shot acc'], 2)
            row['floor'] = FLOOR[ds]
            cells[ds] = row
        t = pd.DataFrame(cells).T
        n_above = self.zs_summary.groupby('method')['above floor'].sum()
        t.loc['datasets above floor'] = {m: f'{int(n_above[m])} / 6' for m in METHODS}
        return t.fillna('')

    def seed0_flips(self):
        z = self.zs_runs[(self.zs_runs.seed == 0) & (self.zs_runs.method != 'zero-shot')].copy()
        z['fixed'] = z.fixed.map('{:,}'.format)
        z['broken'] = z.broken.map('{:,}'.format)
        z['changed'] = [f'{c:,} of {n:,} ({c / n:.1%})' for c, n in zip(z.changed, z.n)]
        z['gain'] = z.gain.round(2)
        return z.set_index(['dataset', 'method'])[['gain', 'fixed', 'broken', 'changed']]

    def plot_zero_shot(self):
        """Mean gain over zero-shot (seeds 0-4), one panel per dataset, shaded band = ± floor."""
        s = self.zs_summary.set_index(['dataset', 'method'])
        p = self.pc_summary()
        order = METHODS + REFS
        fig, axes = plt.subplots(2, 3, figsize=(12, 5.2))
        for ax, ds in zip(axes.flat, DATASETS):
            vals = [s.loc[(ds, m), 'gain mean'] for m in METHODS] + [p.loc[(ds, m), 'mean'] for m in REFS]
            errs = [s.loc[(ds, m), 'gain std'] for m in METHODS] + [p.loc[(ds, m), 'std'] for m in REFS]
            y = np.arange(len(order))[::-1]
            ax.axvspan(-FLOOR[ds], FLOOR[ds], color=NEUTRAL, zorder=0)
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.errorbar(vals, y, xerr=errs, fmt='none', ecolor=MUTED, lw=1, zorder=2)
            ax.scatter(vals, y, c=[COLORS[m] for m in order], s=40, zorder=3,
                       marker='o', edgecolors=['none'] * 4 + ['#52514e'] * 2)
            for yi, v in zip(y, vals):
                ax.annotate(f'{v:+.2f}', (v, yi), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7,
                            color=TEXT_2)
            ax.set_yticks(y, [m.replace('pc lambda', 'pc λ=') + (' (ref)' if m in REFS else '') for m in order],
                          fontsize=7.5)
            ax.set_ylim(-0.7, len(order) - 0.2)
            ax.set_title(f'{ds} (zs {s.loc[(ds, "csls"), "zero-shot acc"]:.1f}%, floor ±{FLOOR[ds]})', fontsize=9)
            _style(ax)
        fig.supxlabel('gain over zero-shot (pts, mean ± std over seeds 0–4)', fontsize=8)
        fig.suptitle('Hubness corrections gain on the balanced 10/100-class sets and lose on DomainNet and R/A/Sketch; '
                     'pc λ=1 is as good or better on ImageNet-C / DomainNet', fontsize=10)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ Ramen level, seed 0
    def ramen_level(self):
        r = self.ramen.copy()
        r['method'] = r.method.str.replace('Ramen + ', '').str.replace(
            'pc (lambda 1, uniform target; reference)', 'pc λ=1 (ref)')
        ref = self.pc_summary('Ramen')
        rows = []
        for ds, g in r.groupby('dataset', sort=False):
            for _, row in g.iterrows():
                fb = '' if np.isnan(row.fixed) else f'{int(row.fixed):,} / {int(row.broken):,}'
                rows.append({'dataset': ds, 'method': row.method, 'acc %': round(row.acc, 2),
                             'gain over Ramen (pts)': round(row.gain, 2), 'fixed / broken vs Ramen': fb,
                             'floor': FLOOR[ds]})
            if (ds, 'pc lambda 2') in ref.index:
                rows.append({'dataset': ds, 'method': 'pc λ=2 (ref)', 'acc %': np.nan,
                             'gain over Ramen (pts)': round(ref.loc[(ds, 'pc lambda 2'), 'mean'], 2),
                             'fixed / broken vs Ramen': '', 'floor': FLOOR[ds]})
        return pd.DataFrame(rows).set_index(['dataset', 'method'])

    def plot_ramen_level(self):
        t = self.ramen_level().reset_index()
        t = t[t.method != 'Ramen (replayed)']
        order = ['csls', 'permuted csls', 'inverted softmax', 'centring', 'pc λ=1 (ref)', 'pc λ=2 (ref)']
        cmap = dict(zip(order, [COLORS[m] for m in METHODS + REFS]))
        dss = list(t.dataset.unique())
        fig, axes = plt.subplots(1, len(dss), figsize=(13, 2.9), sharey=True)
        for ax, ds in zip(axes, dss):
            d = t[t.dataset == ds].set_index('method').reindex(order)
            y = np.arange(len(order))[::-1]
            ax.axvspan(-FLOOR[ds], FLOOR[ds], color=NEUTRAL, zorder=0)
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.scatter(d['gain over Ramen (pts)'], y, c=[cmap[m] for m in order], s=40, zorder=3)
            for yi, v in zip(y, d['gain over Ramen (pts)']):
                ax.annotate(f'{v:+.2f}', (v, yi), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7)
            ax.set_yticks(y, order, fontsize=7.5)
            ax.set_ylim(-0.7, len(order) - 0.2)
            ax.set_title(f'{ds} (±{FLOOR[ds]})', fontsize=9)
            _style(ax)
        fig.supxlabel('gain over Ramen (pts), seed 0', fontsize=8)
        fig.suptitle('On Ramen\'s adapted features (seed 0) the split persists: every hubness correction loses on DomainNet, '
                     'the largest gains are on EuroSAT', fontsize=10)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ hubness itself
    def profile(self):
        p = self.prof.set_index(['dataset', 'method'])
        return p.rename(columns={'acc': 'acc %', 'skew N1': 'skew of predicted counts'}).round(3)

    def plot_hub_share(self, datasets=('ImageNetC5K', 'DomainNet', 'EuroSAT')):
        p = self.prof.set_index(['dataset', 'method'])
        order = ['zero-shot'] + METHODS
        fig, axes = plt.subplots(1, len(datasets), figsize=(12, 2.8), sharey=True)
        for ax, ds in zip(axes, datasets):
            v = [p.loc[(ds, m), 'share in zero-shot top-1% classes %'] for m in order]
            true = p.loc[(ds, 'zero-shot'), 'true share of those classes %']
            y = np.arange(len(order))[::-1]
            ax.barh(y, v, color=[COLORS[m] for m in order], height=0.6)
            ax.axvline(true, color=RED, lw=1.2, ls='--')
            ax.text(true, len(order) - 0.45, f' true share {true:.2f}%', fontsize=7, color=RED)
            for yi, vi in zip(y, v):
                ax.text(vi, yi, f' {vi:.1f}%', va='center', fontsize=7)
            k = max(1, {'ImageNetC5K': 1000, 'DomainNet': 345, 'EuroSAT': 10}[ds] // 100)
            ax.set_title(f'{ds}: {k} hub class{"es" if k > 1 else ""}', fontsize=9)
            ax.set_yticks(y, order, fontsize=8)
            ax.set_xlim(0, max(v) * 1.3)
            _style(ax)
        fig.supxlabel("share of predictions landing in zero-shot's 1% most-predicted classes (seed 0)", fontsize=8)
        fig.suptitle('Inverted softmax removes the hubs almost completely; CSLS only partly', fontsize=10)
        fig.tight_layout()
        return fig

    def hub_vs_frequency(self):
        return self.hubfreq.set_index('dataset').round(3)
