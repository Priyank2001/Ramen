"""
Tables and figures for 01_filing_mechanism.ipynb, read from the finished outputs only (nothing is re-run).

    from report import FilingReport
    r = FilingReport()                 # reads tables/*.csv, results/DomainNet_s0_label_value_pull.pkl, logs/smoke_*.log
    r.data_table()                     # images, zero-shot right / wrong per dataset (counts and %)
    r.smoke_checks()                   # the "hide none" == reference checks, parsed from logs/smoke_*.log
    r.e1_pull_table(); r.e1_net_quintiles()
    r.e2_table(); r.e2_split(); r.e3_table()
    fig = r.plot_e2_gap(); fig = r.plot_domains(); fig = r.plot_e3_quickdraw()

Accuracy columns are domain-averaged, as in the README. Image counts are pooled over the whole stream
(correct % x n from tables/e2_split.csv / e3_split.csv), so "images vs Ramen" is exact and in-stream.
"""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES, RESULTS, LOGS = (os.path.join(HERE, d) for d in ('tables', 'results', 'logs'))
FLOOR = {'DomainNet': 0.11, 'ImageNetC5K': 0.53, 'EuroSAT': 1.51}  # 2 x Ramen range over seeds 0-4 (analysis_e2.py)
DATASETS = list(FLOOR)
CLASSES = {'DomainNet': 345, 'ImageNetC5K': 1000, 'EuroSAT': 10}

# palette copied from new_experiments/ramen_analysis.py (not imported, to avoid loading torch)
TEXT_2, MUTED, GRID, NEUTRAL = '#52514e', '#8a8984', '#e4e3df', '#f0efec'
BLUE, ORANGE, AQUA, RED, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#e34948', '#eda100'

SHORT = {  # long run names in the tables -> short labels used in the notebook
    'Ramen': 'Ramen', 'true-label oracle': 'oracle',
    'A: oracle, hide same-zs (zs-wrong)': 'A', 'B: oracle, hide random (zs-wrong)': 'B',
    'C: oracle, hide same-zs (all)': 'C', 'D: Ramen, hide same-zs (all)': 'D',
    'A: hide same zs class (m=1)': 'A', 'B: random, matched to A': 'B',
    'top-3 zs classes': 'top-3', 'random, matched to top-3': 'rand-3',
    'top-10 zs classes': 'top-10', 'random, matched to top-10': 'rand-10',
}
COLORS = {'oracle': MUTED, 'A': BLUE, 'B': '#9fc3ee', 'C': ORANGE, 'D': AQUA,
          'top-3': YELLOW, 'rand-3': '#f3d27f', 'top-10': RED, 'rand-10': '#f0a3a2'}


def _style(ax, grid='x'):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def fmt_count(n, N):
    return f'{int(round(n)):,} of {int(N):,} ({n / N:.1%})'


class FilingReport:
    """Reads the E1/E2/E3 outputs of this folder and turns them into notebook tables and figures."""

    def __init__(self):
        rd = lambda f: pd.read_csv(os.path.join(TABLES, f))  # noqa: E731
        self.e2, self.e2s, self.e2d = rd('e2_summary.csv'), rd('e2_split.csv'), rd('e2_domains_DomainNet.csv')
        self.e3, self.e3s, self.e3d = rd('e3_summary.csv'), rd('e3_split.csv'), rd('e3_domains_DomainNet.csv')
        for t in (self.e2, self.e2s, self.e3, self.e3s):
            t['short'] = t['run'].map(SHORT).fillna(t['run'])
        self.e1 = pd.read_pickle(os.path.join(RESULTS, 'DomainNet_s0_label_value_pull.pkl'))

    # ------------------------------------------------------------------ data
    def data_table(self):
        s = self.e2s[self.e2s.short == 'Ramen']
        rows = []
        for ds in DATASETS:
            d = s[s.dataset == ds].set_index('queries')
            n_w, n_r = int(d.at['zs wrong', 'n']), int(d.at['zs right', 'n'])
            N = n_w + n_r
            rows.append({'dataset': ds, 'classes': CLASSES[ds], 'images': f'{N:,}',
                         'zero-shot right': fmt_count(n_r, N), 'zero-shot wrong': fmt_count(n_w, N),
                         'floor (pts)': FLOOR[ds]})
        return pd.DataFrame(rows).set_index('dataset')

    def pooled_correct(self, split, ds, short):
        d = split[(split.dataset == ds) & (split.short == short)]
        return float((d['correct %'] / 100 * d['n']).sum()), int(d['n'].sum())

    # ------------------------------------------------------------------ sanity
    @staticmethod
    def smoke_checks():
        pat = re.compile(r'^(\w+) \| (.+?): ([\d,]+) of ([\d,]+) same \(([\d.]+)%\)')
        rows = []
        for f in sorted(glob.glob(os.path.join(LOGS, 'smoke_*.log'))):
            for line in open(f, errors='ignore').read().replace('\r', '\n').splitlines():
                m = pat.match(line.strip())
                if m:
                    rows.append({'log': os.path.basename(f), 'dataset': m[1], 'check': m[2],
                                 'same predictions': f'{m[3]} of {m[4]} ({m[5]}%)', 'pass': m[3] == m[4]})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ E1
    def e1_pull_table(self):
        """Mean weight share (%) on zero-shot-WRONG queries, by filing and source queue."""
        w = self.e1[~self.e1['zs right']].copy()
        # P_true from any queue but the true-class one = zs-class queue + the rest
        w['P_true not true-class queue'] = w['P_true from zs-class queue'] + w['P_true from other queues']
        # under zero-shot filing the query's own entry sits in its zs-class queue: take it out to compare other images
        own_in_zs = (w.filing == 'zero-shot filing') * w['self weight']
        w['P_wrong zs-class queue, other images'] = w['P_wrong from zs-class queue'] - own_in_zs
        cols = {'P_true': 'pull to true class, total',
                'P_true not true-class queue': '  ... from queues other than the true-class queue',
                'P_true from zs-class queue': '  ... of which from the zero-shot-class queue (L1 "lookup")',
                'P_wrong excl. self': 'pull to wrong zs class, other images only',
                'P_wrong zs-class queue, other images': '  ... of which from the zero-shot-class queue',
                'self weight': "query's own entry (entropy value, pushes to zs class)",
                'net': 'net = true − wrong (incl. own entry)'}
        t = (w.groupby('filing')[list(cols)].mean() * 100).T.rename(index=cols)
        acc = w.groupby('filing')['correct'].agg(['sum', 'count'])
        t.loc['correct on these queries (label-value run)'] = [
            f"{fmt_count(acc.at[f, 'sum'], acc.at[f, 'count'])}" for f in t.columns]
        return t[['zero-shot filing', 'true-label filing']]

    def e1_counts(self):
        q = self.e1.drop_duplicates('row')
        return len(q), int((~q['zs right']).sum())

    def e1_net_quintiles(self, filing='zero-shot filing'):
        w = self.e1[(~self.e1['zs right']) & (self.e1.filing == filing)].copy()
        w['net-pull quintile'] = pd.qcut(w['net'].rank(method='first'), 5,
                                         labels=['1 (most wrong)', '2', '3', '4', '5 (most true)'])
        g = w.groupby('net-pull quintile', observed=True).agg(n=('correct', 'size'), correct=('correct', 'sum'),
                                                               mean_net=('net', 'mean'))
        g['correct (label-value run)'] = [fmt_count(c, n) for c, n in zip(g.correct, g.n)]
        g['mean net pull %'] = (g.mean_net * 100).round(2)
        return g[['mean net pull %', 'correct (label-value run)']]

    # ------------------------------------------------------------------ E2 / E3
    def _result_table(self, summary, split, runs):
        rows = []
        for ds in summary.dataset.unique():
            s = summary[summary.dataset == ds].set_index('short')
            ramen, oracle = s.at['Ramen', 'acc'], s.at['oracle', 'acc']
            c_ramen, N = self.pooled_correct(split, ds, 'Ramen')
            for r in runs:
                if r not in s.index:
                    continue
                c, _ = self.pooled_correct(split, ds, r)
                acc = s.at[r, 'acc']
                rows.append({'dataset': ds, 'run': r, 'acc %': acc, 'vs Ramen (pts)': acc - ramen,
                             'vs Ramen (images)': int(round(c - c_ramen)),
                             'correct images': f'{int(round(c)):,} of {N:,}',
                             'oracle loss recovered %': 100 * (acc - oracle) / (ramen - oracle),
                             'floor': FLOOR[ds]})
        return pd.DataFrame(rows).set_index(['dataset', 'run'])

    def e2_table(self):
        return self._result_table(self.e2, self.e2s, ['Ramen', 'oracle', 'A', 'B', 'C', 'D'])

    def e2_contrast(self):
        c = self.e2[self.e2.run == 'A - B (causal contrast)'].set_index('dataset')
        return pd.DataFrame({'A − B (pts)': c['acc'], '95% CI low': c['vs oracle CI low'],
                             '95% CI high': c['vs oracle CI high'], 'floor': pd.Series(FLOOR)}).round(2)

    def split_table(self, split, runs):
        rows = []
        for (ds, r), d in split[split.short.isin(runs)].groupby(['dataset', 'short'], sort=False):
            d = d.set_index('queries')
            n = int(d.at['zs wrong', 'n'])
            rows.append({'dataset': ds, 'run': r,
                         'zs-wrong queries correct': fmt_count(d.at['zs wrong', 'correct %'] / 100 * n, n),
                         'zs-wrong keep the zs prediction %': round(d.at['zs wrong', 'kept zero-shot %'], 1),
                         'zs-right queries correct %': round(d.at['zs right', 'correct %'], 2)})
        return pd.DataFrame(rows).set_index(['dataset', 'run'])

    def e3_table(self):
        t = self._result_table(self.e3, self.e3s, ['Ramen', 'oracle', 'A', 'B', 'top-3', 'rand-3', 'top-10', 'rand-10'])
        s = self.e3.set_index(['dataset', 'short'])
        t['hidden per zs-wrong query'] = [s.at[i, 'hidden per zs-wrong query'] for i in t.index]
        t['hidden that were zs-predicted as the true class %'] = [
            s.at[i, 'hidden entries zs-predicted as true class %'] for i in t.index]
        return t

    def domains(self):
        e2 = self.e2d.set_index('domain').rename(columns=SHORT)
        e3 = self.e3d.set_index('domain').rename(columns=SHORT)
        return pd.concat([e2[['Ramen', 'oracle', 'A', 'B', 'C', 'D']], e3[['top-3', 'rand-3', 'top-10', 'rand-10']]],
                         axis=1)

    # ------------------------------------------------------------------ figures
    def plot_e2_gap(self):
        """Accuracy minus Ramen per run and dataset; shaded band = ± floor."""
        t = self.e2_table().reset_index()
        runs = ['oracle', 'A', 'B', 'C', 'D']
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.0), sharey=True)
        for ax, ds in zip(axes, DATASETS):
            d = t[t.dataset == ds].set_index('run').loc[runs]
            ax.axvspan(-FLOOR[ds], FLOOR[ds], color=NEUTRAL, zorder=0)
            ax.axvline(0, color=MUTED, lw=0.8)
            y = np.arange(len(runs))[::-1]
            ax.scatter(d['vs Ramen (pts)'], y, c=[COLORS[r] for r in runs], s=55, zorder=3)
            for yi, (_, row) in zip(y, d.iterrows()):
                ax.annotate(f"{row['vs Ramen (pts)']:+.2f} ({row['vs Ramen (images)']:+,})",
                            (row['vs Ramen (pts)'], yi), xytext=(0, 7), textcoords='offset points',
                            ha='center', fontsize=7, color=TEXT_2)
            ax.set_yticks(y, runs)
            lo, hi = d['vs Ramen (pts)'].min(), d['vs Ramen (pts)'].max()
            pad = 0.25 * (hi - lo) + 0.1
            ax.set_xlim(min(lo, -FLOOR[ds]) - pad, max(hi, FLOOR[ds]) + pad)
            ax.set_ylim(-0.6, len(runs) - 0.2)
            ax.set_title(f'{ds} (floor ±{FLOOR[ds]})', fontsize=9)
            ax.set_xlabel('accuracy − Ramen (pts; images pooled)', fontsize=8)
            _style(ax)
        fig.suptitle('Hiding same-zero-shot-class entries (A) recovers part of the oracle loss; '
                     'random hiding (B) recovers none', fontsize=10)
        fig.tight_layout()
        return fig

    def plot_domains(self):
        """DomainNet per-domain accuracy minus Ramen: heatmap."""
        d = self.domains()
        delta = d.drop(columns='Ramen').sub(d['Ramen'], axis=0)
        fig, ax = plt.subplots(figsize=(10, 3.2))
        lim = np.abs(delta.values).max()
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        cmap = LinearSegmentedColormap.from_list('rb', [RED, NEUTRAL, BLUE])
        im = ax.imshow(delta.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
        for i in range(delta.shape[0]):
            for j in range(delta.shape[1]):
                ax.text(j, i, f'{delta.values[i, j]:+.2f}', ha='center', va='center', fontsize=7.5)
        ax.set_xticks(range(delta.shape[1]), delta.columns, fontsize=8)
        ax.set_yticks(range(delta.shape[0]), delta.index, fontsize=8)
        ax.set_title('DomainNet: only quickdraw stays far below Ramen once same-zs entries are hidden '
                     '(accuracy − Ramen, pts)', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.025)
        fig.tight_layout()
        return fig

    def plot_e3_quickdraw(self):
        """Quickdraw accuracy: Ramen, oracle, and the hiding runs, as a dot strip."""
        q = self.domains().loc['quickdraw']
        order = ['oracle', 'B', 'rand-3', 'rand-10', 'A', 'top-3', 'top-10', 'Ramen']
        fig, ax = plt.subplots(figsize=(9, 2.6))
        y = np.arange(len(order))[::-1]
        ax.axvline(q['Ramen'], color=BLUE, lw=1, ls='--')
        ax.axvline(14.3, color=MUTED, lw=1, ls=':')
        ax.text(14.3, -0.45, ' P2 target 14.3', fontsize=7, color=TEXT_2)
        ax.scatter(q[order], y, c=[COLORS.get(r, BLUE) for r in order], s=50, zorder=3)
        for yi, r in zip(y, order):
            ax.annotate(f'{q[r]:.2f}', (q[r], yi), xytext=(6, -3), textcoords='offset points', fontsize=7)
        ax.set_yticks(y, order, fontsize=8)
        ax.set_ylim(-0.8, len(order) - 0.4)
        ax.set_xlabel('quickdraw accuracy %', fontsize=8)
        ax.set_title(f"Quickdraw: widening the hidden set (top-3, top-10) closes little of the "
                     f"{q['Ramen'] - q['oracle']:.2f}-pt oracle gap", fontsize=10)
        _style(ax)
        fig.tight_layout()
        return fig
