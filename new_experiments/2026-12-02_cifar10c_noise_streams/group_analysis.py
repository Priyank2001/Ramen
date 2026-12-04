"""
Tables for the corruption-group stream runs (noise, blur, weather, digital). No GPU; reads cached per-sample results.

    python group_analysis.py                 # prints tables, writes results/groups_*.csv
    from group_analysis import GroupResults
    gr = GroupResults('blur'); gr.table; gr.paired('seq_fwd', 'independent'); gr.load('mixed', 0)

The noise group reads the runs of run_noise_streams.py (its own run names); the other groups read run_group_streams.py.
mixed_15 is the paper protocol (one 15-corruption stream, cached harness run), read out per group.
"""
import os

import numpy as np
import pandas as pd

from run_group_streams import GROUPS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
PREFIX = 'CIFAR10C_clip_vitbase32'
SEEDS = range(5)
MAIN = ['independent', 'seq_fwd', 'seq_rev', 'mixed', 'mixed_15']
SHORT = {'gaussian_noise': 'gauss', 'shot_noise': 'shot', 'impulse_noise': 'impulse', 'defocus_blur': 'defocus',
         'glass_blur': 'glass', 'motion_blur': 'motion', 'zoom_blur': 'zoom', 'snow': 'snow', 'frost': 'frost',
         'fog': 'fog', 'brightness': 'bright', 'contrast': 'contrast', 'elastic_transform': 'elastic',
         'pixelate': 'pixelate', 'jpeg_compression': 'jpeg'}
_NOISE_FILES = {'independent': ('single_noise', 'independent'), 'seq_fwd': ('sequential_noiseGSI', 'seq_GSI'),
                'seq_rev': ('sequential_noiseISG', 'seq_ISG'), 'mixed': ('mixed_noise', 'mixed_noise'),
                'mixed_fp32': ('mixed_noise', 'mixed_noise_fp32')}
_GROUP_TOKEN = {'independent': 'single_{g}', 'seq_fwd': 'sequential_{g}FWD', 'seq_rev': 'sequential_{g}REV',
                'mixed': 'mixed_{g}', 'mixed_fp32': 'mixed_{g}'}


def cache_path(group, protocol, seed):
    """Per-sample result file of one run (None for NoAdapt / mixed_15, which come from the 15-corruption harness)."""
    if protocol in ('mixed_15', 'NoAdapt'):
        mode, name = 'mixed', 'Ramen' if protocol == 'mixed_15' else 'NoAdapt'
    elif group == 'noise':
        mode, name = _NOISE_FILES[protocol]
    else:
        mode, name = _GROUP_TOKEN[protocol].format(g=group), f'{group}_{protocol}'
    return os.path.join(RES, f'{PREFIX}_{mode}_nall_bs100_s{seed}_{name}.pkl')


def floor(values):
    v = pd.Series(values).dropna()
    return 2 * (v.max() - v.min()) if len(v) == 5 else np.nan


class GroupResults:
    """All protocols of one corruption group: per-seed accuracy table, paired differences, fixed/broken counts."""

    def __init__(self, group):
        self.group, self.corruptions = group, list(GROUPS[group])
        self._cache = {}
        self.table = self._table()

    def load(self, protocol, seed):
        """Rows of this group's corruptions only, indexed by (domain, sample_idx)."""
        key = (protocol, seed)
        if key not in self._cache:
            d = pd.read_pickle(cache_path(self.group, protocol, seed))
            d = d[d.domain.isin(self.corruptions)].copy()
            d['domain'] = d.domain.astype(str)
            self._cache[key] = d.set_index(['domain', 'sample_idx']).sort_index()
        return self._cache[key]

    def _row(self, protocol, seed):
        d = self.load(protocol, seed)
        acc = (d.groupby(level='domain').correct.mean() * 100).reindex(self.corruptions)
        return {'protocol': protocol, 'seed': seed, **acc.to_dict(), 'group_avg': acc.mean()}

    def _table(self):
        rows = [self._row('NoAdapt', 0)]
        for p in MAIN + ['mixed_fp32']:
            for s in (SEEDS if p != 'mixed_fp32' else [0]):
                if os.path.exists(cache_path(self.group, p, s)):
                    rows.append(self._row(p, s))
        return pd.DataFrame(rows)

    def summary(self):
        cols = self.corruptions + ['group_avg']
        t = self.table[self.table.protocol.isin(['NoAdapt'] + MAIN)]
        s = t.groupby('protocol')[cols].agg(['mean', 'std']).round(2).reindex(['NoAdapt'] + MAIN)
        s[('floor', 'avg')] = [round(floor(self.table[self.table.protocol == p].group_avg), 2)
                               if p != 'NoAdapt' else np.nan for p in s.index]
        return s

    def fixed_broken(self, a, b, corruption):
        """Images per seed that a gets right and b wrong (fixed), and the reverse (broken)."""
        fx = br = 0
        for s in SEEDS:
            A, B = self.load(a, s).loc[corruption], self.load(b, s).loc[corruption].reindex(self.load(a, s).loc[corruption].index)
            fx += int((A.correct & ~B.correct).sum()); br += int((~A.correct & B.correct).sum())
        return fx / len(SEEDS), br / len(SEEDS)

    def paired(self, a, b):
        """a − b per seed for every corruption and the group average; floor = 2 × range of b over seeds."""
        A = self.table[self.table.protocol == a].set_index('seed')
        B = self.table[self.table.protocol == b].set_index('seed')
        seeds = A.index.intersection(B.index)
        rows = []
        for c in self.corruptions + ['group_avg']:
            d = A.loc[seeds, c] - B.loc[seeds, c]
            fx, br = self.fixed_broken(a, b, c) if c != 'group_avg' else (np.nan, np.nan)
            rows.append({'group': self.group, 'comparison': f'{a} − {b}', 'column': c,
                         'position_fwd': self.corruptions.index(c) + 1 if c != 'group_avg' else np.nan,
                         'mean': d.mean(), 'sd': d.std(ddof=1), 'n_positive': int((d > 0).sum()),
                         'floor': floor(B[c]), 'fixed/seed': fx, 'broken/seed': br, 'net/seed': fx - br})
        out = pd.DataFrame(rows)
        out['real'] = out['mean'].abs() > out['floor']
        return out


COMPARISONS = [('seq_fwd', 'independent'), ('seq_rev', 'independent'), ('mixed', 'independent'),
               ('mixed_15', 'independent'), ('mixed', 'mixed_15')]


def all_paired(groups=GROUPS):
    return pd.concat([GroupResults(g).paired(a, b) for g in groups for a, b in COMPARISONS], ignore_index=True)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    tabs = []
    for g in GROUPS:
        gr = GroupResults(g)
        print(f'\n=== {g}'); print(gr.summary().to_string())
        tabs.append(gr.table.assign(group=g))
    pd.concat(tabs).to_csv(os.path.join(HERE, 'results', 'groups_per_seed.csv'), index=False)
    pr = all_paired().round(2)
    pr.to_csv(os.path.join(HERE, 'results', 'groups_paired.csv'), index=False)
    print(pr.to_string())
