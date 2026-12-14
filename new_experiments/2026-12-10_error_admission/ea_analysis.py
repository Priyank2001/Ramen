"""
Tables and verdicts over the cached error-admission runs (CPU, no side effects).

    from ea_analysis import ArmTable
    t = ArmTable('ImageNetC5K')          # loads every cached arm of seed 0
    t.summary()                          # one row per arm: accuracy, vs ramen32 / vs control (points and images), fixed/broken
    t.verdicts()                         # pre-registered P1/P2 calls
    t.cache_over_stream('wrong_only')    # per-batch cache size, purity, skipped
    t.voronoi()                          # 1-NN (Voronoi-cell) accuracy of the cache vs zero-shot, warm images only

Accuracy is domain-averaged (mean of per-domain accuracies) unless a column says otherwise.
"""
import os

import numpy as np
import pandas as pd

from ea_configs import ARMS, DATASETS, ORACLE_ARMS
from ea_experiment import EAExperiment

CONTROL = {'wrong_only': 'random_skip', 'wrong_only_self': 'random_skip_self'}


def domain_acc(df, pred):
    return 100 * pd.Series(pred == df['label'].to_numpy()).groupby(df['domain_idx'].to_numpy()).mean().mean()


class ArmTable:
    def __init__(self, dataset, seed=0, **kw):  # kw: n_per_domain=200, results_dir=... for the smoke runs
        self.dataset, self.floor = dataset, DATASETS[dataset]['floor']
        self.e = EAExperiment(dataset, seed=seed, **kw)
        self.runs = {a: self.e.load(a) for a in ARMS if self.e.is_cached(a)}
        base_df, base_log, _ = self.runs['ramen32']
        self.y = base_df['label'].to_numpy()
        self.zs = base_log['zs_pred']
        self.base_pred = base_df['pred'].to_numpy()
        self.df0 = base_df

    def acc(self, arm):
        return domain_acc(self.df0, self.runs[arm][0]['pred'].to_numpy())

    def summary(self):
        n = len(self.y)
        zs_ok = self.zs == self.y
        rows = []
        for arm, (df, log, st) in self.runs.items():
            pred = df['pred'].to_numpy()
            ok = pred == self.y
            ctrl = CONTROL.get(arm)
            rows.append({
                'arm': arm, 'oracle': arm in ORACLE_ARMS,
                'correct': int(ok.sum()), 'acc': self.acc(arm),
                'vs_ramen32': self.acc(arm) - self.acc('ramen32'),
                'vs_ramen32_img': int(ok.sum() - (self.base_pred == self.y).sum()),
                'vs_control': self.acc(arm) - self.acc(ctrl) if ctrl in self.runs else np.nan,
                'fixed_vs_zs': int((ok & ~zs_ok).sum()), 'broken_vs_zs': int((~ok & zs_ok).sum()),
                'same_as_ramen32': float((pred == self.base_pred).mean()),
                'warm': int(log['warm'].sum()), 'skipped': int((~log['admitted']).sum()),
                'final_cache': int(st['cache_size'].iloc[-1]),
                'final_purity': float(st['cache_pure'].iloc[-1] / max(st['cache_size'].iloc[-1], 1)),
                'n': n,
            })
        return pd.DataFrame(rows).set_index('arm')

    def verdicts(self):
        s = self.summary()
        out = {}
        for arm in ORACLE_ARMS:
            if arm not in s.index:
                continue
            d, dc = s.at[arm, 'vs_ramen32'], s.at[arm, 'vs_control']
            if d > self.floor and dc > self.floor:
                v = 'works'
            elif d < -self.floor:
                v = 'hurts'
            else:
                v = 'null'
            out[arm] = {'vs_ramen32': d, 'vs_control': dc, 'floor': self.floor, 'verdict': v}
        return pd.DataFrame(out).T

    def cache_over_stream(self, arm):
        st = self.runs[arm][2].copy()
        st['purity'] = st['cache_pure'] / st['cache_size'].clip(lower=1)
        st['images'] = (st['batch'] + 1) * 100
        st['skipped_cum'] = (st['n_warm'] - st['n_admitted']).clip(lower=0).cumsum()
        return st

    def voronoi(self):
        """For warm images (the gate applied), the cache's 1-NN prediction (class of the Voronoi cell) vs zero-shot."""
        rows = []
        for arm, (df, log, _) in self.runs.items():
            w = log['warm'] if log['warm'].any() else np.ones(len(self.y), bool)
            vc, vl = log['vor_class'][w], log['vor_label'][w]
            y, zs = self.y[w], self.zs[w]
            rows.append({'arm': arm, 'images': int(w.sum()),
                         'zs_acc': 100 * float((zs == y).mean()),
                         'cell_class_acc': 100 * float((vc == y).mean()),     # 1-NN prediction of the cache
                         'cell_entry_same_true': 100 * float((vl == y).mean()),  # nearest entry is a true-class image
                         'cell_agrees_zs': 100 * float((vc == zs).mean())})
        return pd.DataFrame(rows).set_index('arm')


def all_summaries(datasets=tuple(DATASETS)):
    out = {}
    for ds in datasets:
        e = EAExperiment(ds)
        if all(e.is_cached(a) for a in ARMS):
            out[ds] = ArmTable(ds)
    return out


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    for ds, t in all_summaries().items():
        print(f'\n=== {ds} (floor {t.floor}) ===')
        print(t.summary().round(3).to_string())
        print(t.verdicts().to_string())
        print(t.voronoi().round(2).to_string())
