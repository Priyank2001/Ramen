"""Pure analysis of the same-step arms (CPU). Reuses the decomposition of 2026-12-10_wrong_alignment (read-only import).

Usage:
    from ss_analysis import ArmAnalysis
    a = ArmAnalysis('ImageNetC5K')            # results_dir='smoke' + n_per_domain=200 for the smoke run
    a.compute()                                # per-arm rank profile, class offset, Q2 read-outs (cached in results/)
    a.summary(); a.verdicts()                  # R0-R2 of the README
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-12-10_wrong_alignment'))
from wa_decompose import LogitDecomposition  # noqa: E402

from ss_experiment import ARMS, SameStepExperiment  # noqa: E402

FLOORS = {'ImageNetC5K': 0.54, 'DomainNet': 0.11, 'EuroSAT': 1.51}


def share(pi, pi_ramen):
    return (pi - 0.5) / (pi_ramen - 0.5)


def verdict(s):
    return 'mostly re-encoding' if s >= 0.75 else ('mostly retrieval' if s <= 0.25 else 'both')


class ArmAnalysis:
    def __init__(self, dataset, **exp_kw):
        self.dataset = dataset
        self.exp = SameStepExperiment(dataset, **exp_kw)
        self.cache = self.exp.prefix + '_analysis.pkl'

    def compute(self, force=False):
        if os.path.exists(self.cache) and not force:
            self.frame, self.profiles = pd.read_pickle(self.cache)
            return self
        frame, probs = self.exp.load()
        frame = frame.reset_index(drop=True)
        y, dom = frame['label'].to_numpy(), frame['domain_idx'].to_numpy()
        p0 = probs['p0']
        zs = np.concatenate([np.asarray(p0[lo:lo + 50_000]).argmax(1) for lo in range(0, len(frame), 50_000)])
        frame['zs_pred'] = zs
        self.profiles = {}
        for arm in ARMS:
            dec = LogitDecomposition(p0, probs[arm], y, dom)
            table, f, G = dec.rank_control_table()
            frame[f'{arm}_pred'] = np.concatenate(
                [np.asarray(probs[arm][lo:lo + 50_000]).argmax(1) for lo in range(0, len(frame), 50_000)])
            for col in ('pi_Q2', 'A_Q2', 'M_Q2', 'A_F', 'M_F'):
                frame[f'{arm}_{col}'] = table[col].to_numpy()
            counts = np.bincount(dom, minlength=f.shape[0])
            self.profiles[arm] = (f * counts[:, None]).sum(0) / counts.sum()
        self.frame = frame
        pd.to_pickle((frame, self.profiles), self.cache)
        return self

    def _acc(self, col):
        f = self.frame
        return 100 * (f[col] == f['label']).groupby(f['domain'], observed=True).mean().mean()

    def summary(self):
        f = self.frame
        w = f[f.zs_pred != f.label]
        zs_ok = f.zs_pred == f.label
        pi_r = w['ramen_pi_Q2'].median()
        rows = []
        for arm in ARMS:
            ok = f[f'{arm}_pred'] == f.label
            pi = w[f'{arm}_pi_Q2'].median()
            prof = self.profiles[arm]
            rows.append({'arm': arm, 'accuracy': self._acc(f'{arm}_pred'),
                         'vs Ramen': self._acc(f'{arm}_pred') - self._acc('ramen_pred'),
                         'fixed vs zero-shot': int((ok & ~zs_ok).sum()), 'broken vs zero-shot': int((~ok & zs_ok).sum()),
                         'median π(Q²) on W': pi, 'share s': share(pi, pi_r),
                         'mean M(Q²) on W': w[f'{arm}_M_Q2'].mean(), 'mean M(F) on W': w[f'{arm}_M_F'].mean(),
                         'top-1 bonus f(1)−f(2)': prof[0] - prof[1]})
        return pd.DataFrame(rows).set_index('arm')

    def verdicts(self):
        s = self.summary()['share s']
        r0 = s['random'] <= 0.25
        return {'R0 random s ≤ 0.25': (round(s['random'], 3), r0),
                'R1 batch_mean': (round(s['batch_mean'], 3), verdict(s['batch_mean']) if r0 else 'not interpreted'),
                'R2 shuffled': (round(s['shuffled'], 3), verdict(s['shuffled']) if r0 else 'not interpreted')}
