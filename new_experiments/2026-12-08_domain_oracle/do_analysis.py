"""
Tables over the cached oracle runs (no GPU, no side effects).

    from do_analysis import OracleReport
    r = OracleReport('ImageNetC5K', seed=0)
    r.main_table()        # one row per run: accuracy, vs Ramen (points, images), fixed / broken, queues used
    r.tests()             # pre-registered D1 / D2 verdicts
    r.per_domain()        # accuracy per corruption, every run
    r.nearest_domain()    # how often Ramen's per-queue nearest entry already has the query's corruption
"""
import numpy as np
import pandas as pd

from do_configs import FLOOR, TESTS
from do_experiment import DomainOracleExperiment

ORDER = ['NoAdapt', 'Ramen', 'dom_off', 'dom_retrieve', 'rand_retrieve', 'dom_weight', 'size_weight', 'rand_weight',
         'dist_keep', 'beta2.5', 'beta5', 'beta10', 'beta20']
WHAT = {'NoAdapt': 'zero-shot CLIP', 'Ramen': 'Ramen, re-run in this env (baseline)',
        'dom_off': 'oracle code, mask off (must equal Ramen)',
        'dom_retrieve': 'ORACLE: nearest SAME-corruption entry per queue',
        'rand_retrieve': 'control: same, random pseudo-corruptions',
        'dom_weight': 'ORACLE: Ramen\'s nearest entry, kept only if same corruption',
        'size_weight': 'control: Ramen\'s nearest entry, kept at random (size-matched)',
        'rand_weight': 'control: same as dom_weight, random pseudo-corruptions',
        'dist_keep': 'label-free: Ramen\'s entry, kept for the 31.3% NEAREST queues',
        'beta2.5': 'Ramen, beta = 2.5', 'beta5': 'Ramen, beta = 5', 'beta10': 'Ramen, beta = 10',
        'beta20': 'Ramen, beta = 20'}


def fmt(n, N):
    return f'{int(n):,} of {int(N):,} ({n / N:.1%})'


class OracleReport:

    def __init__(self, dataset='ImageNetC5K', seed=0, smoke=False):
        self.e = DomainOracleExperiment(dataset, seed=seed, smoke=smoke)
        self.dataset = dataset
        self.floor = FLOOR[dataset]
        self.runs = [n for n in ORDER if self.e.is_cached(n)]
        self.res = {n: self.e.results(n) for n in self.runs}

    def acc(self, name):
        return self.res[name].groupby('domain', observed=True).correct.mean().mean() * 100

    def main_table(self):
        base, zs = self.res['Ramen'], self.res.get('NoAdapt')
        rows = []
        for n in self.runs:
            r = self.res[n]
            row = {'run': n, 'what': WHAT[n], 'correct': f'{int(r.correct.sum()):,}', 'acc %': self.acc(n),
                   'vs Ramen (pts)': self.acc(n) - self.acc('Ramen'),
                   'vs Ramen (images)': int(r.correct.sum() - base.correct.sum()),
                   'same pred as Ramen': (r.pred.values == base.pred.values).mean() * 100}
            if zs is not None:
                row['fixed vs zero-shot'] = int((~zs.correct.values & r.correct.values).sum())
                row['broken vs zero-shot'] = int((zs.correct.values & ~r.correct.values).sum())
            if n.startswith(('dom_', 'rand_', 'size_', 'dist_', 'beta')):
                log = self.e.domain_log(n)
                row['queues used (mean)'] = log.n_used.mean()
                row['queues non-empty (mean)'] = log.n_nonempty.mean()
                row['no support (images)'] = int((log.n_used == 0).sum())
            rows.append(row)
        return pd.DataFrame(rows)

    def tests(self):
        out = {}
        for test, (oracle, control) in TESTS.items():
            if oracle not in self.res or control not in self.res:
                continue
            g_base = self.acc(oracle) - self.acc('Ramen')
            g_ctrl = self.acc(oracle) - self.acc(control)
            out[test] = {'oracle': oracle, 'control': control, 'vs Ramen': g_base, 'vs control': g_ctrl,
                         'floor': self.floor, 'pass': bool(g_base > self.floor and g_ctrl > self.floor)}
        if 'dist_keep' in self.res and 'size_weight' in self.res:
            g_base = self.acc('dist_keep') - self.acc('Ramen')
            g_ctrl = self.acc('dist_keep') - self.acc('size_weight')
            out['B2'] = {'oracle': 'dist_keep', 'control': 'size_weight', 'vs Ramen': g_base, 'vs control': g_ctrl,
                         'floor': self.floor, 'pass': bool(g_base > self.floor and g_ctrl > self.floor)}
        betas = [n for n in self.res if n.startswith('beta')]
        if betas:
            best = max(betas, key=self.acc)
            g = self.acc(best) - self.acc('Ramen')
            out['B1'] = {'oracle': best, 'control': 'Ramen', 'vs Ramen': g, 'vs control': g, 'floor': self.floor,
                         'pass': bool(g > self.floor)}
        return pd.DataFrame(out).T

    def per_domain(self):
        t = pd.DataFrame({n: self.res[n].groupby('domain', observed=True).correct.mean() * 100 for n in self.runs})
        t['n'] = self.res['Ramen'].groupby('domain', observed=True).size()
        return t

    def nearest_domain(self, name='dom_retrieve'):
        """Ramen's memory (identical in every run): share of non-empty queues whose nearest entry shares the
        query's TRUE corruption, per image, against the share of same-corruption entries in the stream (1/15)."""
        log = self.e.domain_log(name)
        share = log.nn_true_same / log.n_nonempty.clip(lower=1)
        by_dom = share.groupby(log.domain, observed=True).mean()
        return float(share.mean()), by_dom

    def flips_vs_ramen(self, name):
        base = self.res['Ramen'].correct.values
        r = self.res[name].correct.values
        return int((~base & r).sum()), int((base & ~r).sum())
