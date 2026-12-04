"""
Aggregate-direction sweep on one dataset and seed: run (or load) it, check it against Ramen, tabulate.

    from agg_experiment import AggregateSweepExperiment
    e = AggregateSweepExperiment('ImageNetC5K', seed=0)   # n_per_domain=200, results_dir=... for a smoke run
    e.run()                     # cached: loads; else one GPU pass predicts every arm
    e.sanity_check()            # run pred and arm 'ramen' == cached Ramen (100.00%); 'shared_-1' vs dir_centred
    e.table()                   # accuracy per arm vs Ramen, fixed/broken vs zero-shot, cos with ORACLE gradient
    e.source_cosines()          # how the label-free sources align with the ORACLE gradient (zs-right / zs-wrong)
"""
import os

import numpy as np
import pandas as pd

from agg_configs import ARMS, AUG, RUN_NAME
from dir_experiment import DirectionExperiment, domain_avg


class AggregateSweepExperiment(DirectionExperiment):
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=None, device=None, arms=ARMS):
        super().__init__(dataset, seed=seed, n_per_domain=n_per_domain, results_dir=results_dir, device=device)
        self.arms = list(arms)
        self.agg = None

    def _npz(self):
        return self.exp._cache_path(RUN_NAME)[:-len('.pkl')] + '_agg.npz'

    def run(self, use_cache=True):
        for name in ('NoAdapt', 'Ramen'):
            super().run(name)
        if not (use_cache and self.is_cached(RUN_NAME) and os.path.exists(self._npz())):
            if not self.loaded:
                self.exp.load()
                self.loaded = True
            self.exp.run('RamenAggregateSweep', name=RUN_NAME, cfg={'arms': self.arms, **AUG}, use_cache=False)
        self.exp.results[RUN_NAME] = pd.read_pickle(self.exp._cache_path(RUN_NAME))
        if self.is_cached('dir_centred'):
            super().run('dir_centred')
        self.agg = dict(np.load(self._npz()))
        return self

    # ------------------------------------------------------------------ alignment
    def frame(self):
        """One row per image in stream order: label, domain, zero-shot / Ramen / run pred, one column per arm."""
        al = self.aligned(['NoAdapt', 'Ramen', RUN_NAME])
        order = self.exp.results[RUN_NAME]['position'].to_numpy().argsort()   # npz rows are in record order
        assert (self.agg['label'][order] == al['label'].to_numpy()).all(), 'npz rows not aligned with the stream'
        out = al.rename(columns={'NoAdapt': 'zero_shot', 'Ramen': 'cached_ramen', RUN_NAME: 'run'})
        for j, a in enumerate(self.agg['arms']):
            out[str(a)] = self.agg['pred'][order, j]
        self._order = order
        return out

    def sanity_check(self):
        f, ok = self.frame(), True
        for col in ('run', 'ramen'):
            same = int((f[col] == f['cached_ramen']).sum())
            print(f'{self.dataset}: {col} == cached Ramen on {same:,} of {len(f):,} images ({same / len(f):.2%})')
            ok &= same == len(f)
        if 'dir_centred' in self.results:
            c = self.aligned(['Ramen', 'dir_centred'])['dir_centred'].to_numpy()
            same = int((f['shared_-1'].to_numpy() == c).sum())
            print(f'{self.dataset}: shared_-1 == cached dir_centred on {same:,} of {len(f):,} ({same / len(f):.2%})')
        return ok

    # ------------------------------------------------------------------ tables
    def table(self):
        f = self.frame()
        zs_ok, r_ok = f['zero_shot'] == f['label'], f['cached_ramen'] == f['label']
        wrong = ~zs_ok.to_numpy()
        r_acc = domain_avg(r_ok, f['domain'])
        cos = self.agg['cos_ce'][self._order].astype(np.float32)
        rows = []
        for j, a in enumerate(map(str, self.agg['arms'])):
            ok = f[a] == f['label']
            acc = domain_avg(ok, f['domain'])
            rows.append(dict(arm=a, acc=acc, vs_ramen=acc - r_acc, correct=int(ok.sum()), images=len(f),
                             vs_ramen_images=int(ok.sum() - r_ok.sum()), fixed_vs_zs=int((ok & ~zs_ok).sum()),
                             broken_vs_zs=int((~ok & zs_ok).sum()), same_as_ramen=float((f[a] == f['cached_ramen']).mean()),
                             cos_ce_zs_wrong=float(np.median(cos[wrong, j])),
                             cos_ce_zs_right=float(np.median(cos[~wrong, j]))))
        t = pd.DataFrame(rows).set_index('arm')
        t['works'] = t['vs_ramen'] > self.floor
        t['hurts'] = t['vs_ramen'] < -self.floor
        return t

    def source_cosines(self):
        """Median cos of each label-free source with the ORACLE true-label gradient, by zero-shot right / wrong."""
        f = self.frame()
        wrong = (f['zero_shot'] != f['label']).to_numpy()
        keys = ['cos_hat_ce', 'cos_self_ce', 'cos_aug_ce', 'cos_m_ce', 'cos_hat_aug', 'cos_hat_self',
                'agree_aug_frac', 'agree_self_frac']
        return pd.DataFrame({k: {'zs_right': float(np.median(self.agg[k][self._order][~wrong])),
                                 'zs_wrong': float(np.median(self.agg[k][self._order][wrong]))} for k in keys}).T

    def per_domain(self):
        f = self.frame()
        cols = ['zero_shot', 'cached_ramen'] + [str(a) for a in self.agg['arms']]
        return pd.DataFrame({c: (f[c] == f['label']).groupby(f['domain'], observed=True).mean() * 100 for c in cols})
