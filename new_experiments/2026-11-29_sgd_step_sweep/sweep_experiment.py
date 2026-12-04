"""
Raw-gradient step sweep on one dataset and seed: run (or load) the sweep, check it against Ramen, tabulate.

    from sweep_experiment import SweepExperiment
    e = SweepExperiment('ImageNetC5K', seed=0)       # n_per_domain=200, results_dir=... for a smoke run
    e.run()                                           # cached: loads; else runs on the GPU (one pass, every arm)
    e.sanity_check()                                  # run pred == cached Ramen, arm sign_0.01 == Ramen (100.00%)
    e.table()                                         # accuracy per arm, vs Ramen, fixed/broken vs zero-shot
    e.grad_stats()                                    # size of g_hat, and the eta whose L2 step equals sign's

Nothing in src/, cfg/ or the shared harness is edited: RamenUpdateSweep is built through a local build_method
override (identical to RamenExperiment.build_method apart from the class and base-config lookups).
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # new_experiments/, for ramen_analysis (puts src/ on the path)
from ramen_analysis import EXPERIMENTS  # noqa: E402

sys.path.insert(0, HERE)
from sweep_configs import ARMS, DATASETS, RAMEN_LR, RUN_NAME  # noqa: E402
from sweep_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (sweep_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    """Mean over domains of the per-domain accuracy, in % (the headline metric)."""
    return 100 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean()


class SweepExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=None, device=None, arms=ARMS):
        self.dataset, self.seed, self.arms = dataset, seed, list(arms)
        d = DATASETS[dataset]
        kwargs = dict(model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
                      n_per_domain=n_per_domain, seed=seed, device=device)
        if results_dir is not None:
            kwargs['results_dir'] = results_dir
        base = EXPERIMENTS[dataset]
        self.exp = type(f'Sweep{base.__name__}', (LocalMethodsMixin, base), {})(**kwargs)
        self.floor = d['floor']
        self.loaded = False
        self.sweep = None

    # ------------------------------------------------------------------ running / loading
    def _path(self, name):
        return self.exp._cache_path(name)

    def _load_df(self, name):
        self.exp.results[name] = pd.read_pickle(self._path(name))
        return self.exp.results[name]

    def run(self, use_cache=True):
        """NoAdapt and Ramen from cache (run if missing), then the sweep."""
        for name in ('NoAdapt', 'Ramen', RUN_NAME):
            if use_cache and os.path.exists(self._path(name)) and (name != RUN_NAME or os.path.exists(self._npz())):
                self._load_df(name)
                continue
            if not self.loaded:
                self.exp.load()
                self.loaded = True
            if name == RUN_NAME:
                self.exp.run('RamenUpdateSweep', name=RUN_NAME, cfg={'arms': self.arms}, use_cache=False)
            else:
                self.exp.run(name, use_cache=use_cache)
        self.sweep = dict(np.load(self._npz()))
        return self

    def _npz(self):
        return self._path(RUN_NAME)[:-len('.pkl')] + '_sweep.npz'

    # ------------------------------------------------------------------ checks
    def aligned(self):
        """One row per image in stream order: label, domain, NoAdapt / Ramen / run pred, one column per arm."""
        runs = {n: self.exp.results[n].sort_values('position').reset_index(drop=True)
                for n in ('NoAdapt', 'Ramen', RUN_NAME)}
        ref = runs[RUN_NAME]
        for n, df in runs.items():
            assert (df['sample_idx'].to_numpy() == ref['sample_idx'].to_numpy()).all(), f'{n}: different stream'
            assert (df['domain_idx'].to_numpy() == ref['domain_idx'].to_numpy()).all(), f'{n}: different stream'
        out = ref[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        out['zero_shot'] = runs['NoAdapt']['pred'].to_numpy()
        out['ramen'] = runs['Ramen']['pred'].to_numpy()
        out['run'] = ref['pred'].to_numpy()
        # sweep rows are in the run's record order, which is stream order (position)
        order = self.exp.results[RUN_NAME]['position'].to_numpy().argsort()
        for j, label in enumerate(self.sweep['arms']):
            out[str(label)] = self.sweep['pred'][order, j]
        return out

    def sanity_check(self):
        al, ok = self.aligned(), True
        for col in ('run', f'sign_{RAMEN_LR:g}'):
            same = int((al[col] == al['ramen']).sum())
            print(f'{self.dataset}: {col} == cached Ramen on {same:,} of {len(al):,} images ({same / len(al):.2%})')
            ok &= same == len(al)
        return ok

    # ------------------------------------------------------------------ tables
    def table(self):
        al = self.aligned()
        zs_ok = al['zero_shot'] == al['label']
        ramen_ok = al['ramen'] == al['label']
        ramen_acc = domain_avg(ramen_ok, al['domain'])
        rows = [dict(arm='zero_shot', rule='-', eta=0.0, acc=domain_avg(zs_ok, al['domain']),
                     correct=int(zs_ok.sum()), images=len(al), moved_frac=0.0)]
        moved = self.sweep['moved_frac'].mean(axis=0)
        for j, label in enumerate(self.sweep['arms']):
            ok = al[str(label)] == al['label']
            rows.append(dict(arm=str(label), rule=str(self.sweep['rule'][j]), eta=float(self.sweep['eta'][j]),
                             acc=domain_avg(ok, al['domain']), correct=int(ok.sum()), images=len(al),
                             fixed_vs_zs=int((ok & ~zs_ok).sum()), broken_vs_zs=int((~ok & zs_ok).sum()),
                             same_pred_as_ramen=float((al[str(label)] == al['ramen']).mean()),
                             moved_frac=float(moved[j])))
        t = pd.DataFrame(rows).set_index('arm')
        t['vs_ramen'] = t['acc'] - ramen_acc
        t['clears_floor'] = t['vs_ramen'] > self.floor
        return t

    def per_domain(self):
        al = self.aligned()
        cols = ['zero_shot', 'ramen'] + [str(a) for a in self.sweep['arms']]
        return pd.DataFrame({c: (al[c] == al['label']).groupby(al['domain'], observed=True).mean() * 100
                             for c in cols})

    def grad_stats(self):
        """Size of g_hat per image; eta_match = RAMEN_LR * sqrt(D) / ||g_hat|| gives the same L2 step as sign."""
        s, D = self.sweep, int(self.sweep['grad_dim'])
        eta_match = RAMEN_LR * np.sqrt(D) / np.maximum(s['g_l2'], 1e-12)
        q = [0.05, 0.25, 0.5, 0.75, 0.95]
        return pd.DataFrame({'||g_hat||_2': np.quantile(s['g_l2'], q), 'mean |g_hat_d|': np.quantile(s['g_absmean'], q),
                             'max |g_hat_d|': np.quantile(s['g_absmax'], q),
                             'eta matching sign L2 step': np.quantile(eta_match, q),
                             'eta matching sign mean |step|': np.quantile(RAMEN_LR / np.maximum(s['g_absmean'], 1e-12), q)},
                            index=[f'q{int(x * 100)}' for x in q])
