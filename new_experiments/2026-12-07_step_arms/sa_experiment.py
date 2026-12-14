"""
Step-arm sweep on one dataset and seed: run/load, sanity check, tabulate, pre-registered verdicts.

    from sa_experiment import StepSweepExperiment
    e = StepSweepExperiment('ImageNetC5K', seed=0).run()   # smoke: n_per_domain=200, results_dir=..., capacity=10
    e.sanity_check()       # run pred and 'ramen' arm == cached Ramen (100.00%)
    e.table()              # accuracy, vs Ramen, fixed/broken vs zero-shot and vs Ramen, ORACLE cos
    e.verdicts()           # pre-registered H1 (late-only) and H2 (re-query), see sa_configs
    e.per_domain()         # accuracy per domain for every arm
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis (puts src/ on path)
from ramen_analysis import EXPERIMENTS  # noqa: E402

sys.path.insert(0, HERE)
from sa_configs import ARMS, DATASETS, RUN_NAME  # noqa: E402
from sa_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only class and base-config lookups use sa_registry."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    """Domain-averaged accuracy in % (the headline metric)."""
    return 100.0 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean()


class StepSweepExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=None, device=None, arms=ARMS,
                 run_name=RUN_NAME, capacity=None):
        """capacity: smoke only. Overrides max_capacity for BOTH Ramen and the sweep (so they stay comparable) to fit
        a small GPU; full runs use cfg/<dataset>/Ramen.yaml unchanged and compare with the cached Ramen run."""
        self.dataset, self.seed = dataset, seed
        d = DATASETS[dataset]
        kwargs = dict(model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
                      n_per_domain=n_per_domain, seed=seed, device=device)
        if results_dir is not None:
            kwargs['results_dir'] = results_dir
        base = EXPERIMENTS[dataset]
        self.exp = type(f'SA{base.__name__}', (LocalMethodsMixin, base), {})(**kwargs)
        self.floor = d['floor']
        self.arms = list(arms)
        self.run_name = run_name
        self.override = {'max_capacity': capacity} if capacity else {}
        if capacity:
            assert results_dir is not None, 'capacity override only for smoke runs in their own folder'
        self.loaded = False
        self.steps = None
        self._order = None

    @property
    def results(self):
        return self.exp.results

    def _path(self, name):
        return self.exp._cache_path(name)

    def _npz(self):
        return self._path(self.run_name)[:-len('.pkl')] + '_steps.npz'

    def _ensure_loaded(self):
        if not self.loaded:
            self.exp.load()
            self.loaded = True

    def _run_base(self, name, use_cache=True):
        if use_cache and os.path.exists(self._path(name)):
            self.exp.results[name] = pd.read_pickle(self._path(name))
            return
        self._ensure_loaded()
        self.exp.run(name, use_cache=use_cache, cfg=self.override if name == 'Ramen' else None)

    def run(self, use_cache=True):
        for name in ('NoAdapt', 'Ramen'):
            self._run_base(name, use_cache=use_cache)
        if not (use_cache and os.path.exists(self._path(self.run_name)) and os.path.exists(self._npz())):
            self._ensure_loaded()
            cfg = {'arms': self.arms, 'ctrl_seed': self.seed, **self.override}
            if self.override:
                cfg['check_agg'] = True   # smoke: assert re-aggregation == Ramen's g_hat every batch
            self.exp.run('RamenStepSweep', name=self.run_name, cfg=cfg, use_cache=False)
        self.exp.results[self.run_name] = pd.read_pickle(self._path(self.run_name))
        self.steps = dict(np.load(self._npz()))
        return self

    @property
    def arm_labels(self):
        return [str(a) for a in self.steps['arms']]

    def frame(self):
        """One row per image in stream order: label, domain, zero_shot, cached_ramen, run, and every arm."""
        ref = self.results['NoAdapt'].sort_values('position').reset_index(drop=True)
        out = ref[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        for col, name in (('zero_shot', 'NoAdapt'), ('cached_ramen', 'Ramen'), ('run', self.run_name)):
            df = self.results[name].sort_values('position').reset_index(drop=True)
            assert (df['sample_idx'].to_numpy() == ref['sample_idx'].to_numpy()).all(), f'{name}: stream mismatch'
            assert (df['domain_idx'].to_numpy() == ref['domain_idx'].to_numpy()).all(), f'{name}: stream mismatch'
            out[col] = df['pred'].to_numpy()
        order = self.results[self.run_name]['position'].to_numpy().argsort()
        assert (self.steps['label'][order] == out['label'].to_numpy()).all(), 'npz labels misaligned with stream'
        for j, a in enumerate(self.arm_labels):
            out[a] = self.steps['pred'][order, j]
        self._order = order
        return out

    def sanity_check(self):
        f, ok = self.frame(), True
        for col in ('run', 'ramen'):
            same = int((f[col] == f['cached_ramen']).sum())
            print(f'{self.dataset}: {col} == cached Ramen on {same:,} of {len(f):,} images ({same / len(f):.2%})',
                  flush=True)
            ok &= same == len(f)
        return ok

    def table(self):
        f = self.frame()
        y = f['label'].to_numpy()
        zs_ok = f['zero_shot'].to_numpy() == y
        r_ok = f['cached_ramen'].to_numpy() == y
        r_acc, zs_acc = domain_avg(r_ok, f['domain']), domain_avg(zs_ok, f['domain'])
        cos = self.steps['cos_step_ce'][self._order]
        rows = []
        for j, a in enumerate(self.arm_labels):
            ok = f[a].to_numpy() == y
            acc = domain_avg(ok, f['domain'])
            rows.append(dict(
                arm=a, n_coords=int(self.steps['n_coords'][j]), acc=acc, vs_ramen=acc - r_acc,
                gain_kept=(acc - zs_acc) / (r_acc - zs_acc),
                vs_ramen_img=int(ok.sum() - r_ok.sum()), images=len(f),
                fixed_vs_zs=int((ok & ~zs_ok).sum()), broken_vs_zs=int((~ok & zs_ok).sum()),
                extra_fixed=int((ok & ~zs_ok).sum() - (r_ok & ~zs_ok).sum()),
                extra_broken=int((~ok & zs_ok).sum() - (~r_ok & zs_ok).sum()),
                cos_wrong=float(np.median(cos[~zs_ok, j])), cos_right=float(np.median(cos[zs_ok, j])),
            ))
        t = pd.DataFrame(rows).set_index('arm')
        t['clears_floor'] = t['vs_ramen'] > self.floor
        t['hurts'] = t['vs_ramen'] < -self.floor
        return t

    def requery_diagnostics(self):
        s = {k: self.steps[k] for k in ('cos_g_g2', 'sign_agree', 'feat_drift')}
        return pd.DataFrame({k: dict(median=float(np.nanmedian(v)), p10=float(np.nanpercentile(v, 10)),
                                     p90=float(np.nanpercentile(v, 90))) for k, v in s.items()}).T

    def verdicts(self):
        t = self.table()['vs_ramen']
        fl = self.floor
        rows = [
            dict(test='H1 late - ramen', value=t['late'], floor=fl, passes=t['late'] > fl),
            dict(test='H1 late - rand_9of26', value=t['late'] - t['rand_9of26'], floor=fl,
                 passes=t['late'] - t['rand_9of26'] > fl),
            dict(test='H2 requery_2step - ramen', value=t['requery_2step'], floor=fl, passes=t['requery_2step'] > fl),
            dict(test='H2 requery_2step - double_step', value=t['requery_2step'] - t['double_step'], floor=fl,
                 passes=t['requery_2step'] - t['double_step'] > fl),
        ]
        return pd.DataFrame(rows).set_index('test')

    def per_domain(self):
        f = self.frame()
        cols = ['zero_shot', 'cached_ramen'] + self.arm_labels
        return pd.DataFrame({c: (f[c] == f['label']).groupby(f['domain'], observed=True).mean() * 100 for c in cols})
