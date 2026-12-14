"""
ClassStats-RAMEN-PTA experiment on one dataset and seed: baselines, sweep, standalone runs, sanity checks, tables.

    from cs_experiment import ClassStatsExperiment
    e = ClassStatsExperiment('CIFAR10C', seed=0)          # smoke=True: 200 images per domain, results in ./smoke
    e.run_baselines(); e.run_sweep()
    e.sanity_check()      # sweep's returned predictions == this server's Ramen (100.00%)
    e.table()             # every arm: accuracy, vs Ramen (pts, images), fixed / broken vs zero-shot, diagnostics
    e.run_standalone('mah_b0.01_M1_g0.3')                 # ClassStatsRamenPTA alone; e.standalone_check(...) == arm
"""
import os
import re
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis (puts src/ on the path)
from ramen_analysis import EXPERIMENTS  # noqa: E402

sys.path.insert(0, HERE)
from cs_configs import DATA_ROOT, DATASETS, RUN_NAME, STATS, sweep_cfg  # noqa: E402
from cs_registry import config_name, get_method_class  # noqa: E402

ARM_RE = re.compile(r'^(?P<group>.+)_g(?P<gamma>[0-9.]+)$')


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups use cs_registry."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    """Domain-averaged accuracy in % (the headline metric)."""
    return 100.0 * pd.Series(np.asarray(correct, dtype=float)).groupby(np.asarray(domain)).mean().mean()


def arm_cfg(arm):
    """Standalone ClassStatsRamenPTA config that should reproduce one sweep arm (e.g. 'gll_b0.01_M1_fisher_g0.3')."""
    m = ARM_RE.match(arm)
    group, gamma = m['group'], float(m['gamma'])
    cfg = dict(STATS, gamma=gamma)
    if group.startswith('cls_M'):
        return dict(cfg, eta=0.0, n_sub=int(group[len('cls_M'):]))
    g = re.match(r'^(?P<w>mah|gll)_b(?P<b>[0-9.e-]+)_M(?P<M>\d+)(?P<f>_fisher)?(?P<s>_sign)?$', group)
    if g is None:
        raise ValueError(f'{arm}: only label-free mah/gll/cls arms have a standalone method')
    return dict(cfg, weighting=g['w'], beta=float(g['b']), n_sub=int(g['M']), use_fisher=bool(g['f']),
                step='sign' if g['s'] else 'push')


class ClassStatsExperiment:
    def __init__(self, dataset, seed=0, smoke=False, device=None):
        self.dataset, self.seed, self.smoke = dataset, seed, smoke
        d = DATASETS[dataset]
        self.floor = d['floor']
        self.results_dir = os.path.join(HERE, 'smoke' if smoke else 'results')
        self.baseline_dir = self.results_dir if smoke else d['baseline_dir']
        base = EXPERIMENTS[dataset]
        self.exp = type(f'CS{base.__name__}', (LocalMethodsMixin, base), {})(
            model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
            n_per_domain=200 if smoke else None, seed=seed, data_root=DATA_ROOT, results_dir=self.results_dir,
            device=device)
        # Smoke: no queue can hold more entries than the subset has images (<= 200 x 15 = 3,000), so capping capacity
        # there changes nothing in Ramen's behaviour but keeps the preallocated cache small on the shared GPUs
        self.cfg_override = {'max_capacity': 3000} if smoke else {}
        self.loaded = False
        self.cs = None
        self._order = None

    @property
    def results(self):
        return self.exp.results

    def _load(self):
        if not self.loaded:
            self.exp.load()
            self.loaded = True

    def _path(self, name, results_dir=None):
        self.exp.results_dir, keep = results_dir or self.results_dir, self.exp.results_dir
        try:
            return self.exp._cache_path(name)
        finally:
            self.exp.results_dir = keep

    def _run(self, algo, name, cfg, results_dir, use_cache):
        path = self._path(name, results_dir)
        if use_cache and os.path.exists(path):
            self.exp.results[name] = pd.read_pickle(path)
            return self.exp.results[name]
        self._load()
        self.exp.results_dir = results_dir
        cfg = {**(cfg or {}), **self.cfg_override} or None
        try:
            return self.exp.run(algo, name=name, cfg=cfg, use_cache=False)
        finally:
            self.exp.results_dir = self.results_dir

    # ------------------------------------------------------------------ running
    def run_baselines(self, use_cache=True):
        for name in ('NoAdapt', 'Ramen'):
            self._run(name, name, None, self.baseline_dir, use_cache)

    def run_sweep(self, use_cache=True):
        npz = self._path(RUN_NAME)[:-len('.pkl')] + '_cs.npz'
        if not (use_cache and os.path.exists(npz)):
            self._run('RamenClassStatsSweep', RUN_NAME, sweep_cfg(self.seed), self.results_dir, use_cache=False)
        self._run('RamenClassStatsSweep', RUN_NAME, None, self.results_dir, use_cache=True)
        self.cs = dict(np.load(npz))
        return self

    def run_standalone(self, arm, use_cache=True):
        """ClassStatsRamenPTA with the config of sweep arm `arm`, cached as 'cs_pta_<arm>'."""
        return self._run('ClassStatsRamenPTA', f'cs_pta_{arm}', arm_cfg(arm), self.results_dir, use_cache)

    # ------------------------------------------------------------------ tables
    def frame(self):
        """One row per image in stream order: label, domain, zero_shot, ramen (this server), run, every arm."""
        self.run_baselines()
        ref = self.results['NoAdapt'].sort_values('position').reset_index(drop=True)
        out = ref[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        for col, name in (('zero_shot', 'NoAdapt'), ('ramen', 'Ramen'), ('run', RUN_NAME)):
            df = self.results[name].sort_values('position').reset_index(drop=True)
            assert (df['sample_idx'].to_numpy() == ref['sample_idx'].to_numpy()).all(), f'{name}: stream mismatch'
            assert (df['domain_idx'].to_numpy() == ref['domain_idx'].to_numpy()).all(), f'{name}: stream mismatch'
            out[col] = df['pred'].to_numpy()
        order = self.results[RUN_NAME]['position'].to_numpy().argsort()
        assert (self.cs['label'][order] == out['label'].to_numpy()).all(), 'npz labels misaligned with stream'
        for j, a in enumerate(map(str, self.cs['arms'])):
            out[a] = self.cs['pred'][order, j]
        self._order = order
        return out

    def sanity_check(self):
        f = self.frame()
        same = int((f['run'] == f['ramen']).sum())
        print(f'{self.dataset} s{self.seed}: sweep run == Ramen (this server) on {same:,} of {len(f):,} images '
              f'({same / len(f):.2%})', flush=True)
        # Reported, not asserted: Ramen's own zero-shot pass (by-sample LayerNorm, fp16) already differs from the
        # NoAdapt run on ~0.2% of images, and cls_M1_g0 is the fp32 cosine on the same features (smoke: 10 of 3,000)
        zsp = self.cs['zs_pred'][self._order]
        for col, ref in (('zero-shot pass inside Ramen', zsp), ('arm cls_M1_g0 (eta=0, text only)', f['cls_M1_g0'])):
            n = int((np.asarray(ref) == f['zero_shot'].to_numpy()).sum())
            print(f'{self.dataset} s{self.seed}: {col} == NoAdapt on {n:,} of {len(f):,} images ({n / len(f):.2%})',
                  flush=True)
        return same == len(f)

    def standalone_check(self, arm):
        f = self.frame()
        df = self.run_standalone(arm).sort_values('position')
        same = int((df['pred'].to_numpy() == f[arm].to_numpy()).sum())
        print(f'{self.dataset} s{self.seed}: standalone ClassStatsRamenPTA == sweep arm {arm} on {same:,} of '
              f'{len(f):,} images ({same / len(f):.2%})', flush=True)
        return same / len(f)

    def table(self):
        f = self.frame()
        y, dom = f['label'].to_numpy(), f['domain']
        zs_ok, r_ok = f['zero_shot'].to_numpy() == y, f['ramen'].to_numpy() == y
        zs_acc, r_acc = domain_avg(zs_ok, dom), domain_avg(r_ok, dom)
        groups = list(map(str, self.cs['groups']))
        o = self._order
        rows = [dict(arm='NoAdapt', acc=zs_acc, vs_ramen=zs_acc - r_acc, vs_ramen_img=int(zs_ok.sum() - r_ok.sum()),
                     correct=int(zs_ok.sum()), fixed_vs_zs=0, broken_vs_zs=0),
                dict(arm='Ramen', acc=r_acc, vs_ramen=0.0, vs_ramen_img=0, correct=int(r_ok.sum()),
                     fixed_vs_zs=int((r_ok & ~zs_ok).sum()), broken_vs_zs=int((~r_ok & zs_ok).sum()),
                     cos_ce_wrong=float(np.median(self.cs['ramen_cos_ce'][o][~zs_ok])),
                     cos_ce_right=float(np.median(self.cs['ramen_cos_ce'][o][zs_ok])), push_mag=1.0)]
        for a in map(str, self.cs['arms']):
            ok = f[a].to_numpy() == y
            acc = domain_avg(ok, dom)
            row = dict(arm=a, acc=acc, vs_ramen=acc - r_acc, vs_ramen_img=int(ok.sum() - r_ok.sum()),
                       correct=int(ok.sum()), fixed_vs_zs=int((ok & ~zs_ok).sum()),
                       broken_vs_zs=int((~ok & zs_ok).sum()))
            g = ARM_RE.match(a)['group']
            if g in groups:
                j = groups.index(g)
                cos = self.cs['cos_ce'][o, j]
                row.update(cos_ce_wrong=float(np.median(cos[~zs_ok])), cos_ce_right=float(np.median(cos[zs_ok])),
                           alpha_true_wrong=float(self.cs['alpha_true'][o, j][~zs_ok].mean()),
                           alpha_zs=float(self.cs['alpha_zs'][o, j].mean()),
                           n_eff_med=float(np.median(self.cs['n_eff'][o, j])),
                           alpha_cold=float(self.cs['alpha_cold'][o, j].mean()),
                           push_mag=float(self.cs['push_mag'][o, j].mean()))
            rows.append(row)
        t = pd.DataFrame(rows).set_index('arm')
        t['images'] = len(f)
        t['verdict'] = np.where(t['vs_ramen'] > self.floor, 'above floor',
                                np.where(t['vs_ramen'] < -self.floor, 'below -floor', 'within floor'))
        return t

    def scale_table(self):
        """Quantiles of the M=1 Mahalanobis distance d and Gaussian NLL at the zero-shot class, the true class (ORACLE
        diagnostic), the per-sample minimum and median over classes, and the class-statistics coverage."""
        q = [0.1, 0.5, 0.9]
        rows = {k: np.quantile(self.cs[k], q) for k in
                ('d_zs', 'd_true', 'd_min', 'd_med', 'nll_zs', 'nll_true', 'nll_min', 'nll_med')}
        rows['d_med - d_min'] = np.quantile(self.cs['d_med'] - self.cs['d_min'], q)
        rows['nll_med - nll_min'] = np.quantile(self.cs['nll_med'] - self.cs['nll_min'], q)
        return pd.DataFrame(rows, index=[f'q{int(100 * x)}' for x in q]).T

    def per_domain(self, arms):
        f = self.frame()
        cols = ['zero_shot', 'ramen'] + list(arms)
        return pd.DataFrame({c: (f[c] == f['label']).groupby(f['domain'], observed=True).mean() * 100 for c in cols})
