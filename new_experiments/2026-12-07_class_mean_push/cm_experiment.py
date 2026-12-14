"""
Class-mean push-vector experiment on one dataset and seed: run/load, sanity check, tabulate, diagnose.

    from cm_experiment import ClassMeanExperiment
    e = ClassMeanExperiment('ImageNetC5K', seed=0)   # n_per_domain=200, results_dir=... for smoke
    e.run()
    e.sanity_check()      # run pred and 'ramen' arm == cached Ramen (100.00%)
    e.table()             # accuracy, vs Ramen, fixed/broken, ORACLE cos(g_hat, g_ce)
    e.offline_proto_table()  # causal class-mean classifiers alone (no step)
    e.entries             # v2: per-entry helpfulness log (dict of arrays) -> entry_analysis.EntryScreen(e)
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
from cm_configs import ARMS, DATASETS, ENTRY_LOG, RUN_NAME, RUN_NAME_V1  # noqa: E402
from cm_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only class and base-config lookups use cm_registry."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    """Domain-averaged accuracy in % (the headline metric)."""
    return 100.0 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean()


class ClassMeanExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=None, device=None, arms=ARMS,
                 run_name=None):
        self.dataset, self.seed = dataset, seed
        d = DATASETS[dataset]
        kwargs = dict(model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
                      n_per_domain=n_per_domain, seed=seed, device=device)
        if results_dir is not None:
            kwargs['results_dir'] = results_dir
        base = EXPERIMENTS[dataset]
        self.exp = type(f'CM{base.__name__}', (LocalMethodsMixin, base), {})(**kwargs)
        self.floor = d['floor']
        self.arms = list(arms)
        self.run_name = run_name or d.get('run_name', RUN_NAME)
        self.entry_log = ENTRY_LOG.get(dataset)
        self.loaded = False
        self.cm = None
        self.entries = None
        self._order = None

    @property
    def results(self):
        return self.exp.results

    def is_cached(self, name):
        return os.path.exists(self.exp._cache_path(name))

    def _npz(self):
        return self.exp._cache_path(self.run_name)[:-len('.pkl')] + '_cm.npz'

    def _entries_npz(self):
        return self.exp._cache_path(self.run_name)[:-len('.pkl')] + '_entries.npz'

    def _run_base(self, name, use_cache=True):
        if use_cache and self.is_cached(name):
            self.exp.results[name] = pd.read_pickle(self.exp._cache_path(name))
            return self.exp.results[name]
        if not self.loaded:
            self.exp.load()
            self.loaded = True
        return self.exp.run(name, use_cache=use_cache)

    def run(self, use_cache=True):
        for name in ('NoAdapt', 'Ramen'):
            self._run_base(name, use_cache=use_cache)
        if not (use_cache and self.is_cached(self.run_name) and os.path.exists(self._npz())):
            if not self.loaded:
                self.exp.load()
                self.loaded = True
            cfg = {'arms': self.arms, 'ctrl_seed': self.seed}
            if self.run_name == RUN_NAME:        # only v2 logs per-entry helpfulness (v1 and seeds runs do not)
                cfg['entry_log'] = self.entry_log
            self.exp.run('RamenClassMeanSweep', name=self.run_name, cfg=cfg, use_cache=False)
        self.exp.results[self.run_name] = pd.read_pickle(self.exp._cache_path(self.run_name))
        self.cm = dict(np.load(self._npz()))
        if os.path.exists(self._entries_npz()):
            self.entries = dict(np.load(self._entries_npz()))
        return self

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
        assert (self.cm['label'][order] == out['label'].to_numpy()).all(), 'npz labels misaligned with stream'
        for j, a in enumerate(self.cm['arms']):
            out[str(a)] = self.cm['pred'][order, j]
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
        zs_ok, r_ok = f['zero_shot'] == f['label'], f['cached_ramen'] == f['label']
        wrong = ~zs_ok.to_numpy()
        r_acc = domain_avg(r_ok, f['domain'])
        zs_acc = domain_avg(zs_ok, f['domain'])
        cos_u = self.cm['cos_update_ce'][self._order]
        cos_s = self.cm['cos_step_ce'][self._order]
        tw = self.cm['true_q_w'][self._order]
        neff = self.cm['n_eff'][self._order]
        rows = []
        for j, a in enumerate(map(str, self.cm['arms'])):
            ok = f[a] == f['label']
            acc = domain_avg(ok, f['domain'])
            rows.append(dict(
                arm=a,
                acc=acc,
                vs_zs=acc - zs_acc,
                vs_ramen=acc - r_acc,
                correct=int(ok.sum()),
                images=len(f),
                vs_ramen_img=int(ok.sum() - r_ok.sum()),
                fixed_vs_zs=int((ok & ~zs_ok).sum()),
                broken_vs_zs=int((~ok & zs_ok).sum()),
                same_as_ramen=float((f[a] == f['cached_ramen']).mean()),
                cos_u_wrong=float(np.median(cos_u[wrong, j])),
                cos_u_right=float(np.median(cos_u[~wrong, j])),
                cos_s_wrong=float(np.median(cos_s[wrong, j])),
                true_q_w_wrong=float(np.mean(tw[wrong, j])),
                n_eff_med=float(np.median(neff[:, j])),
            ))
        t = pd.DataFrame(rows).set_index('arm')
        t['clears_floor'] = t['vs_ramen'] > self.floor
        t['hurts'] = t['vs_ramen'] < -self.floor
        return t

    def split_vs_ramen(self):
        """Per arm: extra images fixed (zs wrong -> right) and extra broken (zs right -> wrong) relative to Ramen,
        and mean true-class queue weight on zs-wrong / zs-right images. Image counts (pooled, not domain-averaged)."""
        f = self.frame()
        y = f['label'].to_numpy()
        wrong = f['zero_shot'].to_numpy() != y
        r_ok = f['cached_ramen'].to_numpy() == y
        tw = self.cm['true_q_w'][self._order]
        rows = []
        for j, a in enumerate(map(str, self.cm['arms'])):
            ok = f[a].to_numpy() == y
            rows.append(dict(arm=a,
                             extra_fixed=int((ok & wrong).sum() - (r_ok & wrong).sum()),
                             extra_broken=int((~ok & ~wrong).sum() - (~r_ok & ~wrong).sum()),
                             net_img=int(ok.sum() - r_ok.sum()),
                             true_q_w_wrong=float(tw[wrong, j].mean()),
                             true_q_w_right=float(tw[~wrong, j].mean())))
        return pd.DataFrame(rows).set_index('arm')

    def offline_proto_table(self):
        """Domain-averaged accuracy of the causal class-mean classifiers alone (no gradient step)."""
        f = self.frame()
        y = f['label'].to_numpy()
        dom = f['domain']
        zs_acc = domain_avg(f['zero_shot'] == f['label'], dom)
        rows = [dict(classifier='zero_shot', acc=zs_acc, vs_zs=0.0, correct=int((f['zero_shot'] == f['label']).sum()))]
        for key in ('cm_global_top1', 'cm_local_top1', 'cm_blend_top1', 'oracle_cm_top1'):
            p = self.cm[key][self._order]
            ok = p == y
            acc = domain_avg(ok, dom)
            rows.append(dict(classifier=key, acc=acc, vs_zs=acc - zs_acc, correct=int(ok.sum())))
        return pd.DataFrame(rows).set_index('classifier')

    def per_domain(self):
        f = self.frame()
        cols = ['zero_shot', 'cached_ramen'] + [str(a) for a in self.cm['arms']]
        return pd.DataFrame({c: (f[c] == f['label']).groupby(f['domain'], observed=True).mean() * 100 for c in cols})
