"""
Error-admission experiment on one dataset and seed: run arms through the harness, load them, sanity-check.

    from ea_experiment import EAExperiment
    e = EAExperiment('EuroSAT')                    # n_per_domain=200, results_dir='smoke' for a smoke run
    e.run(['ramen32', 'wrong_only'])               # GPU (each arm cached by name)
    df, log, stats = e.load('wrong_only')          # per-image frame, per-image admission/Voronoi log, per-batch stats
    e.sanity_check()                               # 'ramen32' == repo Ramen (same cfg) on 100.00%  (runs repo Ramen)

Results go to this folder's results/ (A5000 server; never mixed with the October 3090 cache in ../results/).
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
from ea_configs import ARMS, COMMON, DATASETS, arm_cfg, run_name  # noqa: E402
from ea_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (ea_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


class EAExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=os.path.join(HERE, 'results'), device=None):
        self.dataset, self.seed = dataset, seed
        spec = DATASETS[dataset]
        base = EXPERIMENTS[dataset]
        self.exp = type(f'EA{base.__name__}', (LocalMethodsMixin, base), {})(
            model=spec['model'], num_workers=spec['num_workers'], tta_mode='mixed', batch_size=100,
            n_per_domain=n_per_domain, seed=seed, results_dir=results_dir, device=device)
        self._loaded = False

    def prefix(self, arm):
        return self.exp._cache_path(run_name(arm))[:-len('.pkl')]

    def is_cached(self, arm):
        return os.path.exists(self.prefix(arm) + '_ealog.npz')

    def _ensure_loaded(self):
        if not self._loaded:
            self.exp.load()
            self._loaded = True

    def run(self, arms=tuple(ARMS)):
        for arm in arms:
            if not self.is_cached(arm):
                self._ensure_loaded()
                self.exp.run('RamenErrorAdmission', name=run_name(arm), cfg=arm_cfg(self.dataset, arm, self.seed),
                             use_cache=False)
        return self

    def load(self, arm):
        p = self.prefix(arm)
        df = pd.read_pickle(p + '.pkl')
        log = dict(np.load(p + '_ealog.npz'))
        stats = pd.DataFrame(pd.read_pickle(p + '_stats.pkl'))
        return df, log, stats

    def sanity_check(self):
        """'ramen32' must give the same predictions as the repo's Ramen class with the same config (fp32 priorities)."""
        self._ensure_loaded()
        ref = self.exp.run('Ramen', name='ea_repo_ramen32', cfg=dict(COMMON))
        ours, _, _ = self.load('ramen32')
        n, same = len(ref), int((ref['pred'].to_numpy() == ours['pred'].to_numpy()).sum())
        print(f'{self.dataset}: ramen32 == repo Ramen(fp32) on {same:,} of {n:,} ({same / n:.2%})', flush=True)
        return same == n
