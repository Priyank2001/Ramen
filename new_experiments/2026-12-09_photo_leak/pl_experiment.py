"""
Twin-exclusion runs on ImageNet-C 5K: same harness and stream as 2026-12-08_domain_oracle (whose cached Ramen /
beta5 / dist_keep runs are the twin-allowed references), new runs written to ./results or ./smoke.

    from pl_experiment import PhotoLeakExperiment
    e = PhotoLeakExperiment(seed=0)              # smoke=True: 200 images per corruption
    e.run('Ramen_xp'); e.accuracy('Ramen_xp'); e.accuracy('Ramen')       # 'Ramen' is read from domain_oracle
    e.twin_check('beta5_xp')                     # logged support holds no twin; how often Ramen's choice was a twin
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pl_configs import BASELINES, DOMAIN_ORACLE, RUNS  # noqa: E402

sys.path.insert(0, DOMAIN_ORACLE)
from do_configs import DATA_ROOT, DATASETS  # noqa: E402
from do_experiment import DomainOracleExperiment  # noqa: E402  (puts new_experiments/ and src/ on the path)
from ramen_analysis import EXPERIMENTS  # noqa: E402
from pl_registry import config_name, get_method_class  # noqa: E402

DS = 'ImageNetC5K'


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups use pl_registry."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


class PhotoLeakExperiment(DomainOracleExperiment):

    def __init__(self, seed=0, smoke=False):
        self.dataset, self.seed, self.smoke = DS, seed, smoke
        sub = 'smoke' if smoke else 'results'
        self.own_dir, self.ref_dir = os.path.join(HERE, sub), os.path.join(DOMAIN_ORACLE, sub)
        base = EXPERIMENTS[DS]
        self.exp = type(f'PhotoLeak{base.__name__}', (LocalMethodsMixin, base), {})(
            tta_mode='mixed', batch_size=100, n_per_domain=200 if smoke else None, seed=seed, data_root=DATA_ROOT,
            results_dir=self.own_dir, **DATASETS[DS])
        self.loaded = False

    def path(self, name):
        keep = self.exp.results_dir
        self.exp.results_dir = self.ref_dir if name in BASELINES else self.own_dir
        try:
            return self.exp._cache_path(name)
        finally:
            self.exp.results_dir = keep

    def run(self, name):
        if self.is_cached(name):
            return
        assert name in RUNS, f'{name}: baselines are run in 2026-12-08_domain_oracle'
        assert self.is_cached('Ramen'), 'Ramen (domain_oracle) supplies the stream order and photo ids'
        if not self.loaded:
            self.exp.load()
            self.loaded = True
        algo, cfg = RUNS[name]
        self.exp.results_dir = self.own_dir
        return self.exp.run(algo, name=name, cfg={**cfg, 'domain_order': self.path('Ramen')})

    def photo_log(self, name):
        batches = self.stats(name)['photo']
        return pd.DataFrame({k: np.concatenate([b[k] for b in batches]) for k in batches[0]})

    def twin_weight(self, name):
        """Per query: logged support weight on twins (other copies of its photo) and on its own entry."""
        grp = self.results('Ramen').sample_idx.to_numpy()
        ids, w = self.support(name)
        pos = np.arange(len(grp))[:, None]
        valid = ids >= 0
        twin = valid & (ids != pos) & (grp[np.where(valid, ids, 0)] == grp[:, None])
        return (w * twin).sum(1), (w * (valid & (ids == pos))).sum(1)

    def twin_check(self, name):
        tw, own = self.twin_weight(name)
        p = self.photo_log(name)
        print(f'{name}: logged twin weight max {tw.max():.4f} (must be 0); own-entry weight {own.mean():.4f}; '
              f'twins in cache per query {p.n_twins_in_cache.mean():.2f}; queues where Ramen\'s nearest entry was a '
              f'twin {p.n_twin_nn.mean():.2f} per query ({(p.n_twin_nn > 0).mean():.1%} of queries)', flush=True)
        return tw.max() == 0
