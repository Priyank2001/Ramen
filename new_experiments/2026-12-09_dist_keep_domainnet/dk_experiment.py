"""
The harness (new_experiments/ramen_analysis.py, read-only) with this folder's registry and runs. Results go to
./results (full) or ./smoke; Ramen and NoAdapt are re-run here (this server does not reproduce the shared cache).

    from dk_experiment import DistKeepExperiment
    e = DistKeepExperiment('DomainNet', seed=0)          # smoke=True: 200 images per domain, ./smoke
    e.run('Ramen'); e.run('dist_keep')
    e.same_predictions('Ramen', 'dk_off')                 # must be 100.00% (smoke)
    e.accuracy('dist_keep'); e.accuracy('dist_keep', weighted=True)
    e.per_domain(['Ramen', 'dist_keep'])                  # accuracy per domain, with image counts
    e.kept_log('dist_keep')                               # one row per image: n_nonempty, n_kept, radius
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ramen_analysis import EXPERIMENTS  # noqa: E402  (puts src/ on the path)

from dk_configs import DATA_ROOT, DATASETS, RUNS  # noqa: E402
from dk_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (dk_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


class DistKeepExperiment:

    def __init__(self, dataset, seed=0, smoke=False):
        self.dataset, self.seed, self.smoke = dataset, seed, smoke
        base = EXPERIMENTS[dataset]
        cls = type(f'DistKeep{base.__name__}', (LocalMethodsMixin, base), {})
        self.exp = cls(tta_mode='mixed', batch_size=100, n_per_domain=200 if smoke else None, seed=seed,
                       data_root=DATA_ROOT, results_dir=os.path.join(HERE, 'smoke' if smoke else 'results'),
                       **DATASETS[dataset])
        self.loaded = False

    def path(self, name):
        return self.exp._cache_path(name)

    def is_cached(self, name):
        return os.path.exists(self.path(name))

    def run(self, name):
        if not self.is_cached(name) and not self.loaded:
            self.exp.load()
            self.loaded = True
        if name not in RUNS:
            return self.exp.run(name)
        algo, cfg = RUNS[name]
        if algo == 'RamenDomainOracle':
            assert self.is_cached('Ramen'), 'run Ramen first: its stream order supplies the domains'
            cfg = {**cfg, 'domain_order': self.path('Ramen')}
        return self.exp.run(algo, name=name, cfg=cfg)

    def results(self, name):
        return pd.read_pickle(self.path(name)).sort_values('position').reset_index(drop=True)

    def stats(self, name):
        return pd.read_pickle(self.path(name)[:-len('.pkl')] + '_stats.pkl')

    def accuracy(self, name, weighted=False):
        r = self.results(name)
        return r.correct.mean() * 100 if weighted else r.groupby('domain', observed=True).correct.mean().mean() * 100

    def per_domain(self, names):
        out = pd.DataFrame({n: self.results(n).groupby('domain', observed=True).correct.mean() * 100 for n in names})
        out.insert(0, 'images', self.results(names[0]).groupby('domain', observed=True).size())
        return out

    def same_predictions(self, a, b):
        ra, rb = self.results(a), self.results(b)
        same_stream = bool((ra[['domain_idx', 'sample_idx', 'label']].to_numpy()
                            == rb[['domain_idx', 'sample_idx', 'label']].to_numpy()).all())
        same = int((ra.pred.to_numpy() == rb.pred.to_numpy()).sum())
        print(f'{self.dataset} s{self.seed}: same stream {same_stream}; {b} == {a} on {same:,} of {len(ra):,} '
              f'images ({same / len(ra):.2%})', flush=True)
        return same_stream and same == len(ra)

    def kept_log(self, name):
        batches = self.stats(name)['nearest_queues']
        df = pd.DataFrame({k: np.concatenate([b[k] for b in batches]) for k in batches[0]})
        r = self.results(name)
        assert len(df) == len(r)
        return pd.concat([r[['position', 'domain', 'correct']], df], axis=1)
