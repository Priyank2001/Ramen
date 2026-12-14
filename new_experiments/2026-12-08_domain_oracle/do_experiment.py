"""
The harness (new_experiments/ramen_analysis.py, read-only) with this folder's registry and runs. Results go to
./results (full) or ./smoke, never to the shared new_experiments/results cache: this server's environment does not
reproduce that cache bit for bit, so the baseline (NoAdapt, Ramen) is re-run here too.

    from do_experiment import DomainOracleExperiment
    e = DomainOracleExperiment('ImageNetC5K', seed=0)            # smoke=True: 200 images per corruption, ./smoke
    e.run('Ramen'); e.run('dom_retrieve')
    e.same_predictions('Ramen', 'dom_off')                         # must be 100.00%
    e.accuracy('dom_retrieve')                                     # domain-averaged %
    e.domain_log('dom_retrieve')                                   # one row per image: n_nonempty, n_used, nn_same, ...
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

from do_configs import DATA_ROOT, DATASETS, RUNS  # noqa: E402
from do_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (do_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


class DomainOracleExperiment:

    def __init__(self, dataset, seed=0, smoke=False):
        self.dataset, self.seed, self.smoke = dataset, seed, smoke
        base = EXPERIMENTS[dataset]
        cls = type(f'DomainOracle{base.__name__}', (LocalMethodsMixin, base), {})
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
        if name in RUNS:
            assert self.is_cached('Ramen'), 'run Ramen first: its stream order supplies the domains'
            algo, cfg = RUNS[name]
            cfg = {**cfg, 'domain_order': self.path('Ramen')}
            if name in ('size_weight', 'dist_keep'):
                cfg['keep_prob'] = self.kept_share('dom_weight')
                print(f'{name}: keep_prob = {cfg["keep_prob"]:.4f} (kept share of dom_weight)', flush=True)
            return self.exp.run(algo, name=name, cfg=cfg)
        return self.exp.run(name)

    def kept_share(self, name):
        """Mean over images of (queues that contributed) / (non-empty queues) in run `name`."""
        log = self.domain_log(name)
        return float((log.n_used / log.n_nonempty).mean())

    def results(self, name):
        return pd.read_pickle(self.path(name)).sort_values('position').reset_index(drop=True)

    def stats(self, name):
        return pd.read_pickle(self.path(name)[:-len('.pkl')] + '_stats.pkl')

    def accuracy(self, name):
        return self.results(name).groupby('domain', observed=True).correct.mean().mean() * 100

    def same_predictions(self, a, b):
        ra, rb = self.results(a), self.results(b)
        same_stream = bool((ra[['domain_idx', 'sample_idx', 'label']].to_numpy()
                            == rb[['domain_idx', 'sample_idx', 'label']].to_numpy()).all())
        same = int((ra.pred.to_numpy() == rb.pred.to_numpy()).sum())
        print(f'{self.dataset} s{self.seed}: same stream {same_stream}; {b} == {a} on {same:,} of {len(ra):,} '
              f'images ({same / len(ra):.2%})', flush=True)
        return same_stream and same == len(ra)

    def domain_log(self, name):
        batches = self.stats(name)['domain']
        df = pd.DataFrame({k: np.concatenate([b[k] for b in batches]) for k in batches[0]})
        r = self.results(name)
        assert len(df) == len(r)
        return pd.concat([r[['position', 'domain', 'domain_idx', 'label', 'pred', 'correct']], df], axis=1)

    def support(self, name):
        """(n, 8) stream ids and normalised weights of the most-weighted retrieved entries (-1 = none)."""
        s = self.stats(name)
        return np.concatenate(s['support_ids']), np.concatenate(s['support_weight'])
