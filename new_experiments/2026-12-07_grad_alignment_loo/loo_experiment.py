"""
Leave-one-out gradient-alignment experiment: GradAlignmentExperiment (2026-11-18_grad_alignment, read-only import)
with this folder's registry and runs, plus per-run tables for any probe run.

    from loo_experiment import LOOExperiment
    e = LOOExperiment('ImageNetC5K', seed=0)       # n_per_domain=200, results_dir='smoke' for the smoke run
    e.run('ga_probe_loo')                          # GPU unless cached in new_experiments/results/
    e.same_predictions('Ramen', 'ga_probe_loo_off')  # must be 100.00%
    df = e.frame('ga_probe_loo')                   # one row per image: outcome vs zero-shot + probe + loo fields
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-11-18_grad_alignment'))  # read-only import
from ga_experiment import GradAlignmentExperiment, outcome  # noqa: E402  (puts new_experiments/ and src/ on the path)
from ga_configs import PROBE_RUN  # noqa: E402

sys.path.insert(0, HERE)
from loo_configs import RUNS  # noqa: E402
from loo_registry import config_name, get_method_class  # noqa: E402


class LOOMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (loo_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


class LOOExperiment(GradAlignmentExperiment):

    def __init__(self, dataset, seed=0, **kwargs):
        super().__init__(dataset, seed=seed, **kwargs)
        base = type(self.exp).__mro__[2]                      # the harness class under GradAlignment's mixin
        self.exp.__class__ = type(f'LOO{base.__name__}', (LOOMethodsMixin, base), {})

    def run(self, name, use_cache=True):
        if name not in RUNS:
            return super().run(name, use_cache=use_cache)
        if use_cache and self.is_cached(name):
            return super().run(name, use_cache=True)          # reads the per-image table + stats only
        if not self.loaded:
            self.exp.load()
            self.loaded = True
        algo, cfg = RUNS[name]
        return self.exp.run(algo, name=name, cfg=cfg, use_cache=use_cache)

    # ------------------------------------------------------------------ checks
    def same_predictions(self, a, b):
        ra, rb = self._in_stream_order(a), self._in_stream_order(b)
        same_stream = bool((ra[['domain_idx', 'sample_idx', 'label']].to_numpy()
                            == rb[['domain_idx', 'sample_idx', 'label']].to_numpy()).all())
        same = int((ra['pred'] == rb['pred']).sum())
        print(f'{self.dataset} s{self.seed}: same stream {same_stream}; {b} == {a} on {same:,} of {len(ra):,} '
              f'images ({same / len(ra):.2%})')
        return same_stream and same == len(ra)

    # ------------------------------------------------------------------ per-image tables
    def table(self, name, key):
        batches = self.stats[name][key]
        return pd.DataFrame({k: np.concatenate([b[k] for b in batches]) for k in batches[0]})

    def frame(self, name=PROBE_RUN):
        """One row per image (stream order): zero-shot vs `name` outcome, probe fields, loo fields if logged."""
        run, rec = self._in_stream_order(name), self.table(name, 'probe')
        assert len(rec) == len(run) and (rec['label'].to_numpy() == run['label'].to_numpy()).all()
        df = run[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        df['zs_pred'], df['pred'] = rec['zs_pred'].to_numpy(), run['pred'].to_numpy()
        df['zs_ok'], df['ok'] = df['zs_pred'] == df['label'], run['correct'].to_numpy()
        df['outcome'] = outcome(df['zs_ok'], df['ok'])
        df['p_true'] = run['true_prob'].to_numpy()
        for k in rec.columns.drop(['label', 'zs_pred']):
            df[k] = rec[k].to_numpy()
        if 'loo' in self.stats[name]:
            loo = self.table(name, 'loo')
            assert (loo['own_pos'].to_numpy() == df['position'].to_numpy()).all(), 'loo log not in stream order'
            for k in loo.columns.drop('own_pos'):
                df[k] = loo[k].to_numpy()
            photo = df['sample_idx'].to_numpy()
            has = df['nn_pos'].to_numpy() >= 0
            df['nn_same_photo'] = False
            df.loc[has, 'nn_same_photo'] = photo[df['nn_pos'].to_numpy()[has]] == photo[has]
            df['nn_is_self'] = df['nn_pos'] == df['position']
        return df
