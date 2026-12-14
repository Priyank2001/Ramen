"""
Same-step experiment on one dataset and seed: run the arms in one GPU pass, check arm 'ramen' == the run's Ramen.

    from ss_experiment import SameStepExperiment
    e = SameStepExperiment('ImageNetC5K')              # n_per_domain=200, results_dir='smoke' for a smoke run
    e.run()                                             # GPU pass (skipped if cached)
    e.sanity_check()                                    # arm 'ramen' == returned Ramen prediction on 100.00%
    frame, probs = e.load()                             # frame: label, domain, ramen pred; probs: {'p0': ..., arm: ...}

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
from ss_registry import config_name, get_method_class  # noqa: E402

RUN = 'samestep'
ARMS = ('ramen', 'batch_mean', 'shuffled', 'random')
DATASETS = {'ImageNetC5K': 'clip_vitbase16', 'DomainNet': 'clip_vitbase32', 'EuroSAT': 'clip_vitbase16'}


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (ss_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


class SameStepExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=os.path.join(HERE, 'results'), device=None):
        self.dataset = dataset
        base = EXPERIMENTS[dataset]
        self.exp = type(f'SS{base.__name__}', (LocalMethodsMixin, base), {})(
            model=DATASETS[dataset], num_workers=16, tta_mode='mixed', batch_size=100, n_per_domain=n_per_domain,
            seed=seed, results_dir=results_dir, device=device)
        self.prefix = self.exp._cache_path(RUN)[:-len('.pkl')]

    def is_cached(self):
        return all(os.path.exists(f'{self.prefix}_p_{a}.npy') for a in ARMS)

    def run(self):
        if not self.is_cached():
            self.exp.load()
            self.exp.run('RamenSameStep', name=RUN, cfg={'random_seed': self.exp.seed}, use_cache=False)
        return self

    def load(self, mmap=True):
        df = pd.read_pickle(self.prefix + '.pkl')
        assert (df['position'].to_numpy() == np.arange(len(df))).all()
        frame = df[['domain', 'domain_idx', 'sample_idx', 'label', 'pred']].rename(columns={'pred': 'ramen_pred'})
        mode = 'r' if mmap else None
        probs = {'p0': np.load(self.prefix + '_p0.npy', mmap_mode=mode)}
        probs.update({a: np.load(f'{self.prefix}_p_{a}.npy', mmap_mode=mode) for a in ARMS})
        return frame, probs

    def sanity_check(self):
        frame, probs = self.load()
        n = len(frame)
        arm = np.concatenate([np.asarray(probs['ramen'][lo:lo + 50_000]).argmax(1) for lo in range(0, n, 50_000)])
        same = int((arm == frame['ramen_pred'].to_numpy()).sum())
        print(f'{self.dataset}: arm ramen == run Ramen prediction on {same:,} of {n:,} ({same / n:.2%})', flush=True)
        return same == n
