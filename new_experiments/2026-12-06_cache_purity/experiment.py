"""
The repo's experiment classes (new_experiments/ramen_analysis.py), able to build this folder's RamenPurity.

    exp = make_local_experiment('ImageNetC5K', seed=0).load()
    exp.run('RamenPurity', name=RUN, cfg=CFG)
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis (puts src/ on the path)

from ramen_analysis import EXPERIMENTS  # noqa: E402
from registry import config_name, get_method_class  # noqa: E402

# model + num_workers of the cached NoAdapt / Ramen runs (num_workers sets the stream order: keep it)
DATASETS = {'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16)}
SEEDS = (0, 1, 2, 3, 4)
RUN = 'purity_ramen'
# on top of cfg/ImageNetC5K/RamenActive.yaml (= Ramen's K 75, k 1, beta 0, lr 0.01, fp16 priorities)
CFG = {'active_set': 'all', 'log_queue': True}


class LocalMethodsMixin:
    """Lets the harness build this folder's methods; every other behaviour is the harness's own."""

    def build_method(self, algo, cfg=None):
        # Same as RamenExperiment.build_method; only the class and config lookups differ
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def make_local_experiment(dataset, seed=0, n_per_domain=None, **kwargs):
    base = EXPERIMENTS[dataset]
    cls = type(f'Local{base.__name__}', (LocalMethodsMixin, base), {})
    return cls(tta_mode='mixed', batch_size=100, n_per_domain=n_per_domain, seed=seed, **DATASETS[dataset], **kwargs)
