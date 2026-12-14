"""
The benchmark test sets on the repo harness (new_experiments/ramen_analysis.py), without editing src/ or cfg/.

    from benchmark_experiment import make_benchmark
    exp = make_benchmark('DTD', seed=0, batch_size=1)          # CLIP ViT-B/16, one shuffled stream of the test set
    exp.run('Ramen').correct.mean()                             # cached as VLMB_DTD_clip_vitbase16_mixed_nall_bs1_s0_Ramen.pkl

What differs from the harness's own datasets, each in one place: the loader and prompts (benchmark_specs.BENCHMARK),
the configs (built in Python from benchmark_specs.ramen_settings, never read from cfg/), and the HDD data root.
Running, caching and the per-sample records are the harness's unchanged code.
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis
sys.path.insert(0, HERE)

from ramen_analysis import DomainNetExperiment  # noqa: E402  (also puts src/ on the path)
from methods import get_method_class  # noqa: E402  (the repo's registry, src/methods)
from benchmark_specs import BASE_NOADAPT, BASE_RAMEN, BENCHMARK, ramen_settings  # noqa: E402

DATA_ROOT = '/home/liyana/priyank/data'


class BenchmarkExperiment(DomainNetExperiment):
    """One benchmark test set as a single-domain stream. Subclasses (made by make_benchmark) set `spec`."""
    default_model = 'clip_vitbase16'
    env_label = 'dataset'
    spec = None

    def _build_datasets(self, preprocess):
        datasets = self.spec.loader(root=self.data_root, transform=preprocess)
        if self.n_per_domain:
            ds = datasets.datasets[0]
            rng = np.random.default_rng(self.seed)
            self._keep_samples(ds, np.sort(rng.choice(len(ds), min(self.n_per_domain, len(ds)), replace=False)))
        return datasets

    def build_method(self, algo, cfg=None):
        """
        Same as RamenExperiment.build_method except max_batch_size >= 2. Bug in src/models/ModelForBySampleTTA.py
        (lines 26-27 and 85-86): `weight.expand(max_batch_size, -1).contiguous()` returns the pretrained weight's own
        storage when max_batch_size == 1, so every SignSGD step overwrites the pretrained norm weights and reset() never
        undoes it (DTD, 40 images: 10.0% vs 37.5%). Batches still hold `batch_size` images; only the per-sample
        parameter buffer is larger, which gave identical predictions to max_batch_size = 100 (debug run, 2026-11-27).
        """
        args = SimpleNamespace(config={**self._load_cfg(algo), **(cfg or {})}, device=self.device,
                               max_batch_size=max(self.batch_size, 2), use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)

    def _load_cfg(self, algo):
        """NoAdapt and Ramen-family configs come from the spec; any other method falls back to the repo's cfg/."""
        prompts = {'templates': list(self.spec.templates)} if self.spec.templates else {}
        if algo == 'NoAdapt':
            return {**BASE_NOADAPT, **prompts}
        if algo.startswith('Ramen'):
            return {**ramen_settings(self.spec.num_classes), **BASE_RAMEN, **prompts}
        return super()._load_cfg(algo)


EXPERIMENTS = {name: type(f'{name}BenchmarkExperiment', (BenchmarkExperiment,),
                          {'dataset_name': spec.dataset_name, 'spec': spec})
               for name, spec in BENCHMARK.items()}


def make_benchmark(name, load=True, **kwargs):
    """Experiment with the harness's settings (mixed = one shuffled stream, 16 workers), the HDD root, ViT-B/16."""
    kwargs.setdefault('data_root', DATA_ROOT)
    kwargs.setdefault('tta_mode', 'mixed')
    kwargs.setdefault('batch_size', 1)
    kwargs.setdefault('num_workers', 16)
    exp = EXPERIMENTS[name](**kwargs)
    return exp.load() if load else exp
