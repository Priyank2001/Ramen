"""
CIFAR-10-C restricted to a chosen, ordered subset of corruptions (default: the three noise corruptions).

Extends the shared harness without editing it: `CorruptionSubsetExperiment` subclasses `CIFAR10CExperiment` and
overrides only dataset construction (keep the listed corruptions, in the listed order) and the cache path
(a tag so subset runs never collide with the cached 15-corruption runs). The run loop, seeding and stream
modes are the harness's own:
    mixed      one shuffled stream over the listed corruptions
    single     one stream per corruption, method reset between them  ("independent")
    sequential corruptions one after another in the listed order, each shuffled, never reset (continual)

    from noise_streams import CorruptionSubsetExperiment, NOISE
    exp = CorruptionSubsetExperiment(corruptions=NOISE, tag='noise', tta_mode='sequential', seed=0,
                                     num_workers=4).load()
    df = exp.run('Ramen')          # cached as ..._sequential_noise_n all_..._Ramen.pkl
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ramen_analysis import CIFAR10CExperiment  # noqa: E402

NOISE = ('gaussian_noise', 'shot_noise', 'impulse_noise')
NUM_WORKERS = 4  # CIFAR10C value in the harness reference; stream order depends on it


class CorruptionSubsetExperiment(CIFAR10CExperiment):
    """CIFAR-10-C on `corruptions` only, in that order. corruptions=None keeps all 15 (used by the smoke check)."""

    def __init__(self, corruptions=NOISE, tag='noise', **kwargs):
        super().__init__(**kwargs)
        self.corruptions = tuple(corruptions) if corruptions is not None else None
        self.tag = tag

    def _build_datasets(self, preprocess):
        datasets = super()._build_datasets(preprocess)
        if self.corruptions is not None:
            envs = list(datasets.environments)
            missing = [c for c in self.corruptions if c not in envs]
            assert not missing, f'unknown corruptions {missing}; available: {envs}'
            keep = [envs.index(c) for c in self.corruptions]
            datasets.datasets = [datasets.datasets[i] for i in keep]   # new lists: shared module lists untouched
            datasets.environments = [envs[i] for i in keep]
        return datasets

    def _cache_path(self, algo):
        path = super()._cache_path(algo)
        if not self.tag:
            return path
        head, tail = os.path.split(path)
        mode = f'_{self.tta_mode}_'
        return os.path.join(head, tail.replace(mode, f'{mode}{self.tag}_', 1))
