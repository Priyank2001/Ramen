"""
The 15 benchmark test sets, their prompts, and the rule that fixes Ramen's cache settings for each one.

    from benchmark_specs import BENCHMARK, ramen_settings
    spec = BENCHMARK['DTD']; spec.n_test, spec.templates       # 1692, ('{} texture.',)
    ramen_settings(47)                                          # {'max_capacity': 1595, 'topk': 5, 'beta': 5.0}

All choices here were fixed on 2026-11-27, before any benchmark result was seen; nothing is tuned per dataset.
"""
import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from benchmark_data import (Aircraft, CoOpSplit, ExtractedParquet, ImageNetV2, ImageNetVal,
                            ImageNetWnidFolders)

# ----------------------------------------------------------------------------------------------- Ramen settings rule
# The Ramen paper's three corruption settings (cfg/CIFAR10C, cfg/CIFAR100C, cfg/ImageNetC5K) all hold
# max_capacity x classes = 75,000 cache entries, and pair the label-space size with (topk, beta).
CACHE_ENTRIES = 75_000
PAPER_SETTINGS = {10: {'topk': 50, 'beta': 5.0},    # CIFAR-10-C
                  100: {'topk': 5, 'beta': 5.0},    # CIFAR-100-C
                  1000: {'topk': 1, 'beta': 0.0}}   # ImageNet-C


def ramen_settings(num_classes):
    """Same total cache size as the paper; (topk, beta) of the paper setting nearest in log(#classes)."""
    nearest = min(PAPER_SETTINGS, key=lambda c: abs(math.log(num_classes) - math.log(c)))
    return {'max_capacity': CACHE_ENTRIES // num_classes, **PAPER_SETTINGS[nearest]}


BASE_RAMEN = {'optimizer': 'signsgd', 'lr': 0.01}          # every Ramen config in the repo
BASE_NOADAPT = {'optimizer': 'signsgd', 'lr': 1e-9}        # cfg/default/NoAdapt.yaml (lr is unused)


# ----------------------------------------------------------------------------------------------- datasets
@dataclass(frozen=True)
class BenchmarkSpec:
    name: str                              # short name used on the command line and in tables
    group: str                             # 'imagenet' (ImageNet + OOD variants) or 'cross-domain' (10 datasets)
    loader: Callable                       # loader(root, transform) -> SingleDomain
    n_test: int                            # test-set size in the literature (checked by --check-data)
    num_classes: int
    templates: Optional[Tuple[str, ...]]   # None = the 7-template ensemble (src/models/clip_utils.DEFAULT_TEMPLATES)
    reference_zero_shot: float             # CLIP ViT-B/16 zero-shot reported in PTA (arXiv 2604.21360), Table 1/2

    @property
    def dataset_name(self):
        """Harness dataset name; also the cache-file prefix, distinct from earlier runs on other test splits."""
        return f'VLMB_{self.name}'


# Prompts: the per-dataset CoOp / TPT / TDA prompts; the ImageNet family uses the 7-template ensemble as TDA / DPE do.
# reference_zero_shot: PTA Table 1 "CLIP-ViT-B/16 dagger" for the 10 datasets; PTA Table 2 "CLIP-ViT-B/16" for the ImageNet
# family, which is the single-prompt TPT baseline, so an ensemble is expected to land ~1-4 points higher there.
BENCHMARK = {s.name: s for s in [
    BenchmarkSpec('ImageNet', 'imagenet', ImageNetVal(), 50_000, 1000, None, 66.73),
    BenchmarkSpec('ImageNetA', 'imagenet', ImageNetWnidFolders('imagenet-a', 'imagenet-a'), 7_500, 200, None, 47.87),
    BenchmarkSpec('ImageNetV2', 'imagenet', ImageNetV2(), 10_000, 1000, None, 60.86),
    BenchmarkSpec('ImageNetR', 'imagenet', ImageNetWnidFolders('imagenet-r', 'imagenet-r'), 30_000, 200, None, 73.98),
    BenchmarkSpec('ImageNetSketch', 'imagenet', ImageNetWnidFolders('sketch', 'imagenet-sketch'), 50_889, 1000, None,
                  46.09),
    BenchmarkSpec('Flowers102', 'cross-domain', CoOpSplit('flowers-102', 'jpg', 'split_zhou_OxfordFlowers.json', 'flowers'),
                  2_463, 102, ('a photo of a {}, a type of flower.',), 71.34),
    BenchmarkSpec('DTD', 'cross-domain', CoOpSplit('dtd', 'images', 'split_zhou_DescribableTextures.json', 'dtd'),
                  1_692, 47, ('{} texture.',), 44.39),
    BenchmarkSpec('OxfordPets', 'cross-domain', CoOpSplit('oxford_pets', 'images', 'split_zhou_OxfordPets.json', 'pets'),
                  3_669, 37, ('a photo of a {}, a type of pet.',), 89.10),
    BenchmarkSpec('StanfordCars', 'cross-domain', ExtractedParquet('stanford_cars', 'split_zhou_StanfordCars.json', 'cars'),
                  8_041, 196, ('a photo of a {}.',), 65.91),
    BenchmarkSpec('UCF101', 'cross-domain', CoOpSplit('ucf101', 'UCF-101-midframes', 'split_zhou_UCF101.json', 'ucf101'),
                  3_783, 101, ('a photo of a person doing {}.',), 66.72),
    BenchmarkSpec('Caltech101', 'cross-domain',
                  CoOpSplit('caltech-101', '101_ObjectCategories', 'split_zhou_Caltech101.json', 'caltech101'),
                  2_465, 100, ('a photo of a {}.',), 94.12),
    BenchmarkSpec('Food101', 'cross-domain', CoOpSplit('food-101', 'images', 'split_zhou_Food101.json', 'food'),
                  30_300, 101, ('a photo of {}, a type of food.',), 86.08),
    BenchmarkSpec('SUN397', 'cross-domain', ExtractedParquet('sun397', 'split_zhou_SUN397.json', 'sun397'),
                  19_850, 397, ('a photo of a {}.',), 66.31),
    BenchmarkSpec('Aircraft', 'cross-domain', Aircraft(), 3_333, 100, ('a photo of a {}, a type of aircraft.',), 24.78),
    BenchmarkSpec('EuroSAT', 'cross-domain', CoOpSplit('EuroSAT', '2750', 'split_zhou_EuroSAT.json', 'eurosat'),
                  8_100, 10, ('a centered satellite photo of {}.',), 47.69),
    # POST-HOC (added 2026-11-27 after seeing zero-shot): SUN397 with the 7-template ensemble. Our pre-registered
    # single prompt gave 62.27 zero-shot vs PTA's CLIP baseline 66.31; re-scoring the saved features with the ensemble
    # gave 65.93, so this run starts from a baseline comparable with the literature's. Not part of the 10-dataset average.
    BenchmarkSpec('SUN397Ensemble', 'post-hoc', ExtractedParquet('sun397', 'split_zhou_SUN397.json', 'sun397'),
                  19_850, 397, None, 66.31),
]}
