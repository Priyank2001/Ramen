"""Dataset registry for the all-dataset DINOv2 push run: the harness's datasets, FGVC-Aircraft and ImageNet-V2.

Usage:
    from dpa_datasets import EXPERIMENT_CLASSES
    exp = EXPERIMENT_CLASSES['ImageNetV2'](data_root=..., model='clip_vitbase16', tta_mode='mixed', batch_size=100, ...)

ImageNet-V2 (matched-frequency, 10,000 images, 1,000 classes) is new here: folders 0..999 are the ImageNet class index
in sorted-wnid order, the same order as ImageNetVariants / ImageNet-C classnames.txt, so the class names are shared.
Its cache configs are read from cfg/ImageNetVariants (the repo's 1,000-class ImageNet settings, untuned for V2).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
sys.path.insert(0, NEW_EXP)
sys.path.insert(0, os.path.join(NEW_EXP, '2026-11-20_aircraft_flowers'))

from ramen_analysis import EXPERIMENTS, DomainNetExperiment  # noqa: E402  (also puts src/ on sys.path)
from fine_grained_experiment import AircraftExperiment  # noqa: E402
from fine_grained_loaders import ListedImages  # noqa: E402
from datasets.corruption.utils import read_classnames  # noqa: E402


class ImageNetV2:
    """ImageNet-V2 matched-frequency as one domain: root/imagenetv2/imagenetv2-matched-frequency-format-val/<idx>/*."""
    FOLDER = os.path.join('imagenetv2', 'imagenetv2-matched-frequency-format-val')

    def __init__(self, root, transform=None):
        classnames = read_classnames(os.path.join(root, 'corruption', 'ImageNet-C', 'classnames.txt'))
        wnids = sorted(classnames)
        base = os.path.join(root, self.FOLDER)
        samples = []
        for name in sorted(os.listdir(base), key=int):
            d = os.path.join(base, name)
            samples += [(os.path.join(d, f), int(name)) for f in sorted(os.listdir(d))]
        self.environments = ['imagenet_v2']
        self.datasets = [ListedImages(samples, transform)]
        self.classes = [classnames[w] for w in wnids]
        self.num_classes = len(wnids)

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


class ImageNetV2Experiment(DomainNetExperiment):
    """ImageNet-V2 on the harness; configs from cfg/ImageNetVariants (same 1,000-class ImageNet cache settings)."""
    dataset_name = 'ImageNetV2'
    default_model = 'clip_vitbase16'
    cfg_source = 'ImageNetVariants'

    def _build_datasets(self, preprocess):
        ds = ImageNetV2(root=self.data_root, transform=preprocess)
        if self.n_per_domain:
            import numpy as np
            rng = np.random.default_rng(self.seed)
            d = ds.datasets[0]
            self._keep_samples(d, np.sort(rng.choice(len(d), min(self.n_per_domain, len(d)), replace=False)))
        return ds

    def _load_cfg(self, algo):
        name, self.dataset_name = self.dataset_name, self.cfg_source
        try:
            return super()._load_cfg(algo)
        finally:
            self.dataset_name = name


EXPERIMENT_CLASSES = {**EXPERIMENTS, 'Aircraft': AircraftExperiment, 'ImageNetV2': ImageNetV2Experiment}
