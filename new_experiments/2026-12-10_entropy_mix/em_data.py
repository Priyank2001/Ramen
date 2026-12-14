"""Cached zero-shot / Ramen softmax pairs (read-only, CPU).

Usage:
    from em_data import DATASETS, PredictionPair
    pair = PredictionPair('CIFAR10C', seed=1)
    frame, p0, p1 = pair.load()     # frame: label, domain per image (Ramen stream order); p0, p1: (N, C) float32

NoAdapt is seed-independent, so for seeds whose NoAdapt softmax is not cached, the seed-0 NoAdapt rows are re-ordered
into that seed's stream by (domain_idx, sample_idx).
"""
import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
DATASETS = {  # model, noise floor (2 x range of cached Ramen over seeds 0-4, domain-averaged)
    'CIFAR10C': ('clip_vitbase32', 0.31), 'CIFAR100C': ('clip_vitbase16', 0.21),
    'ImageNetC5K': ('clip_vitbase16', 0.54), 'DomainNet': ('clip_vitbase32', 0.11),
    'EuroSAT': ('clip_vitbase16', 1.51), 'ImageNetVariants': ('clip_vitbase16', 0.48),
}


class PredictionPair:
    def __init__(self, dataset, seed=0, results_dir=RESULTS):
        self.dataset, self.seed = dataset, seed
        self.model, self.floor = DATASETS[dataset]
        self.results_dir = results_dir

    def _prefix(self, seed):
        return os.path.join(self.results_dir, f'{self.dataset}_{self.model}_mixed_nall_bs100_s{seed}_')

    def available(self):
        return os.path.exists(self._prefix(self.seed) + 'Ramen_probs.npy')

    def load(self):
        pre = self._prefix(self.seed)
        ramen = pd.read_pickle(pre + 'Ramen.pkl')
        p1 = np.load(pre + 'Ramen_probs.npy', mmap_mode='r')
        if os.path.exists(pre + 'NoAdapt_probs.npy'):
            zs = pd.read_pickle(pre + 'NoAdapt.pkl')
            p0 = np.load(pre + 'NoAdapt_probs.npy', mmap_mode='r')
            assert (zs['sample_idx'].to_numpy() == ramen['sample_idx'].to_numpy()).all()
            assert (zs['domain_idx'].to_numpy() == ramen['domain_idx'].to_numpy()).all()
        else:  # re-order the seed-0 NoAdapt rows into this seed's stream
            zs0 = pd.read_pickle(self._prefix(0) + 'NoAdapt.pkl')
            key0 = pd.Series(np.arange(len(zs0)), index=pd.MultiIndex.from_arrays([zs0.domain_idx, zs0.sample_idx]))
            assert key0.index.is_unique
            rows = key0.loc[list(zip(ramen.domain_idx, ramen.sample_idx))].to_numpy()
            p0 = np.load(self._prefix(0) + 'NoAdapt_probs.npy', mmap_mode='r')[np.sort(rows)][np.argsort(np.argsort(rows))]
            assert (zs0['label'].to_numpy()[rows] == ramen['label'].to_numpy()).all(), 're-ordered labels differ'
        frame = ramen[['domain', 'label', 'pred']].rename(columns={'pred': 'ramen_pred'}).reset_index(drop=True)
        return frame, p0, p1
