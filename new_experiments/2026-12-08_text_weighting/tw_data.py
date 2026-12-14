"""
Zero-shot stream data for the offline text-weighting screens (cached results only, nothing is run).

    s = ZeroShotStream('ImageNetC5K')        # seed 0 stream order (from the cached Ramen run)
    s.logp      (n, C) float32 torch, log zero-shot probabilities, row i = stream position i
    s.label, s.pred, s.domain, s.batch       (n,) numpy
    s.T         (C, D) float32 torch, L2-normalised class text embeddings (the head Ramen classifies with)
    s.first_batch  (C,) numpy: first batch in which some image is filed into class c's queue (inf if never)

Ramen writes every image into the queue of its zero-shot prediction before retrieval, and the model is reset after
every batch, so the queue of class c is non-empty for every query in batch t >= first_batch[c]. That is all the
class-level screens need from the memory.
"""
import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')
TEXT = os.path.join(HERE, '..', '2026-11-21_hubness', 'results')  # read-only: text heads cached by that experiment
MODEL = {'ImageNetC5K': 'clip_vitbase16', 'DomainNet': 'clip_vitbase32', 'ImageNetVariants': 'clip_vitbase16',
         'CIFAR100C': 'clip_vitbase16', 'EuroSAT': 'clip_vitbase16'}
KEY = 10**7
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def cache_path(dataset, seed, name):
    return os.path.join(RESULTS, f'{dataset}_{MODEL[dataset]}_mixed_nall_bs100_s{seed}_{name}')


class ZeroShotStream:
    """Cached zero-shot outputs of one dataset, aligned to the stream order of the cached Ramen run of `seed`."""

    def __init__(self, dataset, seed=0, device=DEVICE):
        self.dataset, self.seed = dataset, seed
        ramen = pd.read_pickle(cache_path(dataset, seed, 'Ramen') + '.pkl')
        assert (ramen.position.values == np.arange(len(ramen))).all()
        zs = pd.read_pickle(cache_path(dataset, 0, 'NoAdapt') + '.pkl')  # NoAdapt is seed-independent
        probs = np.load(cache_path(dataset, 0, 'NoAdapt') + '_probs.npy', mmap_mode='r')
        row = pd.Series(np.arange(len(zs)), index=zs.domain_idx.values * KEY + zs.sample_idx.values)
        rows = row.loc[ramen.domain_idx.values * KEY + ramen.sample_idx.values].values

        self.df = ramen[['batch', 'domain_idx', 'domain', 'sample_idx', 'label']].reset_index(drop=True)
        self.label = ramen.label.values
        self.domain = ramen.domain_idx.values
        self.domain_names = dict(zip(ramen.domain_idx, ramen.domain))
        self.batch = ramen.batch.values
        self.pred = zs.pred.values[rows]
        p = torch.from_numpy(np.ascontiguousarray(np.asarray(probs)[rows], dtype=np.float32))
        self.logp = p.clamp_min(1e-30).log().to(device)  # 1e-30 floor: a few fp32 probabilities underflow to 0
        self.T = torch.tensor(self._text_head(dataset), device=device)
        self.n, self.C = self.logp.shape
        self.correct = self.pred == self.label

        first = np.full(self.C, np.inf)
        np.minimum.at(first, self.pred, self.batch.astype(float))
        self.first_batch = first

    @staticmethod
    def _text_head(dataset):
        W = np.load(os.path.join(TEXT, f'{dataset}_text_features.npy')).astype(np.float32)
        return W / np.linalg.norm(W, axis=1, keepdims=True)

    def sanity(self):
        """Checks the alignment: argmax of the cached probs == cached NoAdapt prediction, and the zero-shot accuracy."""
        agree = (self.logp.argmax(1).cpu().numpy() == self.pred).mean()
        return {'rows': self.n, 'classes': self.C, 'argmax == cached pred': agree,
                'zero-shot correct': int(self.correct.sum()), 'zero-shot acc %': 100 * self.correct.mean()}

    def nonempty(self, sl):
        """(len(sl), C) bool: class queues that are non-empty when the images in slice `sl` retrieve."""
        fb = torch.tensor(self.first_batch, device=self.logp.device)
        b = torch.tensor(self.batch[sl], device=self.logp.device, dtype=fb.dtype)
        return fb[None, :] <= b[:, None]
