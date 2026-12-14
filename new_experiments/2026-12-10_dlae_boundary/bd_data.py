"""Cached inputs of the boundary analysis: exact adapted / zero-shot logits of every image (CPU only, read-only).

Usage:
    from bd_data import DATASETS, CachedLogits
    data = CachedLogits('ImageNetC5K')
    frame = data.frame()                 # one row per image, stream order: label, domain, batch, Ramen / NoAdapt preds
    s = data.logits('Ramen')             # (N, C) float32, s_ic = 100 * z~_i . w_c (Ramen's adapted feature)
    s0 = data.logits('NoAdapt')          # (N, C) zero-shot logits, same rows
    W = data.text_head                   # (C, D) the head Ramen classifies with
    names = data.class_names()           # display only

Inputs (October 3090 cache, seed 0, read-only): ../results/<ds>_<model>_mixed_nall_bs100_s0_{Ramen,NoAdapt}{.pkl,_feats.npy}
and the text heads cached by ../2026-11-21_hubness/results/<ds>_text_features.npy. The harness stores, for Ramen, the
feature its final prediction is made from (after the per-sample step), so 100 * feats @ W.T are Ramen's output logits
(`CLIPModelForBySampleTTA.classify`). Both are stored at fp16 precision, so argmax ties can differ on a handful of
images: `sanity()` counts them.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, 'new_experiments', 'results')
TEXT = os.path.join(ROOT, 'new_experiments', '2026-11-21_hubness', 'results')
DATA_ROOT = os.path.expanduser('~/data')

# model, noise floor (2 x range of Ramen accuracy over seeds 0-4, domain-averaged, 3090 cache),
# pre-registered DLAE alpha (README), label for tables
DATASETS = {
    'CIFAR10C': dict(model='clip_vitbase32', floor=0.31, alpha=1.0, label='CIFAR-10-C'),
    'CIFAR100C': dict(model='clip_vitbase16', floor=0.21, alpha=1.0, label='CIFAR-100-C'),
    'ImageNetC5K': dict(model='clip_vitbase16', floor=0.54, alpha=0.8, label='ImageNet-C 5K'),
    'DomainNet': dict(model='clip_vitbase32', floor=0.11, alpha=1.0, label='DomainNet'),
    'EuroSAT': dict(model='clip_vitbase16', floor=1.51, alpha=1.0, label='EuroSAT'),
}
SWEEP_ALPHAS = (0.5, 0.8, 1.0, 2.0, 3.2)
SOURCES = ('Ramen', 'NoAdapt')


class CachedLogits:
    """Seed-0 Ramen and NoAdapt caches of one dataset, as exact logits aligned by stream position."""

    def __init__(self, dataset, seed=0, results_dir=RESULTS, text_dir=TEXT, limit=None):
        self.dataset, self.seed, self.limit = dataset, seed, limit
        self.spec = DATASETS[dataset]
        self.prefix = os.path.join(results_dir, f"{dataset}_{self.spec['model']}_mixed_nall_bs100_s{seed}_")
        # Stored as Ramen used it (not renormalised): the argmax check in sanity() depends on it
        self.text_head = np.load(os.path.join(text_dir, f'{dataset}_text_features.npy')).astype(np.float32)
        self.num_classes = self.text_head.shape[0]

    def _rows(self):
        return slice(None, self.limit)

    def _pkl(self, name):
        return pd.read_pickle(self.prefix + name + '.pkl').iloc[self._rows()].reset_index(drop=True)

    def frame(self):
        """One row per image in stream order: position, batch, domain, label, cached Ramen / NoAdapt predictions."""
        ramen, zs = self._pkl('Ramen'), self._pkl('NoAdapt')
        assert (ramen['position'].to_numpy() == np.arange(len(ramen))).all(), 'Ramen cache not in stream order'
        # NoAdapt ran with the same seed and loader, so it saw the same stream; check rather than assume
        assert (zs['domain_idx'].to_numpy() == ramen['domain_idx'].to_numpy()).all()
        assert (zs['sample_idx'].to_numpy() == ramen['sample_idx'].to_numpy()).all()
        out = ramen[['position', 'batch', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        out['ramen_pred'] = ramen['pred'].to_numpy()
        out['zs_pred'] = zs['pred'].to_numpy()
        return out

    def logits(self, source, chunk=100):
        """(N, C) logits 100 * feats @ W.T of `source` ('Ramen' = adapted, 'NoAdapt' = zero-shot), returned as float32.

        Computed the way the model did it: fp16 matmul on the GPU in batches of 100 (the stream's batches), then
        * 100 in fp16. fp16 rounding (resolution ~0.016 at a logit of 30) makes the top two classes tie or swap on
        ~1% of images: fp32 logits disagree with the cached predictions on 0.3-0.6% of images, fp16 in 50k chunks
        on 0.16-0.34% of CIFAR-100-C (accumulation order), fp16 in batches of 100 on none (checked 2026-12-10).
        """
        import torch
        assert source in SOURCES, source
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        feats = np.load(self.prefix + source + '_feats.npy', mmap_mode='r')[self._rows()]
        W = torch.from_numpy(self.text_head).to(device).half()
        out = np.empty((len(feats), self.num_classes), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, len(feats), chunk):
                x = torch.from_numpy(np.array(feats[a:a + chunk], dtype=np.float16)).to(device)
                out[a:a + chunk] = (100.0 * x @ W.T).float().cpu().numpy()
        return out

    def class_names(self):
        """Class names in label order, reproducing the dataset classes' own ordering (display only)."""
        if ROOT + '/src' not in sys.path:
            sys.path.insert(0, os.path.join(ROOT, 'src'))
        if self.dataset in ('CIFAR10C', 'CIFAR100C'):
            from datasets.corruption.CIFAR10C import CIFAR10C
            from datasets.corruption.CIFAR100C import CIFAR100C
            holder = SimpleNamespace()
            {'CIFAR10C': CIFAR10C, 'CIFAR100C': CIFAR100C}[self.dataset].set_classes(holder)
            names = holder.classes
        elif self.dataset == 'ImageNetC5K':
            from datasets.corruption.utils import main_corruptions, read_classnames
            root = os.path.join(DATA_ROOT, 'corruption', 'ImageNet-C')
            folders = sorted(os.listdir(os.path.join(root, main_corruptions[-1], '5')))
            lookup = read_classnames(os.path.join(root, 'classnames.txt'))
            names = [lookup[f] for f in folders]
        elif self.dataset == 'DomainNet':
            root = os.path.join(DATA_ROOT, 'domainbed', 'domain_net')
            domain = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))[-1]
            names = sorted(os.listdir(os.path.join(root, domain)))
        elif self.dataset == 'EuroSAT':
            from datasets.eurosat import EUROSAT_CLASSNAMES
            names = [EUROSAT_CLASSNAMES[f] for f in sorted(os.listdir(os.path.join(DATA_ROOT, 'EuroSAT', '2750')))]
        else:
            raise KeyError(self.dataset)
        assert len(names) == self.num_classes, (len(names), self.num_classes)
        return list(names)
