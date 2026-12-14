"""
Cached CLIP ViT-B/16 features, labels and predictions for the ImageNet family on one 1,000-class head (offline, no GPU).

    from data import ImageNetView, VIEWS
    v = ImageNetView('ImageNetC5K')            # 15 corruptions x 5,000 images, severity 5
    v.cos                                       # (n, 1000) cosine z_i . w_c, zero-shot
    v.zs_pred, v.ramen_pred[0]                  # zero-shot argmax, cached Ramen (seed 0) prediction, same row order
    v.rows('frost')                             # boolean mask of one domain
    v.sanity()                                  # argmax of saved features vs the cached NoAdapt predictions

All three views use the same text head: the 1,000 ImageNet class names (sorted wnids, ImageNet-C classnames.txt) with
the repo's default template ensemble. It is cached by the 2026-11-21 hubness experiment, and argmax z.W reproduces every
view's cached NoAdapt prediction up to fp16 ties (checked in `sanity`). Rows are in the seed-0 stream order of the cached
NoAdapt run; Ramen runs for other seeds are re-aligned by (domain_idx, sample_idx). Labels are used for description
only: nothing here is a method.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(ROOT, 'new_experiments', 'results')
TEXT_HEAD = os.path.join(ROOT, 'new_experiments', '2026-11-21_hubness', 'results', 'ImageNetC5K_text_features.npy')
CLASSNAMES = os.path.expanduser('~/data/corruption/ImageNet-C/classnames.txt')
sys.path.insert(0, os.path.join(ROOT, 'src'))

from datasets.corruption.utils import read_classnames  # noqa: E402  (read-only repo helper)

KEY = 10**7
# view -> (cache prefix, Ramen seeds cached with bs100, short label)
VIEWS = {
    'ImageNet': ('VLMB_ImageNet', (0,), 'clean ImageNet val'),
    'ImageNetC5K': ('ImageNetC5K', (0, 1, 2, 3, 4), 'ImageNet-C 5K, severity 5'),
    'ImageNetVariants': ('ImageNetVariants', (0,), 'ImageNet-R / A / Sketch'),
}


def class_names():
    names = read_classnames(CLASSNAMES)
    return np.array([names[w] for w in sorted(names)])


def text_head():
    W = np.load(TEXT_HEAD).astype(np.float32)
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def _cache(prefix, seed, run):
    return os.path.join(RESULTS, f'{prefix}_clip_vitbase16_mixed_nall_bs100_s{seed}_{run}')


class ImageNetView:
    """One cached test set: zero-shot features and cosines, labels, domains, zero-shot and Ramen predictions."""

    def __init__(self, view):
        self.view = view
        self.prefix, self.seeds, self.label_text = VIEWS[view]
        base = _cache(self.prefix, 0, 'NoAdapt')
        self.df = pd.read_pickle(base + '.pkl')
        assert (self.df.position.values == np.arange(len(self.df))).all()
        Z = np.load(base + '_feats.npy').astype(np.float32)
        self.Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        self.W = text_head()
        self.names = class_names()
        self.C = len(self.W)
        self.cos = self.Z @ self.W.T
        self.label = self.df.label.values
        self.domain = self.df.domain.astype(str).values
        self.domains = list(self.df.domain.cat.categories)
        self.cached_zs_pred = self.df.pred.values
        self.zs_pred = self.cos.argmax(1)  # analysis uses the feature argmax so that ranks and predictions agree
        self.ramen_pred = {s: self._aligned(_cache(self.prefix, s, 'Ramen') + '.pkl') for s in self.seeds}

    def _aligned(self, path):
        r = pd.read_pickle(path)
        key = pd.Series(r.pred.values, index=r.domain_idx.values * KEY + r.sample_idx.values)
        return key.loc[self.df.domain_idx.values * KEY + self.df.sample_idx.values].values

    def rows(self, domain=None):
        return np.ones(len(self.df), bool) if domain is None else self.domain == domain

    def sanity(self):
        """Feature argmax vs cached NoAdapt prediction: agreement, #differing rows, largest top-2 cosine gap among them."""
        diff = self.zs_pred != self.cached_zs_pred
        top2 = np.sort(self.cos[diff], axis=1)[:, -2:]
        gap = float((top2[:, 1] - top2[:, 0]).max() * 100) if diff.any() else 0.0
        ramen_acc = {s: float((p == self.label).mean() * 100) for s, p in self.ramen_pred.items()}
        return dict(view=self.view, images=len(diff), agree_pct=100 * (1 - diff.mean()), differ=int(diff.sum()),
                    max_gap_logit_units=gap, ramen_acc=ramen_acc)
