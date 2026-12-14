"""DLAE's boundary-point rule (dynamic logit adjustment + `doubt` flag), ported, and count-matched controls.

Usage:
    from bd_rule import DynamicLogitAdjustment, DLAEBoundary, MarginMatched, RandomMatched
    table = DynamicLogitAdjustment(num_classes=C, alpha=0.8).run(logits)   # one row per image, stream order
    b = DLAEBoundary().flag(table)                      # bool (N,): top-1 flips under the adjustment
    m = MarginMatched(int(b.sum())).flag(table)         # same count, smallest top-1 - top-2 logit margin
    r = RandomMatched(int(b.sum()), seed=0).flag(table)

Port of github.com/whynotcooper/Dynamic-Logits-Adjustment-and-Exploration-for-Test-Time-Adaptation-in-Vision-Language-Models
(read 2026-12-10), single-image branch:
    utils.exp_decay / utils.logits_adjustment   ->  s' = s * exp(-alpha * (1 - delta) * pi)
    utils.get_clip_logits (else branch)          ->  pred2 = argmax s, delta = p[pred2] - conf_mean[pred2],
                                                     pred = argmax s', doubt = pred != pred2
    main_dlae.run_test_dlae                      ->  counter (init 1) / count (init C) and conf_counter updated
                                                     with the *adjusted* prediction and its adjusted confidence
Differences from DLAE: it is driven by Ramen's (or zero-shot) logits instead of DLAE's own adapted text head, runs in
float64 instead of fp16 autocast, and nothing is cached or trained: only the flag and the adjusted prediction are kept.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class DynamicLogitAdjustment:
    """Running class-frequency prior + confidence memory of DLAE, applied to a stream of logits one image at a time."""

    def __init__(self, num_classes, alpha):
        self.num_classes, self.alpha = num_classes, float(alpha)
        self.reset()

    def reset(self):
        self.count = np.ones(self.num_classes)           # DLAE Init_counter: ones
        self.total = float(self.num_classes)             # DLAE count = tensor(cache_size)
        self.conf_mean = np.zeros(self.num_classes)      # DLAE conf_counter
        self.conf_n = np.zeros(self.num_classes)         # DLAE conf_count

    @staticmethod
    def _top_conf(s, top):
        """softmax(s)[top] for top = argmax s, without forming the full softmax."""
        return 1.0 / np.exp(s - s[top]).sum()

    def step(self, s):
        """Adjust one image's logits, update the state, return (pred_raw, pred_adj, delta, pi_raw, pi_adj, conf_raw, conf_adj)."""
        pred_raw = int(s.argmax())
        conf_raw = self._top_conf(s, pred_raw)
        delta = conf_raw - self.conf_mean[pred_raw]
        prior = self.count / self.total
        adjusted = s * np.exp(-self.alpha * (1.0 - delta) * prior)
        pred_adj = int(adjusted.argmax())
        conf_adj = self._top_conf(adjusted, pred_adj)
        pi_raw, pi_adj = prior[pred_raw], prior[pred_adj]
        # State update with the adjusted prediction, in DLAE's order: counter, count, then mean confidence
        self.count[pred_adj] += 1
        self.total += 1
        self.conf_mean[pred_adj] = (self.conf_mean[pred_adj] * self.conf_n[pred_adj] + conf_adj) / (self.conf_n[pred_adj] + 1)
        self.conf_n[pred_adj] += 1
        return pred_raw, pred_adj, delta, pi_raw, pi_adj, conf_raw, conf_adj

    def run(self, logits):
        """Run over (N, C) logits in stream order; one row per image. Resets the state first."""
        self.reset()
        logits = np.asarray(logits, dtype=np.float64)
        rows = np.empty((len(logits), 7))
        for i, s in enumerate(logits):
            rows[i] = self.step(s)
        out = pd.DataFrame(rows, columns=['pred_raw', 'pred_adj', 'delta', 'pi_raw', 'pi_adj', 'conf_raw', 'conf_adj'])
        out[['pred_raw', 'pred_adj']] = out[['pred_raw', 'pred_adj']].astype(np.int64)
        out['boundary'] = out['pred_adj'] != out['pred_raw']
        top2 = -np.partition(-logits, 1, axis=1)[:, :2]
        out['margin'] = top2[:, 0] - top2[:, 1]
        out['runner_up'] = _runner_up(logits)
        return out


def _runner_up(logits, chunk=20_000):
    """Second-largest class per row, chunked (argsort of a 600k x 345 array is slow and large)."""
    out = np.empty(len(logits), dtype=np.int64)
    for a in range(0, len(logits), chunk):
        block = logits[a:a + chunk]
        top2 = np.argpartition(-block, 1, axis=1)[:, :2]
        first = np.take_along_axis(block, top2, axis=1)
        out[a:a + chunk] = np.where(first[:, 0] >= first[:, 1], top2[:, 1], top2[:, 0])
    return out


def semantic_consistency(text_head, a, b):
    """kappa = cos(w_a, w_b) per image: how close in text space the two classes of a boundary point are."""
    W = text_head / np.linalg.norm(text_head, axis=1, keepdims=True)
    return np.einsum('nd,nd->n', W[a], W[b])


class BoundarySelector(ABC):
    """Picks a set of images from a DynamicLogitAdjustment table."""

    name = None

    @abstractmethod
    def flag(self, table):
        """bool array, one entry per row of `table`."""


class DLAEBoundary(BoundarySelector):
    """DLAE's `doubt` flag: the top-1 class changes under the dynamic logit adjustment."""

    name = 'DLAE boundary'

    def flag(self, table):
        return table['boundary'].to_numpy()


class MarginMatched(BoundarySelector):
    """Control: the n images with the smallest top-1 minus top-2 logit margin (plain margin test, same count)."""

    name = 'margin-matched'

    def __init__(self, n):
        self.n = int(n)

    def flag(self, table):
        out = np.zeros(len(table), dtype=bool)
        out[np.argsort(table['margin'].to_numpy(), kind='stable')[:self.n]] = True
        return out


class RandomMatched(BoundarySelector):
    """Control: n images drawn uniformly at random (same count)."""

    name = 'random-matched'

    def __init__(self, n, seed=0):
        self.n, self.seed = int(n), seed

    def flag(self, table):
        out = np.zeros(len(table), dtype=bool)
        out[np.random.default_rng(self.seed).choice(len(table), size=self.n, replace=False)] = True
        return out
