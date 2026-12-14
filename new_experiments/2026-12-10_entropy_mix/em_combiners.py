"""Final-prediction rules over the softmax pair (p0 = zero-shot, p1 = after Ramen's step). One class per rule.

Usage:
    from em_combiners import EntropyMix, MinEntropy, ConstantMix, RamenOnly
    pred, w1 = EntropyMix(T=1.0)(p0, p1)        # argmax of w0 p0 + w1 p1, and the per-image weight on p1

Every rule is label-free and returns (prediction (n,), weight on p1 (n,)).
"""
import numpy as np


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-38))).sum(1)


class RamenOnly:
    name = 'ramen'

    def __call__(self, p0, p1):
        return p1.argmax(1), np.ones(len(p1), np.float32)


class EntropyMix:
    """w_k proportional to exp(-H(p_k) / T), normalised over k in {0, 1}."""

    def __init__(self, T=1.0):
        self.T = T
        self.name = 'ent_mix' if T == 1.0 else f'ent_mix_T{T:g}'

    def weights(self, p0, p1):
        # w1 = sigmoid((H0 - H1) / T)
        return 1.0 / (1.0 + np.exp(-(entropy(p0) - entropy(p1)) / self.T))

    def __call__(self, p0, p1):
        w1 = self.weights(p0, p1)[:, None]
        return ((1 - w1) * p0 + w1 * p1).argmax(1), w1[:, 0]


class MinEntropy:
    """The lower-entropy prediction of the two (EntropyMix with T -> 0)."""
    name = 'min_ent'

    def __call__(self, p0, p1):
        use1 = entropy(p1) <= entropy(p0)
        return np.where(use1, p1.argmax(1), p0.argmax(1)), use1.astype(np.float32)


class ConstantMix:
    """Control: one weight for every image (set to the mean w1 of an EntropyMix run on the same stream)."""

    def __init__(self, w1, name='const_mix'):
        self.w1, self.name = float(w1), name

    def __call__(self, p0, p1):
        return ((1 - self.w1) * p0 + self.w1 * p1).argmax(1), np.full(len(p1), self.w1, np.float32)
