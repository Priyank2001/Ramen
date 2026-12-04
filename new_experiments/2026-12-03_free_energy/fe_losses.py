"""
Per-sample losses whose gradient Ramen could store as its cache value (strategy objects, no state).

Every loss maps logits s (B, C) to ONE scalar, the SUM over images of a per-image term, so that the by-sample
LayerNorm trick gives row b of the gradient = gradient of image b's own term (as Ramen's
softmax_entropy(..., reduction='sum')).

    from fe_losses import LOSSES
    loss = LOSSES['free_energy']
    loss(logits).backward()          # then model.get_by_sample_grad()

Losses (s_i = 100 z_i^T W, p_i = softmax(s_i), C classes):
    entropy             H(p_i) = -sum_c p_ic log p_ic                 Ramen's own loss (src/methods/Ramen.py)
    free_energy         E(s_i) = -logsumexp_c s_ic                    JEM: -log p(x) up to a constant
    centred_free_energy E(s_i) + mean_c s_ic                          same, minus the logit shift shared by all
                                                                       classes (the mean text-embedding direction)
    pseudo_label_ce     CE(s_i, argmax_c s_ic)                         reference: sharpen the zero-shot top-1

Logit-space gradients (what each loss asks of class c, before the feature Jacobian):
    entropy    dH/ds_c   = -p_c (log p_c + H)
    free       dE/ds_c   = -p_c
    centred    dE_c/ds_c = -(p_c - 1/C)
    pseudo CE  = p_c - 1[c = argmax]
Run this file to check them against autograd.
"""
import torch
import torch.nn.functional as F

from methods.losses import softmax_entropy  # src/ is on sys.path once ramen_analysis is imported


class EntropyLoss:
    """Ramen's value loss, bit for bit (same function, same dtype handling)."""
    name = 'entropy'

    def __call__(self, logits):
        return softmax_entropy(logits, reduction='sum')


class FreeEnergyLoss:
    """E(s) = -logsumexp(s). Minimising it raises every logit in proportion to its probability."""
    name = 'free_energy'

    def __call__(self, logits):
        return -torch.logsumexp(logits.float(), dim=1).sum()


class CentredFreeEnergyLoss:
    """E(s) + mean_c(s): the classifier is unchanged by a per-image logit shift, so this removes only the push along
    the mean text embedding, which raises all logits together and is the same for every image."""
    name = 'centred_free_energy'

    def __call__(self, logits):
        s = logits.float()
        return (s.mean(dim=1) - torch.logsumexp(s, dim=1)).sum()


class PseudoLabelCELoss:
    """CE toward the zero-shot prediction (the `pv_zs` value of 2026-11-04_pseudo_label_values, a known null)."""
    name = 'pseudo_label_ce'

    def __call__(self, logits):
        s = logits.float()
        return F.cross_entropy(s, s.argmax(dim=1).detach(), reduction='sum')


LOSSES = {cls.name: cls() for cls in (EntropyLoss, FreeEnergyLoss, CentredFreeEnergyLoss, PseudoLabelCELoss)}


def _check_logit_gradients():
    torch.manual_seed(0)
    s = (torch.randn(8, 50) * 5).requires_grad_(True)
    p = s.softmax(1)
    expected = {
        'entropy': -p * (p.log() + (-(p * p.log()).sum(1, keepdim=True))),
        'free_energy': -p,
        'centred_free_energy': -(p - 1 / s.shape[1]),
        'pseudo_label_ce': p - F.one_hot(s.argmax(1), s.shape[1]),
    }
    for name, loss in LOSSES.items():
        g, = torch.autograd.grad(loss(s), s)
        err = (g - expected[name].detach()).abs().max().item()
        print(f'{name:22s} max |autograd - analytic| = {err:.2e}')
        assert err < 1e-5, name


if __name__ == '__main__':
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
    _check_logit_gradients()
