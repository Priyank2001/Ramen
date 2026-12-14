"""
Class weightings alpha_ic and the variance-preconditioned push vector of ClassStats-RAMEN-PTA.

    w = MahalanobisWeighting(beta=0.01)                    # the spec: alpha = softmax_c(-beta * d_Mah)
    alpha = w.weights(stats, WeightContext(z, m_star))      # (B, C), rows sum to 1
    g_push = preconditioned_push(stats, alpha, m_star)      # (B, P) = m_i / (sqrt(V_i) + eps), |g_push| <= 1 per coord
    g_push = fisher(g_push, stats)                          # optional (--use_fisher): rescale the final norm layer

Weightings:
- MahalanobisWeighting       softmax(-beta d)                        (spec, step 3)
- GaussianLogLikWeighting    softmax(-beta/2 (d + sum_h log var))    (added: the diagonal-Gaussian log-likelihood; without
                             the log-det term a class whose variance is still at its init value 1 has a tiny d and
                             attracts the weight, see README)
- PermutedWeighting          MATCHED RANDOM CONTROL: the base weights of each row, shuffled across classes
- OracleTrueClassWeighting   ORACLE (uses true labels): alpha = one-hot(y_i)
"""
import torch


class WeightContext:
    def __init__(self, z, m_star, labels=None, gen=None):
        self.z = z                # (B, D) unit-norm zero-shot features
        self.m_star = m_star      # (B, C) sub-prototype routed to, per class
        self.labels = labels      # ORACLE: true labels, only for OracleTrueClassWeighting
        self.gen = gen            # torch.Generator (CPU) for the permutation control


class ClassWeighting:
    def weights(self, stats, ctx):
        raise NotImplementedError


class MahalanobisWeighting(ClassWeighting):
    def __init__(self, beta):
        self.beta = float(beta)

    def weights(self, stats, ctx):
        return torch.softmax(-self.beta * stats.mahalanobis(ctx.z, ctx.m_star), dim=1)


class GaussianLogLikWeighting(ClassWeighting):
    def __init__(self, beta):
        self.beta = float(beta)

    def weights(self, stats, ctx):
        nll = 0.5 * (stats.mahalanobis(ctx.z, ctx.m_star) + stats.log_det(ctx.m_star))
        return torch.softmax(-self.beta * nll, dim=1)


class PermutedWeighting(ClassWeighting):
    """MATCHED RANDOM CONTROL: same multiset of weights per row (same entropy / N_eff), assigned to random classes."""

    def __init__(self, base):
        self.base = base

    def weights(self, stats, ctx):
        a = self.base.weights(stats, ctx)
        perm = torch.argsort(torch.rand(a.shape, generator=ctx.gen), dim=1).to(a.device)
        return a.gather(1, perm)


class OracleTrueClassWeighting(ClassWeighting):
    """ORACLE (uses true labels): all weight on the true class's statistics."""

    def weights(self, stats, ctx):
        if ctx.labels is None:
            raise ValueError('OracleTrueClassWeighting needs true labels')
        a = torch.zeros((ctx.z.shape[0], stats.C), device=ctx.z.device)
        return a.scatter_(1, ctx.labels.view(-1, 1), 1.0)


def build_weighting(kind, beta=None):
    if kind == 'mah':
        return MahalanobisWeighting(beta)
    if kind == 'gll':
        return GaussianLogLikWeighting(beta)
    if kind == 'perm_mah':
        return PermutedWeighting(MahalanobisWeighting(beta))
    if kind == 'perm_gll':
        return PermutedWeighting(GaussianLogLikWeighting(beta))
    if kind == 'oracle':
        return OracleTrueClassWeighting()
    raise ValueError(kind)


def preconditioned_push(stats, alpha, m_star):
    """g_push = m_i / (sqrt(V_i) + eps), m_i = sum_c alpha_ic gbar_c,m*, V_i = sum_c alpha_ic v_c,m*."""
    g1, g2 = stats.moments(alpha, m_star)
    return g1 / (torch.sqrt(g2) + stats.eps)


class FisherScaler:
    """--use_fisher: rescale the final norm layer's part of the push by the softmax-normalised Fisher ratio.

    The ratio r_h lives in the D-dim output space (after CLIP's projection), the final LayerNorm (ln_post) in the
    width-dim space before it, so softmax(r) is mapped back through |proj| (width x D) and rescaled to mean 1:
        s = |proj| softmax(r);  s <- s / mean(s);  push[:, ln_post.weight] *= s;  push[:, ln_post.bias] *= s
    (This mapping and the mean-1 rescaling are our reading of the spec, which does not say how to match the sizes.)
    """

    def __init__(self, proj, weight_slice, bias_slice):
        self.abs_proj = proj.detach().float().abs()          # (width, D)
        self.weight_slice, self.bias_slice = weight_slice, bias_slice

    def scale(self, stats):
        s = self.abs_proj @ torch.softmax(stats.fisher_ratio(), dim=0)
        return s / s.mean()

    def __call__(self, push, stats):
        s = self.scale(stats).unsqueeze(0)
        push = push.clone()
        push[:, self.weight_slice] *= s
        push[:, self.bias_slice] *= s
        return push
