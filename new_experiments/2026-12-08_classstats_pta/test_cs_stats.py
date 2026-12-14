"""
CPU unit tests for cs_stats / cs_push against brute-force formulas (no CLIP, no data).

    python test_cs_stats.py
"""
import torch
import torch.nn.functional as F

from cs_push import (FisherScaler, MahalanobisWeighting, OracleTrueClassWeighting, PermutedWeighting, WeightContext,
                     preconditioned_push)
from cs_stats import ClassStatistics

torch.manual_seed(0)
C, D, P, B = 7, 16, 40, 12


def filled(M):
    s = ClassStatistics(F.normalize(torch.randn(C, D), dim=1), grad_dim=P, n_sub=M)
    z = F.normalize(torch.randn(300, D), dim=1)
    g = F.normalize(torch.randn(300, P), dim=1)
    s.update(z, g, torch.randint(0, C, (300,)), torch.rand(300))
    return s


def brute_mstar(s, z):
    return torch.stack([torch.stack([(z[i] - s.mu[c]).norm(dim=1).argmin() for c in range(C)]) for i in range(len(z))])


def test_route_and_distances(M):
    s = filled(M)
    z = F.normalize(torch.randn(B, D), dim=1)
    ms = s.route(z)
    assert (ms == brute_mstar(s, z)).all()
    d, ld = s.mahalanobis(z, ms), s.log_det(ms)
    for i in range(B):
        for c in range(C):
            m = ms[i, c]
            ref = ((z[i] - s.mu[c, m]) ** 2 / (s.var[c, m] + s.eps)).sum()
            assert torch.allclose(d[i, c], ref, rtol=1e-4, atol=1e-3), (d[i, c], ref)
            assert torch.allclose(ld[i, c], torch.log(s.var[c, m] + s.eps).sum(), rtol=1e-5)


def test_moments_push_classifier(M):
    s = filled(M)
    z = F.normalize(torch.randn(B, D), dim=1)
    ms = s.route(z)
    alpha = MahalanobisWeighting(0.05).weights(s, WeightContext(z, ms))
    assert torch.allclose(alpha.sum(1), torch.ones(B))
    g1, g2 = s.moments(alpha, ms)
    for i in range(B):
        r1 = sum(alpha[i, c] * s.gbar[c, ms[i, c]] for c in range(C))
        r2 = sum(alpha[i, c] * s.v[c, ms[i, c]] for c in range(C))
        assert torch.allclose(g1[i], r1, atol=1e-6) and torch.allclose(g2[i], r2, atol=1e-6)
    push = preconditioned_push(s, alpha, ms)
    assert push.abs().max() <= 1.0 + 1e-5, push.abs().max()          # |m| <= sqrt(V) by Jensen
    for gamma in (0.0, 0.3, 1.0):
        out = s.blended_cosine(z, ms, gamma)
        for i in range(B):
            for c in range(C):
                p = F.normalize((1 - gamma) * s.text[c] + gamma * s.mu[c, ms[i, c]], dim=0)
                assert torch.allclose(out[i, c], z[i] @ p, atol=1e-5)


def test_update_and_controls():
    s = ClassStatistics(F.normalize(torch.randn(C, D), dim=1), grad_dim=P, n_sub=1)
    z = F.normalize(torch.randn(1, D), dim=1)
    g = F.normalize(torch.randn(1, P), dim=1)
    s.update(z, g, torch.tensor([2]), torch.tensor([1.0]))        # lam = 1 / (1 + 1) = 0.5
    assert torch.allclose(s.gbar[2, 0], 0.5 * g[0]) and torch.allclose(s.v[2, 0], 0.5 * s.eps + 0.5 * g[0] ** 2)
    assert torch.allclose(s.mu[2, 0].norm(), torch.tensor(1.0)) and s.n_updates.sum() == 1
    assert (s.gbar[[0, 1, 3, 4, 5, 6]] == 0).all()
    ctx = WeightContext(F.normalize(torch.randn(B, D), dim=1), torch.zeros(B, C, dtype=torch.long),
                        labels=torch.randint(0, C, (B,)), gen=torch.Generator().manual_seed(0))
    base = MahalanobisWeighting(0.05)
    a, ap = base.weights(s, ctx), PermutedWeighting(base).weights(s, ctx)
    assert torch.allclose(a.sort(1).values, ap.sort(1).values)          # same multiset per row
    ao = OracleTrueClassWeighting().weights(s, ctx)
    assert (ao.argmax(1) == ctx.labels).all() and torch.allclose(ao.sum(1), torch.ones(B))
    s.reset()
    assert (s.var == 1).all() and (s.gbar == 0).all() and torch.allclose(s.mu[:, 0], s.text)


def test_seeded_subprototypes():
    s = ClassStatistics(F.normalize(torch.randn(C, D), dim=1), grad_dim=P, n_sub=3)
    z = F.normalize(torch.randn(5, D), dim=1)
    s.update(z, F.normalize(torch.randn(5, P), dim=1), torch.zeros(5, dtype=torch.long), torch.ones(5))
    assert (s.n_updates[0] > 0).all() and s.n_updates[0].sum() == 5     # first 3 samples seed m = 0, 1, 2


def test_fisher():
    s = filled(1)
    width = 24
    fs = FisherScaler(torch.randn(width, D), slice(P - 2 * width, P - width), slice(P - width, P)) if P >= 2 * width \
        else FisherScaler(torch.randn(width // 2, D), slice(P - width, P - width // 2), slice(P - width // 2, P))
    push = torch.ones(B, P)
    out = fs(push, s)
    assert torch.allclose(out[:, :P - width], push[:, :P - width])     # earlier layers untouched
    assert torch.allclose(fs.scale(s).mean(), torch.tensor(1.0))


if __name__ == '__main__':
    for M in (1, 3):
        test_route_and_distances(M)
        test_moments_push_classifier(M)
    test_update_and_controls()
    test_seeded_subprototypes()
    test_fisher()
    print('all cs_stats / cs_push tests passed')
