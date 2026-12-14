"""CPU check: RunningClassMeans reproduces ClassStatistics (M = 1) mu and blended_cosine.   python test_eb_means.py"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-12-08_classstats_pta'))
from cs_stats import ClassStatistics  # noqa: E402
from eb_means import RunningClassMeans  # noqa: E402


def main():
    torch.manual_seed(0)
    C, D, N = 7, 16, 300
    text = F.normalize(torch.randn(C, D), dim=1)
    ref = ClassStatistics(text, grad_dim=3, n_sub=1, prior_count=1.0, max_count=100.0)
    m = RunningClassMeans(text, prior_count=1.0, max_count=100.0)
    for _ in range(N // 30):
        z = F.normalize(torch.randn(30, D), dim=1)
        cls, w = torch.randint(0, C, (30,)), torch.rand(30)
        m_star = ref.route(z)
        for g in (0.0, 0.1, 0.5, 1.0):
            a = m.blended_logits(z, g)
            b = 100.0 * ref.blended_cosine(z, m_star, g)
            assert torch.allclose(a, b, atol=1e-4), (g, (a - b).abs().max())
        ref.update(z, torch.zeros(30, 3), cls, w)
        m.update(z, cls, w)
        assert torch.allclose(m.mu, ref.mu[:, 0], atol=1e-6)
    m.reset()
    assert torch.equal(m.mu, m.text) and m.count.sum() == 0
    print('test_eb_means: OK')


if __name__ == '__main__':
    main()
