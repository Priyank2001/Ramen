"""
Running per-class means of zero-shot image features, and the blended text-visual classifier built from them.

Same rule as ClassStatistics.mu with M = 1 in ../2026-12-08_classstats_pta/cs_stats.py (test_eb_means.py checks it):
    n_c += w_i;  lam = w_i / min(n0 + n_c, N_max);  mu_c = normalise(mu_c + lam (z_i - mu_c)),   mu_c(0) = t_c
    logits_ic = 100 cos(z_i, p_c),  p_c = normalise((1 - gamma) t_c + gamma mu_c)

    m = RunningClassMeans(text_feats)           # (C, D) unit-norm text embeddings
    logits = m.blended_logits(z, gamma=0.5)     # (B, C), same scale as CLIP's 100 * z @ t.T
    m.update(z, classes, weights)               # sequential, in stream order; call AFTER predicting (causal)
"""
import torch
import torch.nn.functional as F


class RunningClassMeans:
    def __init__(self, text_feats, prior_count=1.0, max_count=100.0):
        self.text = F.normalize(text_feats.float(), dim=1)
        self.prior_count, self.max_count = float(prior_count), float(max_count)
        self.mu = self.text.clone()
        self.count = torch.zeros(len(self.text), device=self.text.device)
        self.n_updates = torch.zeros(len(self.text), dtype=torch.long, device=self.text.device)

    def prototypes(self, gamma):
        return F.normalize((1.0 - gamma) * self.text + gamma * self.mu, dim=1)

    def blended_logits(self, z, gamma):
        return 100.0 * F.normalize(z.float(), dim=1) @ self.prototypes(gamma).T

    @torch.no_grad()
    def update(self, z, classes, weights):
        z, weights = z.float(), weights.float()
        for i in range(z.shape[0]):
            c, w = int(classes[i]), weights[i]
            self.count[c] += w
            self.n_updates[c] += 1
            lam = w / torch.clamp(self.prior_count + self.count[c], max=self.max_count)
            self.mu[c] = F.normalize(self.mu[c] + lam * (z[i] - self.mu[c]), dim=0)

    def reset(self):
        self.mu.copy_(self.text)
        self.count.zero_()
        self.n_updates.zero_()
