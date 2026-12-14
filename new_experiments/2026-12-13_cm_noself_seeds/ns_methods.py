"""cm_noself as a deployed, label-free method.

    RamenDinoCMNoSelf   RamenDinoCM (2026-12-12_dino_push_all) with the query's own entry hidden from the DINOv2 top-k
                        search: the entry written for image i in this batch gets distance +inf, so the k nearest are
                        taken from the other entries. Queue weights, filing, step and everything else are dino_cm's.
                        Same ops as the probe's `cm_noself` arm (2026-12-13_dino_cm_mechanism/mech_methods.py), so at
                        seed 0 its predictions must equal that column (100.00%).

Usage (through ns_harness):
    exp.run('RamenDinoCMNoSelf', name='cm_noself', cfg={'dino_T': 3.0})
"""
import torch
import torch.nn.functional as F

import ns_configs  # noqa: F401  (puts the 12-12 and 12-13 folders on sys.path)
from dpa_methods import RamenDinoCM


class RamenDinoCMNoSelf(RamenDinoCM):
    """dino_cm with the own entry excluded from within-queue DINOv2 retrieval."""

    @torch.no_grad()
    def _push(self, u, zs_logits):
        B = u.shape[0]
        # forward() has already advanced self.counter by B; the tracker wrote slot_pos = counter_before + b
        pos = torch.arange(self.counter - B, self.counter, device=self.device)
        act = [c for c in range(self.num_classes) if self.cache[c].size > 0]
        act_t = torch.tensor(act, device=self.device, dtype=torch.long)
        means = torch.stack([F.normalize(self.cache[c].dino_mean_sum.unsqueeze(0), dim=1).squeeze(0) for c in act])
        bar = means.mean(dim=0, keepdim=True)
        u_c = F.normalize(u.float() - bar, dim=1)
        m_c = F.normalize(means - bar, dim=1)
        w = F.softmax(self._std_match_scores(u_c @ m_c.T, zs_logits[:, act_t]) / self.T, dim=1)

        topk = int(self.cfg['topk'])
        g = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act):
            q = self.cache[c]
            sz = q.size
            d = torch.cdist(u, q.dino_keys[:sz], compute_mode='use_mm_for_euclid_dist').float()
            d = torch.where(q.slot_pos[:sz].unsqueeze(0) == pos.unsqueeze(1), torch.full_like(d, float('inf')), d)
            ds, di = torch.topk(d, k=min(topk, sz), dim=1, largest=False, sorted=True)
            # a queue holding only the own entry (or fewer than k others) contributes zero for those slots
            wt = (torch.exp(-q.entropies[di].float()) * torch.exp(-self.beta_dino * ds.clamp_max(20.0))
                  * torch.isfinite(ds).float())
            g.addcmul_(w[:, i:i + 1], (q.values[di].float() * wt.unsqueeze(2)).sum(dim=1))
        return g


NS_METHODS = {'RamenDinoCMNoSelf': RamenDinoCMNoSelf}
