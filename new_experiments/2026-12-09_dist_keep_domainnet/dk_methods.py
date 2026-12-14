"""
`dist_keep`, queue-level: per query, only the ceil(q * n_i) class queues whose nearest entry is closest contribute
(README "Math"). Label-free. With the config key unset this is RamenActive (and so Ramen) unchanged.

    method = RamenNearestQueues(model, datasets, args)   # args.config = cfg/<ds>/Ramen.yaml + keys below
    cfg keys:
        keep_nearest_queues   q in (0, 1]; unset / None = Ramen
        active_set            'all' (RamenActive's selector; 'all' = Ramen)
    method.stats['nearest_queues']   one dict of (B,) arrays per batch: n_nonempty, n_kept, radius

Matches domain_oracle's `keep_nearest` (../2026-12-08_domain_oracle/do_methods.py) when k = 1; for k > 1 that code
also drops entries of kept queues farther than the radius, which this class does not (check_k1.py tests k = 1).
"""
import math

import torch

from methods.RamenActive import RamenActive   # src/ is on the path once ramen_analysis is imported


class RamenNearestQueues(RamenActive):

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.keep_share = self.cfg.get('keep_nearest_queues')
        if self.keep_share is not None and not 0 < float(self.keep_share) <= 1:
            raise ValueError(f'keep_nearest_queues must be in (0, 1], got {self.keep_share!r}')
        self.stats['nearest_queues'] = []

    def _queues(self, class_w):
        active = ((class_w > 0).any(dim=0)).tolist()
        return [c for c in range(self.num_classes) if self.cache[c].size > 0 and active[c]]

    @torch.no_grad()
    def queue_distances(self, feats, queues):
        """(B, len(queues)): distance from each query to the nearest entry of each queue (same cdist as the query)."""
        q = feats.detach().to(device=self.device, dtype=self.dtype)
        return torch.stack([torch.cdist(q, self.cache[c].keys[:self.cache[c].size],
                                        compute_mode='use_mm_for_euclid_dist').min(dim=1).values
                            for c in queues], dim=1)

    @torch.no_grad()
    def aggregate(self, feats, grads, class_w):
        if self.keep_share is None:
            return super().aggregate(feats, grads, class_w)
        B = grads.shape[0]
        queues = self._queues(class_w)
        total = torch.zeros_like(grads)
        norm = torch.zeros((B, 1), device=grads.device)
        entry_w, entry_ids = [], []
        n_kept = torch.zeros(B, device=self.device, dtype=torch.int32)
        radius = torch.full((B,), float('nan'), device=self.device)
        if queues:
            delta = self.queue_distances(feats, queues)                                  # (B, n)
            radius = delta.kthvalue(max(1, math.ceil(float(self.keep_share) * len(queues))), dim=1).values
        for c in queues:
            retrieved, entropies, dist, ids = self.cache[c].query(feats, topk=self.cfg['topk'])
            keep = dist[:, :1] <= radius[:, None]                                         # (B, 1): delta_ic <= r_i
            weights = torch.exp(-entropies) * torch.exp(-self.beta * dist)               # (B, k), as in Ramen
            cw = class_w[:, c:c + 1] * keep
            total += cw * (retrieved * weights.unsqueeze(dim=2)).sum(dim=1)
            norm += cw
            entry_w.append(cw * weights.float())
            entry_ids.append(ids)
            n_kept += keep.squeeze(1).int()
        self.log_support(entry_w, entry_ids, B)
        self.stats['nearest_queues'].append({
            'n_nonempty': torch.full((B,), len(queues), dtype=torch.int32).numpy(),
            'n_kept': n_kept.cpu().numpy(), 'radius': radius.float().cpu().numpy()})
        return total / norm.clamp_min(1e-12)
