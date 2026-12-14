"""
RamenPhotoExclusion: RamenDomainOracle (../2026-12-08_domain_oracle/do_methods.py) where a query may not retrieve
OTHER copies of its own photo (ImageNet-C: the same base image under the other 14 corruptions). Its own entry, written
before retrieval as in Ramen, stays retrievable. Tests whether a support-selection gain is a benchmark artefact of
ImageNet-C's duplicated photos (streams without duplicates, e.g. ImageNet-R/A/Sketch or DomainNet, have no twins).

COPIED, not subclassed: `aggregate` and `_nearest_threshold` are copied from
    new_experiments/2026-12-08_domain_oracle/do_methods.py (uncommitted on 2026-12-09; repo HEAD 79a4e62)
because the change sits inside the per-queue loop (no hook). What changed, and nothing else:
    twin[b, j] = group(entry j) == group(query b) and entry j is not query b itself
    dist <- dist.masked_fill(twin, inf) before Ramen's top-k (so the nearest NON-twin entry of each queue is taken),
    and `valid = isfinite(sorted_dist)` is applied in every mode (a queue holding only twins is skipped).
With `photo_groups: unique` every position is its own group, so nothing is masked and the run must equal Ramen
on 100.00% of images (sanity check). No labels are used beyond RamenDomainOracle's alignment assert; the photo
ids come from the stream order of a cached run (`sample_idx`), which the benchmark defines, not the method.

cfg keys (on top of RamenDomainOracle's): photo_groups ('sample_idx' | 'unique').
    m = RamenPhotoExclusion(model, datasets, args); logits = m(x, labels=y)
    m.stats['photo']: per batch (B,) arrays: n_twins_in_cache (twins present in any queue), n_twin_nn (queues whose
    unmasked nearest entry was a twin, i.e. queues where the exclusion changed Ramen's choice)
"""
import math
import os
import sys

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-12-08_domain_oracle'))
from do_methods import RamenDomainOracle  # noqa: E402


class RamenPhotoExclusion(RamenDomainOracle):

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        order = pd.read_pickle(self.cfg['domain_order']).sort_values('position')
        mode = self.cfg.get('photo_groups', 'sample_idx')
        if mode == 'sample_idx':
            groups = order.sample_idx.values
        elif mode == 'unique':
            groups = range(len(order))
        else:
            raise ValueError(mode)
        self.pos_group = torch.as_tensor(list(groups) if mode == 'unique' else groups, dtype=torch.long,
                                         device=self.device)
        self.stats['photo'] = []
        self.stats['photo_groups'] = mode

    def forward(self, x, labels=None):
        B = x.shape[0]
        self._qpos = torch.arange(self.seen, self.seen + B, device=self.device)
        self._qgroup = self.pos_group[self._qpos]
        return super().forward(x, labels=labels)

    def _twin(self, ids):
        """(B, size) True where the entry is another copy of the query's photo (not the query itself)."""
        return (self.pos_group[ids][None, :] == self._qgroup[:, None]) & (ids[None, :] != self._qpos[:, None])

    @torch.no_grad()
    def _nearest_threshold(self, q, active):
        d = []
        for c in range(self.num_classes):
            if self.cache[c].size > 0 and active[c]:
                dist = torch.cdist(q, self.cache[c].keys[:self.cache[c].size], compute_mode='use_mm_for_euclid_dist')
                d.append(dist.masked_fill(self._twin(self.cache[c].ids[:self.cache[c].size]), float('inf'))
                         .min(dim=1).values)
        d = torch.stack(d, dim=1)
        n_keep = max(1, math.ceil(self.keep_prob * d.shape[1]))
        return d.kthvalue(n_keep, dim=1).values

    @torch.no_grad()
    def aggregate(self, feats, grads, class_w):
        B = grads.shape[0]
        total = torch.zeros_like(grads)
        norm = torch.zeros((B, 1), device=grads.device)
        entry_w, entry_ids = [], []
        log = {k: torch.zeros(B, device=self.device, dtype=torch.int32)
               for k in ('n_nonempty', 'n_used', 'nn_same', 'nn_true_same')}
        plog = {k: torch.zeros(B, device=self.device, dtype=torch.int32) for k in ('n_twins_in_cache', 'n_twin_nn')}
        active = ((class_w > 0).any(dim=0)).tolist()
        q = feats.detach().to(device=self.device, dtype=self.dtype)
        if self.mode == 'keep_nearest':
            thr = self._nearest_threshold(q, active)
        for c in range(self.num_classes):
            cache = self.cache[c]
            if cache.size == 0 or not active[c]:
                continue
            k = min(self.cfg['topk'], cache.size)
            ids = cache.ids[:cache.size]
            twin = self._twin(ids)                                                          # NEW
            dist = torch.cdist(q, cache.keys[:cache.size], compute_mode='use_mm_for_euclid_dist')
            _, idx0 = torch.topk(dist, k=1, dim=1, largest=False)                           # NEW: Ramen's choice, logged
            plog['n_twins_in_cache'] += twin.sum(dim=1).int()
            plog['n_twin_nn'] += twin.gather(1, idx0).squeeze(1).int()
            dist = dist.masked_fill(twin, float('inf'))                                     # NEW
            sorted_dist, idx = torch.topk(dist, k=k, dim=1, largest=False, sorted=True)
            same = self.pos_domain[ids][None, :] == self._qdom[:, None]
            true_same = self.pos_true_domain[ids][None, :] == self._qdom_true[:, None]
            log['n_nonempty'] += 1
            log['nn_same'] += same.gather(1, idx[:, :1]).squeeze(1).int()
            log['nn_true_same'] += true_same.gather(1, idx[:, :1]).squeeze(1).int()

            valid = torch.isfinite(sorted_dist)                                             # NEW: twins-only queue
            if self.mode == 'retrieve':
                sorted_dist, idx = torch.topk(dist.masked_fill(~same, float('inf')), k=k, dim=1, largest=False,
                                              sorted=True)
                valid = torch.isfinite(sorted_dist)
            elif self.mode == 'weight':
                valid = valid & same.gather(1, idx)
            elif self.mode == 'keep_nearest':
                valid = valid & (sorted_dist <= thr[:, None])
            elif self.mode == 'keep_random':
                valid = valid & (torch.rand(idx.shape, device=self.device, generator=self.keep_gen) < self.keep_prob)
            weights = torch.exp(-cache.entropies[idx]) * torch.exp(-self.beta * sorted_dist)
            weights = weights.masked_fill(~valid, 0)        # beta = 0 gives exp(-0 * inf) = nan: overwrite
            cw = class_w[:, c:c + 1] * valid.any(dim=1, keepdim=True)
            log['n_used'] += valid.any(dim=1).int()
            total += cw * (cache.values[idx] * weights.unsqueeze(dim=2)).sum(dim=1)
            norm += cw
            entry_w.append(cw * weights.float())
            entry_ids.append(cache.ids[idx])
        self.log_support(entry_w, entry_ids, B)
        self.stats['domain'].append({k: v.cpu().numpy() for k, v in log.items()})
        self.stats['photo'].append({k: v.cpu().numpy() for k, v in plog.items()})
        return total / norm.clamp_min(1e-12)
