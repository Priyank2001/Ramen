"""
Ramen with a TRUE-DOMAIN ORACLE on the support set (idea 2's ceiling). Uses ground-truth corruption labels: an
upper bound, not a method.

Ramen (ImageNet-C: k = 1, beta = 0) takes from every non-empty class queue the entry nearest the query and averages:

    g_hat_i = sum_{c in C_i} a_ic sum_{j in N_k^c(z_i)} e^{-H_j} e^{-beta d_ij} g_j  /  sum_{c in C_i} a_ic

with a_ic = 1. Config `domain_oracle` changes which entries count (s_j = domain of entry j, s_i = of the query):
    none      Ramen (same code path; must give Ramen's predictions on 100.00% of images)
    retrieve  N_k^c(z_i) = the k nearest entries of queue c AMONG those with s_j = s_i; a queue with no such
              entry is skipped (a_ic = 0)
    weight    N_k^c(z_i) as in Ramen; entries with s_j != s_i get weight 0, and a queue left with no weight is
              skipped (a_ic = 0). This is idea 2's w_dom with a perfect domain signature and beta_d -> infinity.
    keep_nearest  label-free counterpart: Ramen's entries; per query keep the ceil(keep_prob * n_i) queues whose entry is
              nearest (distance), drop the rest (two passes over the queues: distances first, then aggregation)
    keep_random   size-matched control for `weight`: N_k^c(z_i) as in Ramen; each retrieved entry is kept at random
              with probability `keep_prob` (set to the kept share measured in the `weight` run), else weight 0
Config `domain_labels`:
    true      s = the true corruption of each stream position (oracle)
    shuffled  s = a random permutation of the true labels over stream positions (matched random control: same 15
              groups of 5,000, same chance of a match, no relation to the image)

Domains come from the stream order of a cached run of the same dataset / seed / subset (config `domain_order`, a
results .pkl). Every batch asserts that the harness's true labels equal that run's labels at the same positions, so a
misaligned stream fails immediately instead of silently using wrong domains.

    method = RamenDomainOracle(model, datasets, args)   # args.config = cfg/<ds>/Ramen.yaml + the keys above
    logits = method(x, labels=y)                        # labels only for the alignment assert
    method.stats['domain']   # one dict of (B,) arrays per batch:
        n_nonempty   queues with at least one entry
        n_used       queues that contributed (== n_nonempty for `none`)
        nn_same      queues whose UNMASKED nearest entry (Ramen's choice) has s_j = s_i
        nn_true_same same, with the TRUE domains (equal to nn_same unless shuffled)
"""
import math

import numpy as np
import pandas as pd
import torch

from methods.RamenActive import RamenActive   # src/ is on the path once ramen_analysis is imported

MODES = ('none', 'retrieve', 'weight', 'keep_random', 'keep_nearest')


class RamenDomainOracle(RamenActive):
    records_labels = True  # the harness passes the true labels to forward(x, labels=...)

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.mode = self.cfg.get('domain_oracle', 'none')
        if self.mode not in MODES:
            raise ValueError(f'domain_oracle must be one of {MODES}, got {self.mode!r}')
        order = pd.read_pickle(self.cfg['domain_order']).sort_values('position')
        assert (order.position.values == np.arange(len(order))).all()
        true_dom = order.domain_idx.values.astype(np.int64)
        dom = true_dom
        if self.cfg.get('domain_labels', 'true') == 'shuffled':
            dom = np.random.default_rng(self.cfg.get('shuffle_seed', 0)).permutation(true_dom)
        elif self.cfg.get('domain_labels', 'true') != 'true':
            raise ValueError(self.cfg['domain_labels'])
        self.pos_true_domain = torch.tensor(true_dom, device=self.device)
        self.pos_domain = torch.tensor(dom, device=self.device)
        self.pos_label = torch.tensor(order.label.values.astype(np.int64))
        self.keep_prob = float(self.cfg.get('keep_prob', 1.0))
        self.keep_gen = torch.Generator(device=self.device).manual_seed(int(self.cfg.get('shuffle_seed', 0)))
        self.stats['domain'] = []
        self.stats['domain_oracle'] = self.mode
        self.stats['domain_labels'] = self.cfg.get('domain_labels', 'true')

    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenDomainOracle needs the true labels (alignment check): run it through the harness')
        B = x.shape[0]
        pos = torch.arange(self.seen, self.seen + B)
        if not torch.equal(labels.cpu().long(), self.pos_label[pos]):
            raise RuntimeError(f'stream misaligned with domain_order at positions {self.seen}..{self.seen + B - 1}')
        self._qdom = self.pos_domain[pos.to(self.device)]
        self._qdom_true = self.pos_true_domain[pos.to(self.device)]
        return super().forward(x)  # RamenActive: write, aggregate (below), SignSGD step, predict, reset

    @torch.no_grad()
    def _nearest_threshold(self, q, active):
        """Per query, the distance of its ceil(keep_prob * n_i)-th nearest queue entry (k = 1 per queue)."""
        d = [torch.cdist(q, self.cache[c].keys[:self.cache[c].size], compute_mode='use_mm_for_euclid_dist').min(dim=1).values
             for c in range(self.num_classes) if self.cache[c].size > 0 and active[c]]
        d = torch.stack(d, dim=1)                                          # (B, n_nonempty)
        n_keep = max(1, math.ceil(self.keep_prob * d.shape[1]))
        return d.kthvalue(n_keep, dim=1).values

    @torch.no_grad()
    def aggregate(self, feats, grads, class_w):
        """RamenActive.aggregate (same ops in the same order for `none`) with the domain mask on the support."""
        B = grads.shape[0]
        total = torch.zeros_like(grads)
        norm = torch.zeros((B, 1), device=grads.device)
        entry_w, entry_ids = [], []
        log = {k: torch.zeros(B, device=self.device, dtype=torch.int32)
               for k in ('n_nonempty', 'n_used', 'nn_same', 'nn_true_same')}
        active = ((class_w > 0).any(dim=0)).tolist()
        q = feats.detach().to(device=self.device, dtype=self.dtype)
        if self.mode == 'keep_nearest':
            thr = self._nearest_threshold(q, active)
        for c in range(self.num_classes):
            cache = self.cache[c]
            if cache.size == 0 or not active[c]:
                continue
            k = min(self.cfg['topk'], cache.size)
            dist = torch.cdist(q, cache.keys[:cache.size], compute_mode='use_mm_for_euclid_dist')
            sorted_dist, idx = torch.topk(dist, k=k, dim=1, largest=False, sorted=True)   # Ramen's choice
            ids = cache.ids[:cache.size]
            same = self.pos_domain[ids][None, :] == self._qdom[:, None]                    # (B, size)
            true_same = self.pos_true_domain[ids][None, :] == self._qdom_true[:, None]
            log['n_nonempty'] += 1
            log['nn_same'] += same.gather(1, idx[:, :1]).squeeze(1).int()
            log['nn_true_same'] += true_same.gather(1, idx[:, :1]).squeeze(1).int()

            if self.mode == 'retrieve':
                sorted_dist, idx = torch.topk(dist.masked_fill(~same, float('inf')), k=k, dim=1, largest=False,
                                              sorted=True)
                valid = torch.isfinite(sorted_dist)
            elif self.mode == 'weight':
                valid = same.gather(1, idx)
            elif self.mode == 'keep_nearest':
                valid = sorted_dist <= thr[:, None]
            elif self.mode == 'keep_random':
                valid = torch.rand(idx.shape, device=self.device, generator=self.keep_gen) < self.keep_prob
            weights = torch.exp(-cache.entropies[idx]) * torch.exp(-self.beta * sorted_dist)  # (B, k), as Ramen
            cw = class_w[:, c:c + 1]
            if self.mode != 'none':
                weights = weights.masked_fill(~valid, 0)        # beta = 0 gives exp(-0 * inf) = nan: overwrite
                cw = cw * valid.any(dim=1, keepdim=True)        # a queue with nothing left does not count
                log['n_used'] += valid.any(dim=1).int()
            else:
                log['n_used'] += 1
            total += cw * (cache.values[idx] * weights.unsqueeze(dim=2)).sum(dim=1)
            norm += cw
            entry_w.append(cw * weights.float())
            entry_ids.append(cache.ids[idx])
        self.log_support(entry_w, entry_ids, B)
        self.stats['domain'].append({k: v.cpu().numpy() for k, v in log.items()})
        # A row with no support gives a zero gradient: SignSGD does not move, the prediction is zero-shot
        return total / norm.clamp_min(1e-12)
