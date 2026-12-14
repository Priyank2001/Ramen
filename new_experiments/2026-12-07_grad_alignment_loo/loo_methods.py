"""
Leave-one-out (j != i) Ramen with the gradient probe. The probe (cos with the true-label CE gradient) is an ORACLE
MEASUREMENT; the leave-one-out retrieval itself uses no labels and is a method variant.

Ramen writes image i into queue M_{yhat_i} BEFORE retrieval, so image i can retrieve its own entry (distance ~0;
with ImageNet-C's k = 1 it always takes the top-1 slot of its zero-shot queue). With `exclude_self: true` the active
set of image i is built from entries j != i only:

    g_hat_i = 1/|C| sum_{c in C} sum_{j in N_k^c(z_i) \\ {i}} e^{-H_j} e^{-beta d_ij} g_j

i.e. the own entry's distance is set to +inf before the per-queue top-k, so the queue's next-nearest entry takes
its place. Everything else (write, filing, weights, |C| = batch-wide count of non-empty queues, SignSGD, reset) is
Ramen's. |C| is unchanged by the exclusion; the step is sign(g_hat_i), so a per-image scale would not matter.

Config key `exclude_self` (default false). With false the same code path (mask empty) must give Ramen's predictions
on 100.00% of images: run_loo.py --smoke checks that.

    from loo_methods import RamenGradientProbeLOO
    method = RamenGradientProbeLOO(model, datasets, args)   # args.config = cfg/<dataset>/Ramen.yaml + exclude_self
    logits = method(x, labels=y)
    method.stats['probe']   # as RamenGradientProbe (part_self == 0 under exclude_self)
    method.stats['loo']     # one dict of (B,) arrays per batch:
        own_pos     stream position of image i (= its own entry's id)
        own_stored  1 if image i's entry was written (0 once the fp16 priority counter freezes full queues)
        nn_pos      stream position of the entry that fills image i's zero-shot-queue slot (top-1 retrieved from
                    M_{yhat_i}); == own_pos without exclusion when stored; -1 if that queue offers nothing
        nn_dist     its distance d_ij (-1 if none)
        nn_weight   its weight e^{-H_j} e^{-beta d_ij} (0 if none)

Copied/derived from RamenGradientProbe (new_experiments/2026-11-18_grad_alignment/ga_methods.py, commit ddbd6f6);
nothing there is edited.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.join(os.path.dirname(HERE), '2026-11-18_grad_alignment'))  # read-only import
from ga_methods import RamenGradientProbe  # noqa: E402

LOO_FIELDS = ('own_pos', 'own_stored', 'nn_pos', 'nn_dist', 'nn_weight')


class RamenGradientProbeLOO(RamenGradientProbe):
    """RamenGradientProbe whose active set can leave out the image's own entry (j != i)."""

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.exclude_self = bool(self.cfg.get('exclude_self', False))
        # stream position of the image in every cache slot (-1 = empty); priorities are fp16 and cannot serve as ids
        self.ids = torch.full((self.num_classes, self.cfg['max_capacity']), -1, dtype=torch.long, device=self.device)
        self._queues = self._slots = self._own_pos = None
        self.stats.update(loo=[], exclude_self=self.exclude_self)

    # ------------------------------------------------------------------ write: remember where each image went
    @torch.no_grad()
    def write(self, feats, grads, logits, queues):
        start = int(self.counter)
        slots = super().write(feats, grads, logits, queues)
        pos = torch.arange(start, start + feats.shape[0], device=self.device)
        stored = slots >= 0
        self.ids[queues[stored], slots[stored]] = pos[stored]
        self._queues, self._slots, self._own_pos = queues, slots, pos
        return slots

    # ------------------------------------------------------------------ the active set of one queue
    @torch.no_grad()
    def neighbours(self, c, feats):
        """
        Ramen's PriorityCache.query + weights for queue c and ALL batch images (same distance call, top-k, dtype),
        with each image's own entry hidden (distance +inf) when exclude_self. Returns (sorted_dist, idx, w), each
        (B, k); hidden or missing neighbours get weight 0.
        """
        cache = self.cache[c]
        q = feats.detach().to(device=self.device, dtype=self.dtype)
        dist = torch.cdist(q, cache.keys[:cache.size], compute_mode='use_mm_for_euclid_dist')
        if self.exclude_self:
            own = ((self._queues == c) & (self._slots >= 0)).nonzero(as_tuple=True)[0]
            if len(own):
                dist[own, self._slots[own]] = float('inf')
        sorted_dist, idx = torch.topk(dist, k=min(self.cfg['topk'], cache.size), dim=1, largest=False, sorted=True)
        w = torch.exp(-cache.entropies[idx]) * torch.exp(-self.beta * sorted_dist)
        if self.exclude_self:
            w = w.masked_fill(torch.isinf(sorted_dist), 0)   # beta = 0 would give exp(-0 * inf) = nan
        return sorted_dist, idx, w

    # ------------------------------------------------------------------ retrieval (= Ramen's when the mask is empty)
    @torch.no_grad()
    def retrieve(self, feats, grads):
        B = feats.shape[0]
        total = torch.zeros_like(grads)
        n_queues = 0
        nn_pos = torch.full((B,), -1, dtype=torch.long, device=self.device)
        nn_dist = torch.full((B,), -1.0, device=self.device)
        nn_w = torch.zeros(B, device=self.device)
        for c in range(self.num_classes):
            cache = self.cache[c]
            if cache.size == 0:
                continue
            sorted_dist, idx, w = self.neighbours(c, feats)
            total += (cache.values[idx] * w.unsqueeze(2)).sum(dim=1)
            n_queues += 1
            rows = (self._queues == c).nonzero(as_tuple=True)[0]        # images whose zero-shot queue is c
            if len(rows):
                ok = torch.isfinite(sorted_dist[rows, 0])
                r = rows[ok]
                nn_pos[r] = self.ids[c, idx[r, 0]]
                nn_dist[r] = sorted_dist[r, 0].float()
                nn_w[r] = w[r, 0].float()
        self.stats['nonempty_queues'].append(n_queues)
        self.stats['loo'].append(dict(own_pos=self._own_pos.cpu().numpy(),
                                      own_stored=(self._slots >= 0).cpu().numpy().astype(np.int8),
                                      nn_pos=nn_pos.cpu().numpy(), nn_dist=nn_dist.cpu().numpy(),
                                      nn_weight=nn_w.cpu().numpy()))
        return total / n_queues

    # ------------------------------------------------------------------ decomposition on the same active set
    @torch.no_grad()
    def queue_part(self, feats, classes, zs_pred, self_slot, num_queues):
        """As RamenGradientProbe.queue_part (rest, own), on the leave-one-out active set (own == 0 if excluded)."""
        rest = torch.zeros((feats.shape[0], self.grad_dim), device=self.device, dtype=torch.float32)
        own = torch.zeros_like(rest)
        for c in classes.unique().tolist():
            cache = self.cache[c]
            if cache.size == 0:
                continue
            rows = (classes == c).nonzero(as_tuple=True)[0]
            _, idx, w = self.neighbours(c, feats)
            idx, w = idx[rows], w[rows]
            is_own = (zs_pred[rows] == c).unsqueeze(1) & (idx == self_slot[rows].unsqueeze(1))
            terms = cache.values[idx] * w.unsqueeze(2)
            rest[rows] = (terms * (~is_own).unsqueeze(2)).sum(1).float()
            own[rows] = (terms * is_own.unsqueeze(2)).sum(1).float()
        return rest / num_queues, own / num_queues
