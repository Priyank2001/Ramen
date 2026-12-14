"""
Error-driven cache admission (ORACLE: the admission test uses the true labels).

Ramen files every test image under its zero-shot prediction. Here, once the cache is warm (every class queue holds at
least k entries, i.e. the cache's feature cloud covers every class and its Voronoi tessellation has a cell of every
class), an image is written only if its zero-shot prediction is WRONG. Correct images are not written. Every image still
retrieves from the cache and takes Ramen's SignSGD entropy-minimisation step.

    method = RamenErrorAdmission(clip, datasets, args)   # args.config = Ramen.yaml + the keys below
    logits = method(x, labels=y)                         # the harness passes labels (records_labels = True)
    method.save_log(prefix)                              # <prefix>_ealog.npz: per-image admission / Voronoi-cell log

Voronoi log: before each batch is written, every image is located in the tessellation of the current cache (nearest
entry over all queues): vor_class = that entry's filed class (= the 1-NN prediction), vor_label = its true label.

Config keys (defaults reproduce Ramen exactly):
    warmup:      'all'   -> gate on once EVERY queue has >= warmup_k entries (the literal rule)
                 'queue' -> gate on for image i once ITS queue (of its zero-shot class) has >= warmup_k entries
                 'never' -> gate never on (= Ramen; the sanity arm)
    warmup_k:    int
    admission:   'all' (Ramen) | 'wrong_only' (ORACLE: admit iff zero-shot pred != true label)
                 | 'random_matched' (control: per batch, skip as many warm images as wrong_only would, at random)
    self_retrieval: 'persist' -> non-admitted images are never written (they cannot retrieve themselves)
                    'temporary' -> every image is written before retrieval as in Ramen, then the batch's writes are
                                   undone and only admitted images are re-written (cache content = admitted only)
    random_seed: seed of the random_matched control.
"""
import numpy as np
import torch

from methods.Ramen import PriorityCache, Ramen  # src/ is on the path once ramen_analysis is imported


# ---------------------------------------------------------------------------------------------------- the cache
class LabeledPriorityCache(PriorityCache):
    """PriorityCache that also keeps each entry's true label (diagnostics only, never read by the method), returns the
    slot each write used, can undo a batch's writes, and remembers the indices of the last query."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels = torch.full((self.max_capacity,), -1, device=self.device, dtype=torch.long)
        self.last_indices = None

    def add_one(self, key, value, entropy, priority, label, undo=None):
        """Same write rule as PriorityCache.add for a single entry. If `undo` is a list, the overwritten row is pushed
        onto it so the write can be reversed."""
        key = key.detach().to(device=self.device, dtype=self.dtype)
        value = value.detach().to(device=self.device, dtype=self.dtype)
        if self.size < self.max_capacity:
            slot = self.size
            if undo is not None:
                undo.append((self, slot, None))  # slot was empty: undo = shrink
            self.size += 1
        else:
            slot = torch.argmin(self.priorities)
            if not priority > self.priorities[slot]:
                return
            if undo is not None:
                undo.append((self, slot, (self.keys[slot].clone(), self.values[slot].clone(),
                                          self.priorities[slot].clone(), self.entropies[slot].clone(),
                                          self.labels[slot].clone())))
        self.keys[slot] = key
        self.values[slot] = value
        self.priorities[slot] = priority
        self.entropies[slot] = entropy
        self.labels[slot] = label

    @staticmethod
    def undo(log):
        for cache, slot, old in reversed(log):
            if old is None:
                cache.size -= 1
                cache.priorities[slot] = float('-inf')
                cache.entropies[slot] = float('inf')
                cache.labels[slot] = -1
            else:
                cache.keys[slot], cache.values[slot], cache.priorities[slot], cache.entropies[slot], \
                    cache.labels[slot] = old

    def query(self, queries, topk):
        # identical to PriorityCache.query, plus the entry indices (for the Voronoi-cell log)
        topk = min(topk, self.size)
        queries = queries.detach().to(device=self.device, dtype=self.dtype)
        dist = torch.cdist(queries, self.keys[:self.size], compute_mode='use_mm_for_euclid_dist')
        sorted_dist, indices = torch.topk(dist, k=topk, dim=1, largest=False, sorted=True)
        self.last_indices = indices
        return self.values[indices], self.priorities[indices], self.entropies[indices], sorted_dist


# ---------------------------------------------------------------------------------------------------- warm-up rules
class WarmupRule:
    """warm(sizes, zs_preds) -> (B,) bool: does the admission gate apply to each image of the batch?"""

    def __init__(self, k):
        self.k = k

    def warm(self, sizes, zs_preds):
        raise NotImplementedError


class NeverWarm(WarmupRule):
    def warm(self, sizes, zs_preds):
        return torch.zeros_like(zs_preds, dtype=torch.bool)


class AllClassesWarm(WarmupRule):
    """The literal rule: every class queue holds >= k entries (queue sizes never shrink, so it latches)."""

    def warm(self, sizes, zs_preds):
        return torch.full_like(zs_preds, bool((sizes >= self.k).all()), dtype=torch.bool)


class QueueWarm(WarmupRule):
    """Per-class rule: the queue the image would be filed into holds >= k entries. Used where some class is never
    predicted, so 'all classes' never fires (ImageNet-C 5K: 2 of 1,000 classes)."""

    def warm(self, sizes, zs_preds):
        return sizes[zs_preds] >= self.k


WARMUP_RULES = {'never': NeverWarm, 'all': AllClassesWarm, 'queue': QueueWarm}


# ---------------------------------------------------------------------------------------------------- admission rules
class AdmissionRule:
    """admit(zs_preds, labels, warm) -> (B,) bool. Images that are not warm are always admitted."""

    def admit(self, zs_preds, labels, warm):
        raise NotImplementedError


class AdmitAll(AdmissionRule):
    def admit(self, zs_preds, labels, warm):
        return torch.ones_like(warm)


class AdmitWrongOnly(AdmissionRule):
    """ORACLE: once warm, write an image only if its zero-shot prediction is wrong."""

    def admit(self, zs_preds, labels, warm):
        return ~warm | (zs_preds != labels)


class AdmitRandomMatched(AdmissionRule):
    """Control: among the batch's warm images, skip as many as AdmitWrongOnly would (its zero-shot-correct ones), but
    chosen uniformly at random. Uses the labels only to count."""

    def __init__(self, seed=0):
        self.gen = torch.Generator().manual_seed(seed)

    def admit(self, zs_preds, labels, warm):
        n_skip = int((warm & (zs_preds == labels)).sum())
        keep = torch.ones_like(warm)
        warm_idx = torch.nonzero(warm.cpu()).squeeze(1)
        if n_skip:
            skip = warm_idx[torch.randperm(len(warm_idx), generator=self.gen)[:n_skip]]
            keep[skip.to(keep.device)] = False
        return keep


def make_admission(cfg):
    name = cfg.get('admission', 'all')
    if name == 'all':
        return AdmitAll()
    if name == 'wrong_only':
        return AdmitWrongOnly()
    if name == 'random_matched':
        return AdmitRandomMatched(int(cfg.get('random_seed', 0)))
    raise ValueError(name)


# ---------------------------------------------------------------------------------------------------- the method
class RamenErrorAdmission(Ramen):
    """Ramen whose write step is gated by a warm-up rule and an admission rule (ORACLE for wrong_only).
    With warmup='never' (or admission='all') it is Ramen, prediction for prediction."""

    records_labels = True  # the harness passes the true labels to forward(x, labels=...)

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.cache = [LabeledPriorityCache(max_capacity=self.cfg['max_capacity'], key_dim=self.feat_dim,
                                           value_dim=self.grad_dim, device=self.device, dtype=self.dtype,
                                           priority_dtype=self.priority_dtype)
                      for _ in range(self.num_classes)]
        self.warmup = WARMUP_RULES[self.cfg.get('warmup', 'never')](int(self.cfg.get('warmup_k', 0)))
        self.admission = make_admission(self.cfg)
        self.self_retrieval = self.cfg.get('self_retrieval', 'persist')
        assert self.self_retrieval in ('persist', 'temporary'), self.self_retrieval
        self.log = {k: [] for k in ('zs_pred', 'warm', 'admitted', 'vor_class', 'vor_label', 'vor_dist')}
        self.stats = []  # one row per batch: cache size and composition after the write

    def _sizes(self):
        return torch.tensor([c.size for c in self.cache], device=self.device)

    def _voronoi_cell(self, feats):
        """Nearest entry of the whole cache (all queues) to each query: its filed class (the cell's class, i.e. the
        1-NN prediction), its true label (diagnostic) and the distance. -1 / inf when the cache is empty."""
        full = [c for c in self.cache if c.size]
        B = feats.shape[0]
        if not full:
            return (torch.full((B,), -1, device=self.device, dtype=torch.long),) * 2 + \
                (torch.full((B,), float('inf'), device=self.device),)
        keys = torch.cat([c.keys[:c.size] for c in full])
        cls = torch.cat([torch.full((c.size,), i, device=self.device, dtype=torch.long)
                         for i, c in enumerate(self.cache) if c.size])
        lab = torch.cat([c.labels[:c.size] for c in full])
        dist = torch.cdist(feats.detach().to(keys.dtype), keys, compute_mode='use_mm_for_euclid_dist')
        d, j = dist.min(dim=1)
        return cls[j], lab[j], d.float()

    def _write(self, feats, grads, entropies, priorities, preds, labels, mask, undo=None):
        for b in torch.nonzero(mask.cpu()).squeeze(1).tolist():
            self.cache[preds[b]].add_one(feats[b], grads[b], entropies[b], priorities[b], labels[b], undo)

    def forward(self, x, labels=None):
        # Follows Ramen.forward (src/methods/Ramen.py @ 03ae0f7). CHANGED blocks: the write step, and the Voronoi log.
        if labels is None:
            raise ValueError('RamenErrorAdmission needs the true labels: run it through the harness (records_labels)')
        B = x.shape[0]
        labels = labels.to(self.device)

        feats = self.model.featurize(x)
        logits = self.model.classify(feats)
        init_preds = logits.argmax(-1)

        loss = self.loss_fn(logits)
        loss.backward()
        grads = self.model.get_by_sample_grad()

        with torch.no_grad():
            priorities = torch.arange(self.counter, self.counter + B, device=self.device, dtype=self.priority_dtype)
            entropies = softmax_entropy_none(logits)
            self.counter = self.counter + B

            # CHANGED (log only): Voronoi cell of each image in the cache as it stands before this batch's write
            vor_class, vor_label, vor_dist = self._voronoi_cell(feats)
            # CHANGED: gated write. Warm-up is decided on the cache as it stands before this batch.
            warm = self.warmup.warm(self._sizes(), init_preds)
            admitted = self.admission.admit(init_preds, labels, warm)
            preds = init_preds.tolist()
            undo = None
            if self.self_retrieval == 'temporary':
                undo = []  # write everyone (as Ramen), retrieve, then undo and re-write only the admitted
                self._write(feats, grads, entropies, priorities, preds, labels, torch.ones_like(admitted), undo)
            else:
                self._write(feats, grads, entropies, priorities, preds, labels, admitted)

            retrieved_grads_sum = torch.zeros_like(grads)
            num_class_sum = 0
            for c in range(self.num_classes):
                if self.cache[c].size == 0:
                    continue
                retrieved_grads, _, ents, sorted_dist = self.cache[c].query(feats, topk=self.cfg['topk'])
                weights = torch.exp(-ents) * torch.exp(-self.beta * sorted_dist)
                retrieved_grads_sum += (retrieved_grads * weights.unsqueeze(dim=2)).sum(dim=1)
                num_class_sum += 1

            retrieved_grads = retrieved_grads_sum / num_class_sum
            self.model.set_by_sample_grad(retrieved_grads)

            if undo is not None:  # CHANGED: keep only the admitted images in the cache
                LabeledPriorityCache.undo(undo)
                self._write(feats, grads, entropies, priorities, preds, labels, admitted)

            self._log_batch(init_preds, warm, admitted, vor_class, vor_label, vor_dist, labels)

        self.model.step_and_zero_grad()
        with torch.no_grad():
            logits = self.model(x)
        self.model.reset_parameters()
        return logits

    def _log_batch(self, init_preds, warm, admitted, vor_class, vor_label, vor_dist, labels):
        for k, v in (('zs_pred', init_preds), ('warm', warm), ('admitted', admitted), ('vor_class', vor_class),
                     ('vor_label', vor_label), ('vor_dist', vor_dist)):
            self.log[k].append(v.cpu().numpy())
        sizes = self._sizes()
        n = int(sizes.sum())
        pure = sum(int((c.labels[:c.size] == i).sum()) for i, c in enumerate(self.cache))
        self.stats.append({'batch': len(self.stats), 'cache_size': n, 'cache_pure': pure,
                           'queues_ge_k': int((sizes >= max(self.warmup.k, 1)).sum()),
                           'n_warm': int(warm.sum()), 'n_admitted': int(admitted.sum()),
                           'n_zs_wrong': int((init_preds != labels).sum())})

    def save_log(self, prefix):
        np.savez_compressed(prefix + '_ealog.npz', **{k: np.concatenate(v) for k, v in self.log.items()})

    def reset(self):
        super().reset()
        for c in self.cache:
            c.labels.fill_(-1)


def softmax_entropy_none(logits):
    from methods.losses import softmax_entropy
    return softmax_entropy(logits, reduction='none')
