"""
RamenDinoKeys: Ramen whose "how close is this cached entry" can be measured in DINOv2's embedding space.

Ramen measures the distance between a query and a cached entry in CLIP space and uses it twice:
  search: which k entries of each class queue are retrieved (k nearest),
  weight: how much each retrieved gradient counts, exp(-beta * d).
Config keys (on top of cfg/<dataset>/Ramen.yaml):
  search_space: clip | dino     space for the k-nearest search          (Ramen: clip)
  weight_space: clip | dino     space for d in exp(-beta * d)            (Ramen: clip)
  beta:                         distance temperature                     (DomainNet Ramen: 5)
Everything else is Ramen's: values are CLIP entropy gradients, filing is by CLIP zero-shot prediction, the step,
prediction and reset are unchanged. search_space = weight_space = clip reproduces Ramen exactly.

    method = RamenDinoKeys(clip_model, datasets, args)   # args.key_spaces = {'dino': DinoV2KeySpace(...)}
    logits = method(x, labels=y)                          # labels are logged only (true-class weight share)

LOGGING USES TRUE LABELS (stats['true_share']): the share of a sample's retrieval weight that sits on entries whose
true label equals the sample's. It is a diagnostic, never used to predict.
"""
import numpy as np
import torch

from methods.Ramen import Ramen
from methods.losses import softmax_entropy

from dk_cache import TwoSpaceCache
from dk_spaces import ClipKeySpace


class RamenDinoKeys(Ramen):
    records_labels = True   # the harness then calls forward(x, labels=y); labels go to the logs only

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        spaces = {'clip': ClipKeySpace(self.feat_dim), **getattr(args, 'key_spaces', {})}
        self.search_space = spaces[self.cfg.get('search_space', 'clip')]
        self.weight_space = spaces[self.cfg.get('weight_space', 'clip')]
        self.same_space = self.search_space is self.weight_space
        del self.cache   # free Ramen's queues before allocating ours
        torch.cuda.empty_cache()
        self.cache = [TwoSpaceCache(max_capacity=self.cfg['max_capacity'], search_dim=self.search_space.dim,
                                    weight_dim=self.weight_space.dim, value_dim=self.grad_dim, device=self.device,
                                    dtype=self.dtype, priority_dtype=self.priority_dtype, same_space=self.same_space)
                      for _ in range(self.num_classes)]
        self.stats = {'search_space': self.search_space.name, 'weight_space': self.weight_space.name,
                      'beta': self.beta, 'true_share': [], 'mean_weight_dist': [], 'mean_search_dist': [],
                      'total_weight': [], 'self_weight': []}

    def embed(self, x, clip_feats):
        search = self.search_space.embed(x, clip_feats)
        weight = search if self.same_space else self.weight_space.embed(x, clip_feats)
        return search, weight

    def forward(self, x, labels=None):
        # Ramen.forward (src/methods/Ramen.py) with the cache keys/distances taken from the chosen spaces
        B = x.shape[0]
        feats = self.model.featurize(x)
        logits = self.model.classify(feats)
        init_preds = logits.argmax(-1)
        loss = self.loss_fn(logits)
        loss.backward()
        grads = self.model.get_by_sample_grad()

        with torch.no_grad():
            search_keys, weight_keys = self.embed(x, feats)
            tags = labels.to(self.device) if labels is not None else torch.full((B,), -1, device=self.device)

            ids = torch.arange(self.counter, self.counter + B, device=self.device, dtype=torch.long)
            priorities = torch.arange(self.counter, self.counter + B, device=self.device, dtype=self.priority_dtype)
            entropies = softmax_entropy(logits, reduction='none')
            self.counter = self.counter + B
            for b in range(B):
                self.cache[init_preds[b]].add(keys=search_keys[b:b + 1], values=grads[b:b + 1],
                                              entropies=entropies[b:b + 1], priorities=priorities[b:b + 1],
                                              weight_keys=weight_keys[b:b + 1], tags=tags[b:b + 1],
                                              ids=ids[b:b + 1])

            retrieved_grads_sum = torch.zeros_like(grads)
            num_class_sum = 0
            log = _RetrievalLog(B, self.device)
            for c in range(self.num_classes):
                if self.cache[c].size == 0:
                    continue
                values, ent, weight_dist, search_dist, entry_tags, entry_ids = \
                    self.cache[c].query2(search_keys, weight_keys, topk=self.cfg['topk'])
                weights = torch.exp(-ent)
                weights = weights * torch.exp(-self.beta * weight_dist)
                retrieved_grads_sum += (values * weights.unsqueeze(dim=2)).sum(dim=1)
                num_class_sum += 1
                log.add(weights, weight_dist, search_dist, entry_tags == tags[:, None], entry_ids == ids[:, None])

            self.model.set_by_sample_grad(retrieved_grads_sum / num_class_sum)
            log.write_to(self.stats)

        self.model.step_and_zero_grad()
        with torch.no_grad():
            logits = self.model(x)
        self.model.reset_parameters()
        return logits


class _RetrievalLog:
    """Per-sample sums over all queues of one batch: weight, weight on same-true-label entries, on the sample's own
    entry (written before retrieval, so it retrieves itself), and distances."""

    def __init__(self, B, device):
        self.w = torch.zeros(B, device=device)
        self.w_true = torch.zeros(B, device=device)
        self.w_self = torch.zeros(B, device=device)
        self.wd = torch.zeros(B, device=device)
        self.sd = torch.zeros(B, device=device)
        self.n = 0

    def add(self, weights, weight_dist, search_dist, same_label, is_self):
        w = weights.float()
        self.w += w.sum(1)
        self.w_true += (w * same_label).sum(1)
        self.w_self += (w * is_self).sum(1)
        self.wd += weight_dist.float().sum(1)
        self.sd += search_dist.float().sum(1)
        self.n += weights.shape[1]

    def write_to(self, stats):
        stats['true_share'].append((self.w_true / self.w.clamp_min(1e-12)).cpu().numpy().astype(np.float32))
        stats['total_weight'].append(self.w.cpu().numpy().astype(np.float32))
        stats['self_weight'].append(self.w_self.cpu().numpy().astype(np.float32))
        stats['mean_weight_dist'].append((self.wd / max(self.n, 1)).cpu().numpy().astype(np.float32))
        stats['mean_search_dist'].append((self.sd / max(self.n, 1)).cpu().numpy().astype(np.float32))
