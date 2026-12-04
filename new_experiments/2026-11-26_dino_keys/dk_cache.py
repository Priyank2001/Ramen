"""
PriorityCache whose search and weight distances can come from two different embedding spaces.

    cache = TwoSpaceCache(max_capacity=300, search_dim=512, weight_dim=768, value_dim=D, device=dev,
                          dtype=torch.half, same_space=False)
    cache.add(search_keys, values, entropies, priorities, weight_keys=wk, tags=labels)
    values, entropies, weight_dist, search_dist, tags, ids = cache.query2(search_q, weight_q, topk=10)

The top-k entries are chosen by distance in the search space (same computation as PriorityCache.query); the
distances returned for the exp(-beta * d) weight are measured in the weight space between the query and those same
entries. With same_space=True no second key is stored and weight_dist is search_dist, so the cache behaves exactly
like PriorityCache. `tags` (true labels) and `ids` (stream index) are stored for logging only and never reach a prediction.
"""
import torch

from methods.Ramen import PriorityCache


class TwoSpaceCache(PriorityCache):

    def __init__(self, max_capacity, search_dim, weight_dim, value_dim, device, dtype, priority_dtype=None,
                 same_space=True):
        super().__init__(max_capacity, search_dim, value_dim, device, dtype, priority_dtype)
        self.same_space = same_space
        self.weight_keys = None if same_space else torch.empty((max_capacity, weight_dim), device=device, dtype=dtype)
        self.tags = torch.full((max_capacity,), -1, device=device, dtype=torch.long)
        self.ids = torch.full((max_capacity,), -1, device=device, dtype=torch.long)   # stream index, for logging

    def _slot(self, priority):
        """Insertion rule of PriorityCache.add: append while not full, else replace the lowest priority if newer."""
        if self.size < self.max_capacity:
            self.size += 1
            return self.size - 1
        min_idx = torch.argmin(self.priorities)
        return min_idx if priority > self.priorities[min_idx] else None

    def add(self, keys, values, entropies, priorities, weight_keys=None, tags=None, ids=None):
        keys = keys.detach().to(device=self.device, dtype=self.dtype)
        values = values.detach().to(device=self.device, dtype=self.dtype)
        for i in range(keys.shape[0]):
            slot = self._slot(priorities[i])
            if slot is None:
                continue
            self.keys[slot] = keys[i]
            self.values[slot] = values[i]
            self.priorities[slot] = priorities[i]
            self.entropies[slot] = entropies[i]
            if not self.same_space:
                self.weight_keys[slot] = weight_keys[i].detach().to(self.device, self.dtype)
            if tags is not None:
                self.tags[slot] = tags[i]
            if ids is not None:
                self.ids[slot] = ids[i]

    def query2(self, queries, weight_queries, topk):
        topk = min(topk, self.size)
        queries = queries.detach().to(device=self.device, dtype=self.dtype)
        dist = torch.cdist(queries, self.keys[:self.size], compute_mode='use_mm_for_euclid_dist')
        sorted_dist, indices = torch.topk(dist, k=topk, dim=1, largest=False, sorted=True)
        if self.same_space:
            weight_dist = sorted_dist
        else:
            wq = weight_queries.detach().to(device=self.device, dtype=self.dtype).float()
            weight_dist = (wq[:, None, :] - self.weight_keys[indices].float()).norm(dim=2).to(self.dtype)
        return (self.values[indices], self.entropies[indices], weight_dist, sorted_dist, self.tags[indices],
                self.ids[indices])
