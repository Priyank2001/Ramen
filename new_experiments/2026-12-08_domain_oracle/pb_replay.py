"""
Offline replay of Ramen's memory: for every query, Ramen's retrieved entry (k = 1) in every non-empty class queue.

Reproduces src/methods/Ramen.py's write rule exactly, including the fp16 priority counter: priorities are
float16(arange(counter, counter + B)); a full queue replaces its first lowest-priority slot (torch.argmin) only if the
new priority is strictly larger. So after 65,520 inserts (fp16 inf) full queues stop changing, and ties from fp16
rounding (> 2,048) behave as in Ramen. Writes happen for the whole batch, in batch order, before retrieval.

Inputs come from the cached zero-shot (NoAdapt) run: z (fp16 features, Ramen's keys) and the zero-shot predictions.
The cache comes from another machine; Ramen re-run here files about 0.5% of images differently.

    rp = MemoryReplay(Z, pred, batch, num_classes=1000, capacity=75, device='cuda')
    for b0, b1, nn_idx, valid in rp.batches():
        # nn_idx (B, C): stream position of Ramen's entry from queue c for query b0 + row (-1 / valid False if none),
        # with the query's own entry excluded (j != i)
"""
import numpy as np
import torch


class MemoryReplay:

    def __init__(self, Z, pred, batch, num_classes, capacity, device):
        self.Z = torch.as_tensor(np.asarray(Z), dtype=torch.float16, device=device)
        self.pred, self.batch = np.asarray(pred), np.asarray(batch)
        self.C, self.K, self.device = num_classes, capacity, device
        self.slot_pos = np.full((num_classes, capacity), -1, dtype=np.int64)   # stream position in each slot
        self.slot_pri = np.full((num_classes, capacity), -np.inf, dtype=np.float16)
        self.size = np.zeros(num_classes, dtype=np.int64)
        self.counter = 0

    def _write(self, b0, b1):
        pri = np.arange(self.counter, self.counter + (b1 - b0), dtype=np.float64).astype(np.float16)
        self.counter += b1 - b0
        for i, p in zip(range(b0, b1), pri):
            c = self.pred[i]
            if self.size[c] < self.K:
                s = self.size[c]
                self.size[c] += 1
            else:
                s = int(np.argmin(self.slot_pri[c]))
                if not p > self.slot_pri[c, s]:
                    continue
            self.slot_pos[c, s], self.slot_pri[c, s] = i, p

    def batches(self):
        starts = np.flatnonzero(np.r_[True, self.batch[1:] != self.batch[:-1]])
        ends = np.r_[starts[1:], len(self.batch)]
        for b0, b1 in zip(starts, ends):
            self._write(b0, b1)
            pos = torch.as_tensor(self.slot_pos, device=self.device)            # (C, K)
            filled = pos >= 0
            keys = self.Z[pos.clamp_min(0).flatten()].float()                   # (C*K, D)
            q = self.Z[b0:b1].float()
            d = torch.cdist(q, keys).view(b1 - b0, self.C, self.K)
            own = pos[None, :, :] == torch.arange(b0, b1, device=self.device)[:, None, None]
            d = d.masked_fill(~filled[None] | own, float('inf'))
            dmin, arg = d.min(dim=2)                                            # (B, C)
            valid = torch.isfinite(dmin)
            nn_idx = pos.gather(1, arg.T).T.masked_fill(~valid, -1)            # pos[c, arg[b, c]]
            yield b0, b1, nn_idx, valid, dmin
