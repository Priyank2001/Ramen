"""
Checks the offline replay (pb_replay.MemoryReplay) against a GPU run: every entry that `dom_weight` used (its logged
top-8 support per query) is Ramen's nearest entry of its queue, so it must equal the replay's entry for that
(query, queue). Mismatches come from the ~0.5% of images filed differently on this server (cached zero-shot
predictions are from the other machine) and from fp16 distance ties.

    PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=0 ~/anaconda3/envs/tta/bin/python pb_check.py
"""
import numpy as np
import torch

from do_experiment import DomainOracleExperiment
from pb_replay import MemoryReplay
from pb_screen import CAPACITY, NUM_CLASSES, StreamFeatures

if __name__ == '__main__':
    ds = 'ImageNetC5K'
    e = DomainOracleExperiment(ds, seed=0)
    ids, w = e.support('dom_weight')
    filed = np.concatenate(e.stats('dom_weight')['filed_as'])        # in-env zero-shot queue of every image
    s = StreamFeatures(ds)
    print(f'zero-shot queue (cached, other server) == in-env queue on {(s.pred == filed).mean():.2%} of images')
    rp = MemoryReplay(s.Z, filed, s.batch, NUM_CLASSES[ds], CAPACITY[ds], 'cuda')   # in-env filing
    agree = total = self_hits = 0
    for b0, b1, nn, valid, _ in rp.batches():
        idb, wb = torch.as_tensor(ids[b0:b1], device='cuda'), torch.as_tensor(w[b0:b1], device='cuda')
        used = (idb >= 0) & (wb > 0)
        own = idb == torch.arange(b0, b1, device='cuda')[:, None]
        m = used & ~own                                                   # the replay excludes the query itself
        q = torch.arange(b1 - b0, device='cuda')[:, None].expand_as(idb)
        queue = torch.as_tensor(filed, device='cuda')[idb.clamp_min(0)]
        agree += int((nn[q[m], queue[m]] == idb[m]).sum())
        total += int(m.sum())
        self_hits += int((used & own).sum())
    print(f'dom_weight logged entries (self excluded) equal to the replay\'s entry: {agree:,} of {total:,} '
          f'({agree / total:.2%}); self entries logged {self_hits:,}')
