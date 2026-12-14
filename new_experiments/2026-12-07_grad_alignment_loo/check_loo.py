"""
Correctness check of the leave-one-out active set (ImageNet-C smoke subset, seed 0, real stream order; GPU, ~1 min).

  G3' the parts (RamenGradientProbeLOO.queue_part over every non-empty queue) rebuild the leave-one-out update, so
      part_true / part_zs / part_other are additive shares of cos(g_hat, g_ce) also under exclusion; part_self == 0.
  G5  the update with exclusion equals Ramen's update minus the own term PLUS the zero-shot queue's next-nearest
      entry (k = 1): rebuilt by hand from the cache.

    CUDA_VISIBLE_DEVICES=2 python check_loo.py ImageNetC5K | tee logs/check_loo_ImageNetC5K.log
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), '2026-11-18_grad_alignment'))
from alignment import cosine  # noqa: E402
from check_gradients import batches  # noqa: E402

from loo_configs import LOO_RUN, RUNS  # noqa: E402
from loo_experiment import LOOExperiment  # noqa: E402


def main():
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'ImageNetC5K'
    e = LOOExperiment(dataset, seed=0, n_per_domain=200, results_dir='smoke')
    e.exp.load()
    m = e.exp.build_method(*RUNS[LOO_RUN])
    dev = m.device
    stream = [(x.to(dev), y.to(dev)) for x, y in batches(e.exp, 6)]
    for x, y in stream[:-1]:
        m(x, labels=y)
    x, y = stream[-1]
    feats = m.model.featurize(x)
    logits = m.model.classify(feats)
    m.loss_fn(logits).backward()
    own = m.model.get_by_sample_grad()
    m.model.optimizer.zero_grad()
    zs = logits.argmax(-1)
    slot = m.write(feats, own, logits, zs)
    update = m.retrieve(feats, own).float()
    nq = m.stats['nonempty_queues'][-1]

    rebuilt = torch.zeros_like(update)
    own_total = torch.zeros_like(update)
    for c in range(m.num_classes):
        if m.cache[c].size:
            rest, own_c = m.queue_part(feats, torch.full_like(y, c), zs, slot, nq)
            rebuilt += rest + own_c
            own_total += own_c
    rel = ((rebuilt - update).norm(dim=1) / update.norm(dim=1)).max().item()
    g3 = rel < 1e-2 and own_total.abs().max().item() == 0
    print(f"  G3' {nq} queues: max relative error {rel:.2e}; own-entry part max |.| = {own_total.abs().max().item()}")

    # G5: by hand, k = 1, beta = 0. Ramen's update (no exclusion) minus own term plus the next-nearest other entry
    m.exclude_self = False
    ramen = m.retrieve(feats, own).float()
    m.exclude_self = True
    hand = ramen.clone()
    stored = (slot >= 0).nonzero(as_tuple=True)[0]
    for b in stored.tolist():
        cache = m.cache[int(zs[b])]
        d = torch.cdist(feats[b:b + 1].half(), cache.keys[:cache.size], compute_mode='use_mm_for_euclid_dist')[0]
        d[slot[b]] = float('inf')
        hand[b] -= (cache.values[slot[b]] * torch.exp(-cache.entropies[slot[b]])).float() / nq
        if torch.isfinite(d.min()):
            j = int(d.argmin())
            hand[b] += (cache.values[j] * torch.exp(-cache.entropies[j])).float() / nq
    c5 = cosine(hand, update).min().item()
    print(f'  G5 by-hand update vs leave-one-out update on {len(stored)} stored images: min cos {c5:.6f}; '
          f'images whose update changed vs Ramen: {int((cosine(ramen, update) < 0.999999).sum())} of {len(y)}')
    for k, ok in {"G3'": g3, 'G5': c5 > 0.9999}.items():
        print(f'{k}: {"PASS" if ok else "FAIL"}')


if __name__ == '__main__':
    main()
