"""CLI: DLAE boundary tables for Ramen's adapted logits and the zero-shot logits, per dataset and alpha (CPU only).

    python run_boundary.py CIFAR10C,CIFAR100C,ImageNetC5K,DomainNet,EuroSAT [--smoke] [--alphas 0.5,0.8,1,2,3.2]

Output: results/<dataset>_s0_a<alpha>.pkl = bd_data.CachedLogits.frame() joined with the DynamicLogitAdjustment table
of Ramen's logits (columns r_*) and of the zero-shot logits (columns z_*), plus r_kappa / z_kappa (text similarity of
the two classes of each image). Every run includes the dataset's pre-registered alpha and the sweep.

--smoke: first 3,000 images only, nothing saved. Checks the numpy port against a line-by-line transcription of DLAE's
torch code (reference_dlae) and the logits' argmax against the cached predictions.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from bd_data import DATASETS, SOURCES, SWEEP_ALPHAS, CachedLogits
from bd_rule import DynamicLogitAdjustment, semantic_consistency

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = {'Ramen': 'r_', 'NoAdapt': 'z_'}


def table_path(dataset, alpha, seed=0):
    return os.path.join(HERE, 'results', f'{dataset}_s{seed}_a{alpha:g}.pkl')


def reference_dlae(logits, alpha):
    """DLAE's own code path (utils.get_clip_logits single-image branch + run_test_dlae state), transcribed in torch.
    Returns (pred2, pred) per image = (unadjusted, adjusted) predictions. Only for checking the port."""
    import torch

    def exp_decay(x, alpha=2.5, beta=0):
        return torch.exp(-alpha * x + beta)

    def logits_adjustment(logits, dif, counter, count, alpha):
        prob = counter / count
        return logits * exp_decay(x=prob, alpha=-alpha * dif + alpha)

    C = logits.shape[1]
    counter = torch.ones(C, dtype=torch.float64)
    count = torch.tensor(float(C), dtype=torch.float64)
    conf_counter = torch.zeros(C, dtype=torch.float64)
    conf_count = torch.zeros(C, dtype=torch.float64)
    out = []
    for s in torch.from_numpy(np.asarray(logits, dtype=np.float64)):
        clip_logits = s[None]
        prob_map2 = clip_logits.softmax(1)
        pred2 = int(clip_logits.topk(1, 1, True, True)[1].t()[0])
        clip_logits = logits_adjustment(clip_logits, prob_map2.squeeze(0)[pred2].item() - conf_counter[pred2].item(),
                                        counter, count, alpha)
        prob_map = clip_logits.softmax(1)
        pred = int(clip_logits.topk(1, 1, True, True)[1].t()[0])
        counter[pred] += 1
        count = count + 1
        conf = prob_map.squeeze(0)[pred].item()
        conf_counter[pred] = (conf_counter[pred] * conf_count[pred] + conf) / (conf_count[pred] + 1)
        conf_count[pred] += 1
        out.append((pred2, pred))
    return np.array(out)


def build(dataset, alphas, limit=None):
    """{alpha: per-image frame} for one dataset."""
    data = CachedLogits(dataset, limit=limit)
    frame = data.frame()
    tables = {a: frame.copy() for a in alphas}
    for source in SOURCES:
        logits = data.logits(source)
        for a in alphas:
            t0 = time.time()
            t = DynamicLogitAdjustment(data.num_classes, a).run(logits)
            t['kappa'] = semantic_consistency(data.text_head, t['pred_raw'].to_numpy(), t['pred_adj'].to_numpy())
            for col in t.columns:
                tables[a][PREFIX[source] + col] = t[col].to_numpy()
            print(f'  {dataset} {source} alpha={a:g}: {int(t.boundary.sum()):,} of {len(t):,} boundary '
                  f'({t.boundary.mean():.2%}), {time.time() - t0:.0f}s', flush=True)
        if limit is not None:
            ref = reference_dlae(logits, alphas[0])
            mine = tables[alphas[0]][[PREFIX[source] + 'pred_raw', PREFIX[source] + 'pred_adj']].to_numpy()
            same = (ref == mine).all(axis=1)
            print(f'  port check {source} alpha={alphas[0]:g}: identical (pred2, pred) on {int(same.sum()):,} of {len(same):,}')
            assert same.all(), 'numpy port disagrees with the DLAE transcription'
        del logits
    return tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--alphas', default=None, help='comma list; default = pre-registered alpha + sweep')
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    for ds in args.datasets.split(','):
        main_alpha = DATASETS[ds]['alpha']
        alphas = [float(a) for a in args.alphas.split(',')] if args.alphas else \
            [main_alpha] + [a for a in SWEEP_ALPHAS if a != main_alpha]
        print(f'{ds}: alphas {alphas}', flush=True)
        tables = build(ds, alphas, limit=3000 if args.smoke else None)
        t = tables[alphas[0]]
        for src, col in (('Ramen', 'ramen_pred'), ('NoAdapt', 'zs_pred')):
            agree = int((t[PREFIX[src] + 'pred_raw'] == t[col]).sum())
            print(f'  argmax of {src} logits == cached {src} pred on {agree:,} of {len(t):,} ({agree / len(t):.3%})')
            assert agree / len(t) >= 0.999, 'pre-registered gate failed: logits do not reproduce the cached predictions'
        if not args.smoke:
            for a, tab in tables.items():
                tab.to_pickle(table_path(ds, a))
            print(f'  saved {len(tables)} tables', flush=True)


if __name__ == '__main__':
    main()
