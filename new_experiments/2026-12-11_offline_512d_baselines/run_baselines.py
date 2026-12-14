"""CLI runner for causal offline 512-D VLM TTA baselines on cached NoAdapt & Ramen features.

Usage:
    CUDA_VISIBLE_DEVICES=0 /home/liyana/anaconda3/envs/tta/bin/python run_baselines.py --smoke
    CUDA_VISIBLE_DEVICES=0 /home/liyana/anaconda3/envs/tta/bin/python run_baselines.py
    CUDA_VISIBLE_DEVICES=0 /home/liyana/anaconda3/envs/tta/bin/python run_baselines.py --datasets EuroSAT,ImageNetC5K
"""
import argparse
import json
import os
import time
import numpy as np
import torch

from b512_configs import DATASETS, METHODS, OUT_DIR, SMOKE_DIR, SOURCES
from b512_data import CachedFeatures
from b512_methods import build_adapter


def domain_avg_acc(preds, labels, domains):
    accs = []
    for d in np.unique(domains):
        m = domains == d
        accs.append(float((preds[m] == labels[m]).mean()) * 100.0)
    return float(np.mean(accs))


def run_dataset(dataset, methods, sources, limit=None, out_dir=OUT_DIR, device='cuda'):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    data = CachedFeatures(dataset, seed=0, limit=limit)
    frame = data.frame()
    labels = frame['label'].to_numpy()
    domains = frame['domain'].to_numpy()
    zs_pred = frame['zs_pred'].to_numpy()
    ramen_pred = frame['ramen_pred'].to_numpy()
    n = len(frame)

    zs_acc = domain_avg_acc(zs_pred, labels, domains)
    ramen_acc = domain_avg_acc(ramen_pred, labels, domains)
    print(f"\n=== {dataset} (N={n:,}, C={data.num_classes}, NoAdapt={zs_acc:.2f}%, Ramen={ramen_acc:.2f}%) ===",
          flush=True)

    summary = dict(
        dataset=dataset, n=n, num_classes=data.num_classes,
        floor=DATASETS[dataset]['floor'],
        NoAdapt_acc=zs_acc, Ramen_acc=ramen_acc,
        runs={},
    )
    preds_bundle = dict(
        label=labels, domain=domains, zs_pred=zs_pred, ramen_pred=ramen_pred,
    )

    for source in sources:
        feats, base_logits = data.features_and_logits(source, device=device)
        expected_base = zs_pred if source == 'NoAdapt' else ramen_pred

        # Mandatory sanity check: identity must reproduce cached source predictions on 100.00%.
        id_preds, _ = build_adapter('IdentityAdapter', {}).run(feats, base_logits, data.text_head, device=device)
        same = int((id_preds == expected_base).sum())
        pct = 100.0 * same / n
        print(f"  [SANITY {source}] identity == cached {source}: {same:,} of {n:,} ({pct:.4f}%)", flush=True)
        assert same == n, f"Sanity failed for {dataset} {source}: {same}/{n}"

        for mname in methods:
            if mname == 'identity':
                continue
            spec = METHODS[mname]
            tm = time.time()
            adapter = build_adapter(spec['cls'], spec['cfg'])
            preds, stats = adapter.run(feats, base_logits, data.text_head, device=device)
            dt = time.time() - tm

            acc = domain_avg_acc(preds, labels, domains)
            vs_ramen = acc - ramen_acc
            vs_zs = acc - zs_acc
            n_correct = int((preds == labels).sum())
            fixed_vs_zs = int(((zs_pred != labels) & (preds == labels)).sum())
            broken_vs_zs = int(((zs_pred == labels) & (preds != labels)).sum())
            fixed_vs_ramen = int(((ramen_pred != labels) & (preds == labels)).sum())
            broken_vs_ramen = int(((ramen_pred == labels) & (preds != labels)).sum())
            same_as_ramen = int((preds == ramen_pred).sum())

            key = f"{source}__{mname}"
            preds_bundle[key] = preds.astype(np.int32)
            summary['runs'][key] = dict(
                source=source, method=mname,
                acc=acc, vs_ramen=vs_ramen, vs_zs=vs_zs,
                n_correct=n_correct,
                fixed_vs_zs=fixed_vs_zs, broken_vs_zs=broken_vs_zs,
                fixed_vs_ramen=fixed_vs_ramen, broken_vs_ramen=broken_vs_ramen,
                same_as_ramen=same_as_ramen,
                elapsed_s=round(dt, 2),
                stats=stats,
            )
            print(
                f"  {source:7s} | {mname:17s} | acc={acc:6.2f}% | vs_Ramen={vs_ramen:+6.2f} "
                f"| vs_ZS={vs_zs:+6.2f} | fix/brk(ZS)={fixed_vs_zs:,}/{broken_vs_zs:,} | {dt:.1f}s",
                flush=True,
            )

    tag = f"n{limit}" if limit is not None else "nall"
    np.savez_compressed(os.path.join(out_dir, f"{dataset}_s0_{tag}_preds.npz"), **preds_bundle)
    with open(os.path.join(out_dir, f"{dataset}_s0_{tag}_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {dataset} ({time.time() - t0:.1f}s total)", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS.keys()))
    ap.add_argument('--methods', default=','.join(m for m in METHODS if m != 'identity'))
    ap.add_argument('--sources', default=','.join(SOURCES))
    ap.add_argument('--smoke', action='store_true', help='Run on first 2,000 images per dataset')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    sources = [s.strip() for s in args.sources.split(',') if s.strip()]
    limit = 2000 if args.smoke else None
    out_dir = SMOKE_DIR if args.smoke else OUT_DIR

    for ds in datasets:
        run_dataset(ds, methods, sources, limit=limit, out_dir=out_dir, device=args.device)


if __name__ == '__main__':
    main()
