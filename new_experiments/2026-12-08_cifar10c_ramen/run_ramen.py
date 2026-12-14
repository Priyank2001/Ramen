"""Run baseline NoAdapt / Ramen on CIFAR-10-C (mixed stream, severity 5, CLIP ViT-B/32) on this server.

Results go to ./results (the shared new_experiments/results cache is not touched), so they can be
compared sample-by-sample with the cached runs from 2026-10-05/06.

    python run_ramen.py <seed> [<seed> ...] [--noadapt] [--smoke]
    --noadapt  also run NoAdapt (identical across seeds, so only needed once)
    --smoke    200 images per corruption, to check the pipeline before a full run
"""
import gc
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ramen_analysis import make_experiment  # noqa: E402

DATA_ROOT = '/home/liyana/priyank/data'


def run(seed, noadapt=False, smoke=False):
    exp = make_experiment('CIFAR10C', model='clip_vitbase32', tta_mode='mixed', batch_size=100,
                          n_per_domain=200 if smoke else None, seed=seed, num_workers=4,
                          data_root=DATA_ROOT, results_dir=os.path.join(HERE, 'results')).load()
    for algo in (['NoAdapt'] if noadapt else []) + ['Ramen']:
        df = exp.run(algo, use_cache=not smoke)
        acc = df.groupby('domain').correct.mean()
        print(f'seed {seed} {algo}: domain-avg {100 * acc.mean():.2f}% '
              f'({int(df.correct.sum()):,} of {len(df):,} correct)', flush=True)
    del exp
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    flags = {a for a in sys.argv[1:] if a.startswith('--')}
    seeds = [int(a) for a in sys.argv[1:] if not a.startswith('--')]
    for i, s in enumerate(seeds):
        run(s, noadapt='--noadapt' in flags and i == 0, smoke='--smoke' in flags)
