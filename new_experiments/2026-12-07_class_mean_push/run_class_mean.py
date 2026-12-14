"""
CLI runner for the class-mean push-vector experiment.

    cd new_experiments/2026-12-07_class_mean_push
    CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/RAMEN/bin/python run_class_mean.py CIFAR100C 0 --smoke smoke
    CUDA_VISIBLE_DEVICES=2 setsid nohup ~/miniconda3/envs/RAMEN/bin/python run_class_mean.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &
"""
import argparse
import gc
import time

import pandas as pd
import torch

from cm_configs import ARMS_SEEDS, RUN_NAME_SEEDS
from cm_experiment import ClassMeanExperiment


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('seed', type=int, default=0, nargs='?')
    p.add_argument('--smoke', default=None, help='results_dir for 200-per-domain smoke test')
    p.add_argument('--rerun', action='store_true')
    p.add_argument('--seeds-set', action='store_true',
                   help='slim ARMS_SEEDS, run name cm_push_seeds, no entry log (seeds 1-4 confirmation)')
    args = p.parse_args()

    t0 = time.time()
    n_per = 200 if args.smoke else None
    extra = dict(arms=ARMS_SEEDS, run_name=RUN_NAME_SEEDS) if args.seeds_set else {}
    e = ClassMeanExperiment(args.dataset, seed=args.seed, n_per_domain=n_per, results_dir=args.smoke, **extra)
    e.run(use_cache=not args.rerun)
    ok = e.sanity_check()
    if not ok:
        raise RuntimeError('Sanity check failed: run or ramen arm != cached Ramen')

    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 180)
    print(f'\n=== {args.dataset} (seed {args.seed}, floor={e.floor}) ===', flush=True)
    print(e.table().round(4).to_string(), flush=True)
    print('\n--- Causal class-mean classifiers alone (no gradient step) ---', flush=True)
    print(e.offline_proto_table().round(2).to_string(), flush=True)
    if e.entries is not None:
        from entry_analysis import EntryScreen
        s = EntryScreen(e)
        med, p99 = s.consistency()
        print(f'\n--- Per-entry log: {len(s.rows):,} entry rows; decomposition vs direct <g_hat, g_CE> rel. err '
              f'median {med:.2e}, p99 {p99:.2e} ---', flush=True)
        print(s.decomposition().round(4).to_string(), flush=True)
        print('\n--- Feature screen (uniform entries; AUC for proj > 0) ---', flush=True)
        print(s.feature_screen()[['auc', 'spearman_proj', 'entries', 'base_rate_helps']].round(3).to_string(), flush=True)
        print('\n--- Forced zs-queue vs true-class-queue entries ---', flush=True)
        print(s.forced_queues().round(4).to_string(), flush=True)
    print(f'\n[{time.strftime("%H:%M:%S")}] done in {(time.time() - t0) / 60:.1f} min', flush=True)

    del e
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
