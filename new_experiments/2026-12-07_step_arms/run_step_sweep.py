"""
CLI runner for the step-arm sweep.

    cd new_experiments/2026-12-07_step_arms
    PY=~/miniconda3/envs/RAMEN/bin/python
    # smoke (200 per domain, shrunk memory for BOTH Ramen and the sweep, asserts re-aggregation == Ramen):
    CUDA_VISIBLE_DEVICES=0 $PY run_step_sweep.py ImageNetC5K 0 --smoke smoke --capacity 10
    # full seed-0 screen, detached:
    CUDA_VISIBLE_DEVICES=1 setsid nohup $PY run_step_sweep.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &
"""
import argparse
import gc
import time

import pandas as pd
import torch

from sa_experiment import StepSweepExperiment


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('seed', type=int, default=0, nargs='?')
    p.add_argument('--smoke', default=None, help='results_dir for a 200-per-domain smoke test')
    p.add_argument('--results-dir', default='results', help='results_dir for full runs (default: local results/)')
    p.add_argument('--capacity', type=int, default=None, help='smoke only: max_capacity for Ramen and the sweep')
    p.add_argument('--rerun', action='store_true')
    args = p.parse_args()

    t0 = time.time()
    out_dir = args.smoke if args.smoke else args.results_dir
    e = StepSweepExperiment(args.dataset, seed=args.seed, n_per_domain=200 if args.smoke else None,
                            results_dir=out_dir, capacity=args.capacity)
    e.run(use_cache=not args.rerun)
    if not e.sanity_check():
        raise RuntimeError('Sanity check failed: run or ramen arm != cached Ramen')

    pd.set_option('display.max_columns', 30)
    pd.set_option('display.width', 220)
    print(f'\n=== {args.dataset} (seed {args.seed}, floor={e.floor}) ===', flush=True)
    print(e.table().round(4).to_string(), flush=True)
    print('\n--- re-query diagnostics (per image) ---', flush=True)
    print(e.requery_diagnostics().round(4).to_string(), flush=True)
    print('\n--- pre-registered verdicts ---', flush=True)
    print(e.verdicts().round(3).to_string(), flush=True)
    print(f'\n[{time.strftime("%H:%M:%S")}] done in {(time.time() - t0) / 60:.1f} min', flush=True)

    del e
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
