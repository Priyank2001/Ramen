"""
Run the aggregate-direction sweep (one pass, every arm) on one or more datasets.

Smoke (200 images per domain; run and arm 'ramen' must equal Ramen on 100.00% of images):
    CUDA_VISIBLE_DEVICES=1 python run_agg.py ImageNetC5K 0 --smoke smoke
Full, detached:
    CUDA_VISIBLE_DEVICES=1 setsid nohup python run_agg.py ImageNetC5K,EuroSAT 0 > logs/agg_gpu1.log 2>&1 < /dev/null &
"""
import gc
import sys
import time

import pandas as pd
import torch

from agg_experiment import AggregateSweepExperiment

pd.set_option('display.width', 250)


def run_one(dataset, seed, smoke_dir=None):
    t = time.time()
    kw = dict(n_per_domain=200, results_dir=smoke_dir) if smoke_dir else {}
    e = AggregateSweepExperiment(dataset, seed=seed, **kw).run()
    print(f'[{time.strftime("%H:%M:%S")}] {dataset} seed {seed}: aggsweep done in {(time.time() - t) / 60:.1f} min',
          flush=True)
    print(e.table().round(3).to_string(), flush=True)
    print(e.source_cosines().round(3).to_string(), flush=True)
    ok = e.sanity_check()
    del e
    gc.collect()
    torch.cuda.empty_cache()
    return ok


if __name__ == '__main__':
    datasets, seed = sys.argv[1].split(','), int(sys.argv[2])
    smoke = sys.argv[sys.argv.index('--smoke') + 1] if '--smoke' in sys.argv else None
    failed = [d for d in datasets if not run_one(d, seed, smoke)]
    if failed:
        sys.exit(f'SANITY CHECK FAILED: {failed}')
