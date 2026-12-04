"""
Run the raw-gradient step sweep on one dataset and seed (cached in new_experiments/results/ like every exp.run()).

Smoke (200 images per domain, separate folder; the run and arm sign_0.01 must equal Ramen on 100.00% of images):
    CUDA_VISIBLE_DEVICES=0 python run_sweep.py ImageNetC5K 0 --smoke smoke
Full run, detached:
    CUDA_VISIBLE_DEVICES=0 setsid nohup python run_sweep.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &
Several datasets one after another on one GPU:  python run_sweep.py CIFAR10C,EuroSAT 0
"""
import gc
import sys
import time

import pandas as pd
import torch

from sweep_experiment import SweepExperiment

pd.set_option('display.width', 200)


def run_one(dataset, seed, smoke_dir=None):
    t = time.time()
    kw = dict(n_per_domain=200, results_dir=smoke_dir) if smoke_dir else {}
    e = SweepExperiment(dataset, seed=seed, **kw).run()
    print(f'[{time.strftime("%H:%M:%S")}] {dataset} seed {seed}: done in {(time.time() - t) / 60:.1f} min', flush=True)
    print(e.table().round(4).to_string(), flush=True)
    print(e.grad_stats().to_string(), flush=True)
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
