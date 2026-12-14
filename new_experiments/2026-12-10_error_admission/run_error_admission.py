"""CLI: error-admission arms, one dataset after another on one GPU.

Smoke (200 images per domain, into smoke/; runs repo Ramen too and checks ramen32 == it):
    CUDA_VISIBLE_DEVICES=0 python run_error_admission.py EuroSAT --smoke
Full, detached:
    CUDA_VISIBLE_DEVICES=0 setsid nohup python run_error_admission.py ImageNetC5K,EuroSAT > logs/gpu0.log 2>&1 < /dev/null &
Optional: --arms ramen32,wrong_only   --seed 1
"""
import argparse
import gc
import os
import time

import torch

from ea_configs import ARMS
from ea_experiment import HERE, EAExperiment

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    failed = []
    for ds in a.datasets.split(','):
        t = time.time()
        kw = dict(n_per_domain=200, results_dir=os.path.join(HERE, 'smoke')) if a.smoke else {}
        e = EAExperiment(ds, seed=a.seed, **kw).run(a.arms.split(','))
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
        print(f'[{time.strftime("%H:%M:%S")}] {ds}: done in {(time.time() - t) / 60:.1f} min, peak GPU {peak:.1f} GB',
              flush=True)
        if a.smoke and not e.sanity_check():
            failed.append(ds)
        del e
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f'SANITY CHECK FAILED: {failed}')
    print('done')
