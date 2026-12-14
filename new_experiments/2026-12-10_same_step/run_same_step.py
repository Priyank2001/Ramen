"""CLI: same-step arms, one GPU pass per dataset.

Smoke (200 images per domain, into smoke/):
    CUDA_VISIBLE_DEVICES=0 python run_same_step.py EuroSAT --smoke
Full, detached:
    CUDA_VISIBLE_DEVICES=0 setsid nohup python run_same_step.py ImageNetC5K,EuroSAT > logs/gpu0.log 2>&1 < /dev/null &
"""
import gc
import os
import sys
import time

import torch

from ss_experiment import HERE, SameStepExperiment

if __name__ == '__main__':
    datasets, smoke = sys.argv[1].split(','), '--smoke' in sys.argv
    failed = []
    for ds in datasets:
        t = time.time()
        kw = dict(n_per_domain=200, results_dir=os.path.join(HERE, 'smoke')) if smoke else {}
        e = SameStepExperiment(ds, **kw).run()
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
        print(f'[{time.strftime("%H:%M:%S")}] {ds}: done in {(time.time() - t) / 60:.1f} min, peak GPU {peak:.1f} GB',
              flush=True)
        if not e.sanity_check():
            failed.append(ds)
        del e
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        sys.exit(f'SANITY CHECK FAILED: {failed}')
    print('done')
