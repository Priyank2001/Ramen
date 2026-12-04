"""
Run update-direction variants on one or more datasets (cached in new_experiments/results/ like every exp.run()).

Smoke (200 images per domain, separate folder; dir_off must equal Ramen on 100.00% of images):
    CUDA_VISIBLE_DEVICES=0 python run_direction.py ImageNetC5K 0 --smoke smoke
Full runs, detached (default: every variant except dir_off):
    CUDA_VISIBLE_DEVICES=0 setsid nohup python run_direction.py ImageNetC5K,EuroSAT 0 > logs/gpu0.log 2>&1 < /dev/null &
    ... --runs dir_entry_l2,dir_centred      # a subset
"""
import gc
import sys
import time

import pandas as pd
import torch

from dir_configs import FULL_RUNS, VARIANTS
from dir_experiment import DirectionExperiment

pd.set_option('display.width', 200)


def run(exp, names):
    for name in names:
        t = time.time()
        exp.run(name)
        gc.collect()
        torch.cuda.empty_cache()
        print(f'[{time.strftime("%H:%M:%S")}] {exp.dataset} seed {exp.seed}: {name} done in '
              f'{(time.time() - t) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    datasets, seed = sys.argv[1].split(','), int(sys.argv[2])
    smoke = sys.argv[sys.argv.index('--smoke') + 1] if '--smoke' in sys.argv else None
    names = sys.argv[sys.argv.index('--runs') + 1].split(',') if '--runs' in sys.argv else \
        (list(VARIANTS) if smoke else FULL_RUNS)
    unknown = set(names) - set(VARIANTS)
    if unknown:
        sys.exit(f'unknown runs: {sorted(unknown)}')
    failed = []
    for ds in datasets:
        kw = dict(n_per_domain=200, results_dir=smoke) if smoke else {}
        exp = DirectionExperiment(ds, seed=seed, **kw)
        run(exp, ['NoAdapt', 'Ramen', *names])
        print(exp.table(['NoAdapt', 'Ramen', *names]).round(3).to_string(), flush=True)
        if 'dir_off' in names and not exp.sanity_check('dir_off'):
            failed.append(ds)
        del exp
        gc.collect()
    if failed:
        sys.exit(f'SANITY CHECK FAILED: {failed}')
