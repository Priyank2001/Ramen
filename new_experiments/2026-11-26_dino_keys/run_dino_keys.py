"""
Run DINO-keys variants on one dataset and seed (cached in new_experiments/results/ like every exp.run()).

Smoke (200 images per domain, separate folder): dk_off must equal Ramen on 100.00% of images; also writes
beta_matched.json from the dk_off / dk_dino retrieved-distance medians (pre-registered rule in dk_configs.py):
    CUDA_VISIBLE_DEVICES=0 python run_dino_keys.py DomainNet 0 --smoke smoke
Full runs, one process per GPU, detached:
    CUDA_VISIBLE_DEVICES=0 setsid nohup python run_dino_keys.py DomainNet 0 --runs dk_dino \
        > logs/DomainNet_s0_gpu0.log 2>&1 < /dev/null &
"""
import gc
import json
import sys
import time

import numpy as np
import torch

from dk_experiment import BETA_FILE, DinoKeysExperiment


def run(exp, names):
    for name in names:
        t = time.time()
        exp.run(name)
        gc.collect()
        torch.cuda.empty_cache()
        print(f'[{time.strftime("%H:%M:%S")}] {exp.dataset} seed {exp.seed}: {name} done in '
              f'{(time.time() - t) / 60:.1f} min', flush=True)


def write_beta_matched(exp, base_beta):
    clip_med = float(np.median(exp.stat('dk_off', 'mean_weight_dist')))
    dino_med = float(np.median(exp.stat('dk_dino', 'mean_weight_dist')))
    beta = base_beta * clip_med / dino_med
    with open(BETA_FILE, 'w') as f:
        json.dump({'beta_matched': beta, 'clip_median_dist': clip_med, 'dino_median_dist': dino_med,
                   'base_beta': base_beta, 'source': 'smoke dk_off / dk_dino, 200 per domain, seed 0'}, f, indent=1)
    print(f'beta_matched = {base_beta} * {clip_med:.4f} / {dino_med:.4f} = {beta:.3f} -> {BETA_FILE}')


if __name__ == '__main__':
    dataset, seed = sys.argv[1], int(sys.argv[2])
    if '--smoke' in sys.argv:
        exp = DinoKeysExperiment(dataset, seed=seed, n_per_domain=200,
                                 results_dir=sys.argv[sys.argv.index('--smoke') + 1])
        names = ['NoAdapt', 'Ramen', *exp.variants]
        run(exp, names)
        print(exp.table(names).round(4).to_string())
        if not exp.sanity_check('dk_off', 'Ramen'):
            sys.exit('SANITY CHECK FAILED')
        if seed == 0:
            write_beta_matched(exp, exp.variants['dk_dino'][1]['beta'])
    else:
        exp = DinoKeysExperiment(dataset, seed=seed)
        names = sys.argv[sys.argv.index('--runs') + 1].split(',')
        unknown = set(names) - set(exp.variants) - {'NoAdapt', 'Ramen'}
        if unknown:
            sys.exit(f'unknown runs: {sorted(unknown)}')
        run(exp, names)
