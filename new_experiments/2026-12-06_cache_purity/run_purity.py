"""
Run RamenPurity (Ramen + true-label purity log of every query's active set) and check it equals Ramen.

    cd new_experiments/2026-12-06_cache_purity
    CUDA_VISIBLE_DEVICES=2 python run_purity.py smoke /tmp/purity_smoke          # 200 images x 15 corruptions
    CUDA_VISIBLE_DEVICES=2 setsid nohup python run_purity.py run 0 1 2 3 4 > logs/run.log 2>&1 < /dev/null &

`run` writes new_experiments/results/ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s<seed>_purity_ramen{.pkl,_stats.pkl}
and prints, per seed, how many predictions equal the cached Ramen run (must be 100.00%).
"""
import sys
import time

import numpy as np

from experiment import CFG, RUN, make_local_experiment


def same_as(exp, a, b):
    pa, pb = exp.results[a].pred.to_numpy(), exp.results[b].pred.to_numpy()
    n = int((pa == pb).sum())
    print(f'  {a} vs {b}: {n:,} of {len(pa):,} identical ({n / len(pa):.2%})', flush=True)
    return n == len(pa)


def smoke(results_dir):
    exp = make_local_experiment('ImageNetC5K', seed=0, n_per_domain=200, results_dir=results_dir).load()
    exp.run('Ramen')
    exp.run('RamenPurity', name=RUN, cfg=CFG)
    ok = same_as(exp, RUN, 'Ramen')
    p = exp.method_stats[RUN]['purity']
    print('  logged keys:', sorted(p[0]), '| batches', len(p), '| mean n_active', np.concatenate([b['n_active'] for b in p]).mean())
    sys.exit(0 if ok else 1)


def run(seeds):
    for seed in seeds:
        t = time.time()
        exp = make_local_experiment('ImageNetC5K', seed=seed).load()
        exp.run('Ramen')  # cached
        exp.run('RamenPurity', name=RUN, cfg=CFG)
        same_as(exp, RUN, 'Ramen')
        print(f'[{time.strftime("%H:%M:%S")}] seed {seed} done in {(time.time() - t) / 60:.1f} min', flush=True)
        del exp


if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        smoke(sys.argv[2])
    else:
        run([int(s) for s in sys.argv[2:]])
