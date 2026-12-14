"""
DomainNet held-out runs (README "Pre-registered").

    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    $PY run_dist_keep.py DomainNet 0 --smoke                       # dk_off == Ramen on 100.00%, else exit 1
    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_dist_keep.py DomainNet 0 1 2 > logs/gpu0.log 2>&1 < /dev/null &
Per seed: Ramen, dist_keep (and NoAdapt on seed 0); --names=Ramen,dist_keep restricts the list. Prints 'done' at the end.
"""
import gc
import sys
import time

import torch

from dk_experiment import DistKeepExperiment


def timed(e, name):
    t = time.time()
    torch.cuda.reset_peak_memory_stats()
    e.run(name)
    gc.collect()
    torch.cuda.empty_cache()
    print(f'[{time.strftime("%H:%M:%S")}] {e.dataset} s{e.seed}: {name} finished in {(time.time() - t) / 60:.1f} min; '
          f'peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    smoke = '--smoke' in sys.argv
    dataset, seeds = args[0], [int(s) for s in args[1:]]
    for seed in seeds:
        e = DistKeepExperiment(dataset, seed=seed, smoke=smoke)
        names = ['Ramen', 'dk_off', 'dist_keep'] if smoke else ['Ramen', 'dist_keep'] + (['NoAdapt'] if seed == 0 else [])
        only = [a.split('=', 1)[1].split(',') for a in sys.argv if a.startswith('--names=')]
        names = [n for n in names if not only or n in only[0]]
        for name in names:
            timed(e, name)
        if smoke:
            ok = e.same_predictions('Ramen', 'dk_off')
            log = e.kept_log('dist_keep')
            print(f'smoke dist_keep: kept {log.n_kept.mean():.1f} of {log.n_nonempty.mean():.1f} queues per query '
                  f'({(log.n_kept / log.n_nonempty).mean():.1%})', flush=True)
            if not ok:
                sys.exit(1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
