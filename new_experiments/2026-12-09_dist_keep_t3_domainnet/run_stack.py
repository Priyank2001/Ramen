"""
dist_keep + T3 stack runs on DomainNet (README "Pre-registered").

    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    $PY run_stack.py DomainNet 0 --smoke                  # dkt3_off == T3 on 100.00%, else exit 1
    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_stack.py DomainNet 0 --names=T3 > logs/s0_gpu0.log 2>&1 < /dev/null &
Per seed: T3, dk_t3; --names=a,b restricts the list. Prints 'done' at the end. queue.sh runs the whole plan.
"""
import gc
import sys
import time

import torch

from st_experiment import StackExperiment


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
    only = [a.split('=', 1)[1].split(',') for a in sys.argv if a.startswith('--names=')]
    for seed in seeds:
        e = StackExperiment(dataset, seed=seed, smoke=smoke)
        names = ['Ramen', 'T3', 'dkt3_off', 'dk_t3'] if smoke else ['T3', 'dk_t3']
        names = [n for n in names if not only or n in only[0]]
        for name in names:
            timed(e, name)
        if smoke:
            ok = e.same_predictions('T3', 'dkt3_off')
            e.same_predictions('Ramen', 'T3')        # informational: T3 should differ from Ramen
            log = e.kept_log('dk_t3')
            print(f'smoke dk_t3: kept {log.n_kept.mean():.1f} of {log.n_nonempty.mean():.1f} queues per query '
                  f'({(log.n_kept / log.n_nonempty).mean():.1%})', flush=True)
            if not ok:
                sys.exit(1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
