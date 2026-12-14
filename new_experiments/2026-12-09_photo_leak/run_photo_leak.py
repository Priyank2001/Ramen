"""
Twin-exclusion runs. Smoke: xp_check must equal Ramen (100.00%), and every xp run's logged support must hold no twin.
    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=0 $PY run_photo_leak.py 0 --smoke
    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_photo_leak.py 0 Ramen_xp beta5_xp > logs/s0_gpu0.log 2>&1 < /dev/null &
--quiet: no accuracy printed (sanity lines only).
"""
import gc
import sys
import time

import torch

from pl_experiment import PhotoLeakExperiment


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    seed, smoke, quiet = int(args[0]), '--smoke' in sys.argv, '--quiet' in sys.argv
    e = PhotoLeakExperiment(seed=seed, smoke=smoke)
    names = ['xp_check', 'Ramen_xp', 'beta5_xp', 'dist_keep_xp'] if smoke else args[1:]
    ok = True
    for name in names:
        t = time.time()
        e.run(name)
        gc.collect()
        torch.cuda.empty_cache()
        acc = '' if quiet else f' {e.accuracy(name):.2f}%'
        print(f'[{time.strftime("%H:%M:%S")}] s{seed} {name}{acc} in {(time.time() - t) / 60:.1f} min', flush=True)
        if name == 'xp_check':
            ok &= e.same_predictions('Ramen', 'xp_check')
        else:
            ok &= e.twin_check(name)
            e.same_predictions('Ramen', name)
    print('done' if ok else 'SANITY FAILED', flush=True)


if __name__ == '__main__':
    main()
