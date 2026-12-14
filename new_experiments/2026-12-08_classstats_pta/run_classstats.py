"""
CLI runner for ClassStats-RAMEN-PTA. Use the A5000 server environment:

    export HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen
    PY=/home/liyana/anaconda3/envs/tta/bin/python
    # smoke (200 images per domain, ./smoke): Ramen + NoAdapt + sweep; asserts sweep == Ramen at 100.00%, checks that the standalone method reproduces one sweep arm
    CUDA_VISIBLE_DEVICES=0 $PY run_classstats.py CIFAR10C 0 --smoke
    # full seed (detached); --standalone ARM also runs ClassStatsRamenPTA alone for that arm and compares
    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_classstats.py CIFAR10C 0 > logs/CIFAR10C_s0.log 2>&1 < /dev/null &
"""
import argparse
import gc
import time

import pandas as pd
import torch

from cs_experiment import ClassStatsExperiment


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('seed', type=int, nargs='?', default=0)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--rerun', action='store_true', help='ignore a cached sweep')
    p.add_argument('--standalone', nargs='*', default=None, help='arms to also run as ClassStatsRamenPTA alone')
    p.add_argument('--quiet', action='store_true',
                   help='held-out datasets: print only the sanity checks, not the results (pre-registration)')
    args = p.parse_args()

    t0 = time.time()
    e = ClassStatsExperiment(args.dataset, seed=args.seed, smoke=args.smoke)
    e.run_baselines()
    print(f'[{time.strftime("%H:%M:%S")}] baselines ready', flush=True)
    e.run_sweep(use_cache=not args.rerun)
    print(f'[{time.strftime("%H:%M:%S")}] sweep done in {(time.time() - t0) / 60:.1f} min; '
          f'peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
    ok_ramen = e.sanity_check()

    if args.quiet:
        print('results not printed (--quiet: held-out dataset, read after the CIFAR-10-C config is registered)')
        return

    pd.set_option('display.max_columns', 30)
    pd.set_option('display.width', 250)
    print(f'\n=== {args.dataset} seed {args.seed} (floor {e.floor}) ===', flush=True)
    print(e.table().round(4).to_string(), flush=True)
    print('\n--- distance scale (M=1 statistics, before each batch update) ---', flush=True)
    print(e.scale_table().round(2).to_string(), flush=True)

    standalone = args.standalone if args.standalone is not None else (['mah_b0.01_M1_g0.3'] if args.smoke else [])
    ok_alone = True
    for arm in standalone:
        ok_alone &= e.standalone_check(arm) == 1.0
    print(f'\n[{time.strftime("%H:%M:%S")}] done in {(time.time() - t0) / 60:.1f} min', flush=True)
    if not ok_ramen:
        raise SystemExit('SANITY CHECK FAILED (sweep predictions != Ramen)')
    if not ok_alone:
        print('WARNING: standalone method differs from its sweep arm on some images (see above)', flush=True)

    del e
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
