"""CLI for the all-dataset DINOv2 push experiment.

Usage (A5000 server env):
    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=0 $PY run_all.py smoke Aircraft,ImageNetV2      # 200 img/domain: sweep + dino_cm + sanity
    CUDA_VISIBLE_DEVICES=0 $PY run_all.py sweep DomainNet                # seed 0, 11 arms + inline per-arm timing
    CUDA_VISIBLE_DEVICES=1 $PY run_all.py Ramen CIFAR100C 1,2,3,4        # baseline seeds (cached ones are skipped)
    CUDA_VISIBLE_DEVICES=1 $PY run_all.py dino_cm ImageNetC5K 0,1,2,3,4  # deployed dino_cm seeds
    CUDA_VISIBLE_DEVICES=0 $PY run_all.py timing EuroSAT                 # clean NoAdapt / Ramen / dino_cm wall-clock
    $PY run_all.py summary
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402

from dpa_configs import DATASETS, DINO_CM_RUN, SMOKE_DIR  # noqa: E402
from dpa_harness import AllDataset  # noqa: E402

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)


def smoke(ds):
    a = AllDataset(ds, results_dir=SMOKE_DIR, n_per_domain=200)
    a.run_sweep()
    a.run_seed(DINO_CM_RUN, 0)
    out, n = a.sanity_check()
    assert all(v == n for v in out.values()), out
    print(a.table().to_string(index=False))
    sp = __import__('glob').glob(os.path.join(SMOKE_DIR, f'{ds}_*_speed.csv'))
    if sp:
        print(pd.read_csv(sp[0]).groupby('arm', sort=False)[['t_push', 'pred_match']].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['smoke', 'sweep', 'Ramen', DINO_CM_RUN, 'timing', 'summary'])
    ap.add_argument('datasets', nargs='?', default=','.join(DATASETS))
    ap.add_argument('seeds', nargs='?', default='0,1,2,3,4')
    a = ap.parse_args()
    dss = [d for d in a.datasets.split(',') if d]
    seeds = [int(s) for s in a.seeds.split(',') if s]
    for ds in dss:
        print(f'##### {a.phase} {ds} {seeds if a.phase in ("Ramen", DINO_CM_RUN) else ""}', flush=True)
        if a.phase == 'smoke':
            smoke(ds)
        elif a.phase == 'sweep':
            x = AllDataset(ds).run_sweep()
            x.sanity_check()
            print(x.table().to_string(index=False), flush=True)
        elif a.phase in ('Ramen', DINO_CM_RUN):
            x = AllDataset(ds)
            for s in seeds:
                x.run_seed(a.phase, s)
        elif a.phase == 'timing':
            AllDataset(ds).run_timing()
        else:
            x = AllDataset(ds)
            try:
                x.load_sweep()
                x.sanity_check()
                print(x.table().to_string(index=False))
            except FileNotFoundError as err:
                print('  sweep missing:', err)
            print(x.seed_table().to_string(index=False))
            print(x.seed_summary())
            print(x.timing_table().to_string(index=False))


if __name__ == '__main__':
    main()
