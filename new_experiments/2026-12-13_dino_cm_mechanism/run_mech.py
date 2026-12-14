"""CLI for the dino_cm mechanism probe.

Usage (A5000 server env):
    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=1 $PY run_mech.py smoke CIFAR100C,EuroSAT     # 200 img/domain, sanity gates must all be 100%
    CUDA_VISIBLE_DEVICES=0 $PY run_mech.py run ImageNetC5K,ImageNetV2   # full seed-0 probe + sanity + accuracy table
    $PY run_mech.py summary                                             # tables for every finished dataset
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402

from mech_configs import ORDER, SMOKE_DIR  # noqa: E402
from mech_experiment import MechExperiment  # noqa: E402

pd.set_option('display.width', 250)


def smoke(ds):
    e = MechExperiment(ds, results_dir=SMOKE_DIR, n_per_domain=200).run(use_cache=False)
    if e.sweep() is None:
        e.run_dino_cm()
    out, n = e.sanity()
    assert all(v == n for v in out.values()), f'SMOKE FAILED {ds}: {out}'
    print(e.accuracy_table().to_string(index=False), flush=True)
    print(f'SMOKE OK {ds}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['smoke', 'run', 'summary'])
    ap.add_argument('datasets', nargs='?', default=','.join(ORDER))
    a = ap.parse_args()
    for ds in [d for d in a.datasets.split(',') if d]:
        print(f'##### {a.phase} {ds}', flush=True)
        if a.phase == 'smoke':
            smoke(ds)
            continue
        e = MechExperiment(ds)
        if a.phase == 'run':
            e.run()
        elif not os.path.exists(e.npz_path()):
            print('  not run yet')
            continue
        e.sanity()
        print(e.accuracy_table().to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
