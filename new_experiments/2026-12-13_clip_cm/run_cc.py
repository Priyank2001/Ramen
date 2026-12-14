"""CLI for the clip_cm experiment.

Usage (A5000 server env):
    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=1 $PY run_cc.py smoke                  # n=200/domain seed 0: gate run + clip_cm, gates
    CUDA_VISIBLE_DEVICES=1 $PY run_cc.py gate                   # full seed 0 on ImageNetV2, EuroSAT: gate run, gates
    CUDA_VISIBLE_DEVICES=0 $PY run_cc.py seeds DomainNet 0      # deployed clip_cm (cached seeds skipped)
    $PY run_cc.py summary
"""
import argparse
import sys

import pandas as pd

from cc_configs import CLIP_CM_RUN, GATE_DATASETS, GATE_RUN, ORDER, SMOKE_DATASETS
from cc_harness import ClipCMDataset

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
pd.set_option('display.float_format', '{:.3f}'.format)


def gate(datasets, n_per_domain, with_clip_cm):
    ok = True
    for ds in datasets:
        print(f'##### gate {ds} (n_per_domain={n_per_domain})', flush=True)
        d = ClipCMDataset(ds, n_per_domain=n_per_domain)
        d.run(GATE_RUN, 0)
        if with_clip_cm:
            d.run(CLIP_CM_RUN, 0)
        out, n = d.gate()
        ok &= len(out) >= 3 and all(v == n for v in out.values())
    print('GATE OK' if ok else 'GATE FAILED', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['smoke', 'gate', 'seeds', 'summary'])
    ap.add_argument('datasets', nargs='?', default=None)
    ap.add_argument('seeds', nargs='?', default='0')
    a = ap.parse_args()
    if a.phase == 'smoke':
        sys.exit(0 if gate(a.datasets.split(',') if a.datasets else SMOKE_DATASETS, 200, True) else 1)
    if a.phase == 'gate':
        sys.exit(0 if gate(a.datasets.split(',') if a.datasets else GATE_DATASETS, None, False) else 1)
    dss = a.datasets.split(',') if a.datasets else ORDER
    if a.phase == 'seeds':
        for ds in dss:
            for s in [int(x) for x in a.seeds.split(',') if x]:
                print(f'##### seeds {ds} s{s}', flush=True)
                ClipCMDataset(ds).run(CLIP_CM_RUN, s)
                if s == 0:
                    ClipCMDataset(ds).gate()
    else:
        rows = [ClipCMDataset(ds).summary() for ds in dss]
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
