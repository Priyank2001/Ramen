"""CLI for the cm_noself seed run.

Usage (A5000 server env):
    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=1 $PY run_ns.py smoke                       # n=200/domain seed 0 vs the probe's smoke column
    CUDA_VISIBLE_DEVICES=1 $PY run_ns.py gate                        # full seed 0 on ImageNetV2, EuroSAT vs the probe
    CUDA_VISIBLE_DEVICES=0 $PY run_ns.py seeds DomainNet 1,2         # deployed cm_noself seeds (cached ones skipped)
    $PY run_ns.py summary
"""
import argparse
import sys

import pandas as pd

from ns_configs import GATE_DATASETS, ORDER, SMOKE_DATASETS
from ns_harness import NoSelfDataset

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)


def gate(datasets, n_per_domain):
    ok = True
    for ds in datasets:
        print(f'##### gate {ds} (n_per_domain={n_per_domain})', flush=True)
        d = NoSelfDataset(ds, n_per_domain=n_per_domain)
        d.run_seed(0)
        out, n = d.gate()
        ok &= all(v == n for v in out.values())
    print('GATE OK' if ok else 'GATE FAILED', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['smoke', 'gate', 'seeds', 'summary'])
    ap.add_argument('datasets', nargs='?', default=None)
    ap.add_argument('seeds', nargs='?', default='1,2,3,4')
    a = ap.parse_args()
    if a.phase == 'smoke':
        sys.exit(0 if gate(a.datasets.split(',') if a.datasets else SMOKE_DATASETS, 200) else 1)
    if a.phase == 'gate':
        sys.exit(0 if gate(a.datasets.split(',') if a.datasets else GATE_DATASETS, None) else 1)
    dss = a.datasets.split(',') if a.datasets else ORDER
    if a.phase == 'seeds':
        for ds in dss:
            for s in [int(x) for x in a.seeds.split(',') if x]:
                print(f'##### seeds {ds} s{s}', flush=True)
                NoSelfDataset(ds).run_seed(s)
    else:
        rows, tabs = [], []
        for ds in dss:
            d = NoSelfDataset(ds)
            tabs.append(d.seed_table())
            rows.append(d.summary())
        print(pd.concat(tabs).to_string(index=False))
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
