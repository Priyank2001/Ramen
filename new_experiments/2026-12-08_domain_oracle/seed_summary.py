"""
Pre-registered seed test of `beta5` and `dist_keep` on ImageNet-C 5K (README "Verdicts": mean gain > floor and 5/5
seeds positive; floor 0.54, and this server's own floor from Ramen seeds 0-4 is reported, the larger one used).

    CUDA_VISIBLE_DEVICES="" $PY seed_summary.py        # prints per-seed accuracy, gains, verdicts; writes results/seed_summary.csv
"""
import os

import pandas as pd

from do_configs import FLOOR
from do_experiment import DomainOracleExperiment

HERE = os.path.dirname(os.path.abspath(__file__))
DS, SEEDS, ARMS = 'ImageNetC5K', range(5), ['NoAdapt', 'Ramen', 'beta5', 'dist_keep']


def main():
    acc = pd.DataFrame({s: {a: DomainOracleExperiment(DS, seed=s).accuracy(a) for a in ARMS} for s in SEEDS}).T
    acc.index.name = 'seed'
    acc.to_csv(os.path.join(HERE, 'results', 'seed_summary.csv'))
    own = 2 * (acc['Ramen'].max() - acc['Ramen'].min())
    floor = max(FLOOR[DS], own)
    print(acc.round(2).to_string())
    print(f'floor: 3090 {FLOOR[DS]:.2f}, this server {own:.2f}, used {floor:.2f}')
    for a in ('beta5', 'dist_keep'):
        g = acc[a] - acc['Ramen']
        ok = g.mean() > floor and (g > 0).all()
        print(f'{a}: per seed {g.round(2).tolist()}; mean {g.mean():+.2f} ± {g.std(ddof=1):.2f}, '
              f'{int((g > 0).sum())}/5 positive -> {"PASS" if ok else "FAIL"}')
    for s in SEEDS:
        e = DomainOracleExperiment(DS, seed=s)
        e.same_predictions('beta5', 'dist_keep')


if __name__ == '__main__':
    main()
