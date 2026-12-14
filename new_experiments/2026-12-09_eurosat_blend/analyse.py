"""
Pre-registered tests E1 / E2 and the E3 overlap report over EuroSAT seeds 0-4 (README "Pre-registered").

    CUDA_VISIBLE_DEVICES="" $PY analyse.py            # writes tables/seeds.csv, tables/arms_s<seed>.csv, prints verdicts
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eb_configs import DATASETS, PRIMARY, SEEDS  # noqa: E402
from eb_experiment import BlendExperiment  # noqa: E402

DS = 'EuroSAT'
PAIRS = {'E1': ((PRIMARY, ''), ('ramen', '')),
         'E2': ((PRIMARY, '+knn+pc'), ('ramen', '+knn+pc'))}


def verdict(gains, floor):
    ok = gains.mean() > floor and (gains > 0).all()
    return (f'mean {gains.mean():+.2f} ± {gains.std(ddof=1):.2f}, {int((gains > 0).sum())}/{len(gains)} seeds positive, '
            f'floor {floor:.2f} -> {"PASS" if ok else "FAIL"}')


def overlap(e):
    """E3: images Ramen gets wrong that the blend fixes, that the knn+pc stack fixes, and both."""
    y = e.df.label.to_numpy()
    p = e.preds()
    wrong = p[('ramen', '')] != y
    fb, fs = wrong & (p[(PRIMARY, '')] == y), wrong & (p[('ramen', '+knn+pc')] == y)
    brk_b = ~wrong & (p[(PRIMARY, '')] != y)
    brk_s = ~wrong & (p[('ramen', '+knn+pc')] != y)
    return dict(ramen_wrong=int(wrong.sum()), blend_fixes=int(fb.sum()), stack_fixes=int(fs.sum()),
                both_fix=int((fb & fs).sum()), blend_breaks=int(brk_b.sum()), stack_breaks=int(brk_s.sum()))


def main():
    os.makedirs(os.path.join(HERE, 'tables'), exist_ok=True)
    rows, ov = {}, {}
    for s in SEEDS:
        e = BlendExperiment(DS, seed=s)
        assert e.sanity_check(), f'seed {s}: sanity check failed'
        t = e.table()
        t.to_csv(os.path.join(HERE, 'tables', f'arms_s{s}.csv'), index=False)
        rows[s] = {f'{a}{tr}': e.accuracy(a, tr) for a in e.arms for tr in ('', '+knn', '+pc', '+knn+pc')}
        ov[s] = overlap(e)
    acc = pd.DataFrame(rows).T.rename_axis('seed')
    acc.to_csv(os.path.join(HERE, 'tables', 'seeds.csv'))
    own_floor = 2 * (acc['ramen'].max() - acc['ramen'].min())
    floor = max(DATASETS[DS]['floor'], own_floor)
    print(f'Ramen seeds 0-4: {acc["ramen"].round(2).tolist()}; this server floor {own_floor:.2f}; '
          f'3090 floor {DATASETS[DS]["floor"]:.2f}; used {floor:.2f}')
    show = ['zero_shot', 'ramen', 'ramen+knn+pc', PRIMARY, f'{PRIMARY}+knn+pc', f'oracle_{PRIMARY}']
    print(acc[show].round(2).to_string())
    for name, ((a, ta), (b, tb)) in PAIRS.items():
        g = acc[f'{a}{ta}'] - acc[f'{b}{tb}']
        print(f'{name} {a}{ta} - {b}{tb}: per seed {g.round(2).tolist()}; {verdict(g, floor)}')
        g.rename(name).to_csv(os.path.join(HERE, 'tables', f'{name}.csv'))
    g = acc[PRIMARY] - acc['ramen+knn+pc']
    print(f'E3 (reported) {PRIMARY} - ramen+knn+pc: per seed {g.round(2).tolist()}, mean {g.mean():+.2f}')
    o = pd.DataFrame(ov).T.rename_axis('seed')
    o.to_csv(os.path.join(HERE, 'tables', 'E3_overlap.csv'))
    print(o.to_string())
    print('descriptive (mean gain vs ramen over seeds):')
    print((acc.sub(acc['ramen'], axis=0).mean().sort_values(ascending=False)).round(2).to_string())


if __name__ == '__main__':
    main()
