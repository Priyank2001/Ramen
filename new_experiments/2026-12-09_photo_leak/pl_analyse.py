"""
Pre-registered verdicts of the twin-exclusion check (README "Pre-registered"), one seed.

    CUDA_VISIBLE_DEVICES="" $PY pl_analyse.py 0        # prints the table and verdicts, writes results/verdicts_s<seed>.csv
"""
import os
import sys

import pandas as pd

from pl_configs import BASELINE_OF, FLOOR
from pl_experiment import PhotoLeakExperiment

HERE = os.path.dirname(os.path.abspath(__file__))


def verdict(G, G_xp):
    if G_xp > FLOOR:
        return 'NOT a twin artefact'
    if G_xp < G - FLOOR:
        return 'TWIN ARTEFACT'
    return 'inconclusive -> seeds 1-4'


def main(seed):
    e = PhotoLeakExperiment(seed=seed)
    acc = {n: e.accuracy(n) for n in ('Ramen', 'beta5', 'dist_keep', 'Ramen_xp', 'beta5_xp', 'dist_keep_xp')}
    print(pd.Series(acc).round(2).to_string())
    print(f'Ramen_xp - Ramen (what Ramen owes to twins): {acc["Ramen_xp"] - acc["Ramen"]:+.2f}')
    rows = []
    for m in ('beta5', 'dist_keep'):
        G, G_xp = acc[m] - acc['Ramen'], acc[f'{m}_xp'] - acc['Ramen_xp']
        rows.append(dict(method=m, G=G, G_xp=G_xp, retained=G_xp / G, verdict=verdict(G, G_xp)))
        print(f'{m}: G {G:+.2f}, G_xp {G_xp:+.2f} ({G_xp / G:.0%} retained) -> {verdict(G, G_xp)}')
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results', f'verdicts_s{seed}.csv'), index=False)
    for n in BASELINE_OF:
        e.twin_check(n)
        e.same_predictions(BASELINE_OF[n], n)


def seeds(seed_list):
    """The same rules applied to seed means (the pre-registered step when seed 0 is inconclusive)."""
    rows = []
    for s in seed_list:
        e = PhotoLeakExperiment(seed=s)
        a = {n: e.accuracy(n) for n in ('Ramen', 'beta5', 'dist_keep', 'Ramen_xp', 'beta5_xp', 'dist_keep_xp')}
        rows.append(dict(seed=s, ramen_xp_minus_ramen=a['Ramen_xp'] - a['Ramen'],
                         **{f'{m}_G': a[m] - a['Ramen'] for m in ('beta5', 'dist_keep')},
                         **{f'{m}_Gxp': a[f'{m}_xp'] - a['Ramen_xp'] for m in ('beta5', 'dist_keep')}))
    t = pd.DataFrame(rows).set_index('seed')
    t.to_csv(os.path.join(HERE, 'results', 'seeds_gains.csv'))
    print(t.round(2).to_string())
    for m in ('beta5', 'dist_keep'):
        G, Gx = t[f'{m}_G'], t[f'{m}_Gxp']
        print(f'{m}: G {G.mean():+.2f} ± {G.std(ddof=1):.2f}; G_xp {Gx.mean():+.2f} ± {Gx.std(ddof=1):.2f} '
              f'({int((Gx > 0).sum())}/{len(Gx)} positive, {Gx.mean() / G.mean():.0%} retained) -> '
              f'{verdict(G.mean(), Gx.mean())}')
    print(f'Ramen_xp - Ramen: {t.ramen_xp_minus_ramen.mean():+.2f} ± {t.ramen_xp_minus_ramen.std(ddof=1):.2f}')


if __name__ == '__main__':
    if '--seeds' in sys.argv:
        seeds([0, 1, 2, 3, 4])
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
