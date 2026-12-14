"""
The pre-registered test (README): G = dist_keep - Ramen, domain-averaged, seeds 0-4, against this server's floor.

    $PY dk_analyse.py            # prints the tables and verdict, writes results/summary.csv and results/per_domain.csv
"""
import os

import numpy as np
import pandas as pd

from dk_configs import SEEDS
from dk_experiment import HERE, DistKeepExperiment


def verdict(g, floor):
    return 'HOLDS OUT' if g > floor else 'HURTS' if g < -floor else 'null'


def main():
    rows, doms = [], []
    for s in SEEDS:
        e = DistKeepExperiment('EuroSAT', seed=s)
        e.same_predictions('Ramen', 'dist_keep')    # prints the stream check and the agreement
        log = e.kept_log('dist_keep')
        ra, rb = e.results('Ramen'), e.results('dist_keep')
        fixed = int((~ra.correct & rb.correct).sum())
        broken = int((ra.correct & ~rb.correct).sum())
        rows.append(dict(seed=s, Ramen=e.accuracy('Ramen'), dist_keep=e.accuracy('dist_keep'),
                         Ramen_w=e.accuracy('Ramen', weighted=True), dist_keep_w=e.accuracy('dist_keep', weighted=True),
                         kept=log.n_kept.mean(), nonempty=log.n_nonempty.mean(),
                         kept_share=(log.n_kept / log.n_nonempty).mean(),
                         agree=(ra.pred.to_numpy() == rb.pred.to_numpy()).mean(),
                         fixed=fixed, broken=broken))
        pd_ = e.per_domain(['Ramen', 'dist_keep'])
        doms.append(pd_.assign(G=pd_.dist_keep - pd_.Ramen, seed=s))
    t = pd.DataFrame(rows).set_index('seed')
    t['G'], t['G_w'] = t.dist_keep - t.Ramen, t.dist_keep_w - t.Ramen_w
    floor = 2 * (t.Ramen.max() - t.Ramen.min())
    e0 = DistKeepExperiment('EuroSAT', seed=0)
    if e0.is_cached('NoAdapt'):
        print(f"NoAdapt (seed 0): {e0.accuracy('NoAdapt'):.2f} domain-avg, {e0.accuracy('NoAdapt', weighted=True):.2f} "
              f"sample-weighted; {len(e0.results('NoAdapt')):,} images")
    print(t.round(3).to_string())
    G = t.G
    print(f'\nfloor (this server) = 2 x ({t.Ramen.max():.2f} - {t.Ramen.min():.2f}) = {floor:.2f}')
    print(f'G = {G.mean():+.2f} +- {G.std(ddof=1):.2f}, {int((G > 0).sum())}/{len(G)} positive; '
          f'sample-weighted G_w = {t.G_w.mean():+.2f} +- {t.G_w.std(ddof=1):.2f}')
    print(f'kept {t.kept.mean():.1f} of {t.nonempty.mean():.1f} queues per query ({t.kept_share.mean():.1%}); '
          f'agreement with Ramen {t.agree.mean():.2%}; fixed {t.fixed.mean():.0f} vs broken {t.broken.mean():.0f}')
    print(f'VERDICT: {verdict(G.mean(), floor)}')
    d = pd.concat(doms).reset_index()
    per = d.groupby('domain').agg(images=('images', 'first'), Ramen=('Ramen', 'mean'), dist_keep=('dist_keep', 'mean'),
                                  G=('G', 'mean'), G_std=('G', 'std'), positive=('G', lambda x: int((x > 0).sum())))
    print('\nper domain (seed means):\n' + per.round(2).to_string())
    t.assign(floor=floor).to_csv(os.path.join(HERE, 'results', 'summary.csv'))
    per.to_csv(os.path.join(HERE, 'results', 'per_domain.csv'))


if __name__ == '__main__':
    main()
