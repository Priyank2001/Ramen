"""Replay every pre-registered rule on every dataset and seed (CPU only).

Usage:
    PY="env CUDA_VISIBLE_DEVICES= HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    $PY run_replay.py
"""
import os

import numpy as np
import pandas as pd

from cn_replay import HERE, ORDER, SEEDS, Replay, tune_tau
from ns_harness import NoSelfDataset

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 300)


def mapping_check():
    """ImageNet-C: zero-shot predictions mapped from seed 0 == each seed's own NoAdapt cache."""
    ns = NoSelfDataset('ImageNetC5K')
    s0 = ns.frame('NoAdapt', 0)
    for s in SEEDS[1:]:
        own = ns.frame('NoAdapt', s)
        m = own[['domain_idx', 'sample_idx', 'pred']].merge(s0[['domain_idx', 'sample_idx', 'pred']],
                                                           on=['domain_idx', 'sample_idx'], suffixes=('', '_s0'))
        same = int((m['pred'] == m['pred_s0']).sum())
        print(f'  [MAP ImageNetC5K s{s}] zero-shot pred mapped from s0 == own NoAdapt: {same:,} of {len(m):,} '
              f'({100 * same / len(m):.4f}%)')


def main():
    mapping_check()
    tau, scores = tune_tau()
    print('tau (ImageNet-C s0) =', tau, {k: round(v, 3) for k, v in scores.items()})
    rows = []
    for ds in ORDER:
        for s in SEEDS:
            r = Replay(ds, s)
            b = r.base()
            for name, f in r.flags(tau).items():
                rows.append(dict(dataset=ds, seed=s, rule=name, flagged=int(f.sum()), n=len(f),
                                 zs_wrong_in_flag=int((f & (r.zs['pred'].to_numpy() != r.y)).sum()),
                                 acc=r.acc(r.mix(f)), dino_cm=b['dino_cm'], cm_noself=b['cm_noself']))
    t = pd.DataFrame(rows)
    t['d_vs_noself'] = t['acc'] - t['cm_noself']
    t['d_vs_cm'] = t['acc'] - t['dino_cm']
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    t.to_csv(os.path.join(HERE, 'results', 'replay.csv'), index=False)
    bars = {ds: NoSelfDataset(ds).summary()['bar'] for ds in ORDER}
    g = t.groupby(['dataset', 'rule'], sort=False)
    s = g.agg(seeds=('seed', 'count'), d_vs_noself=('d_vs_noself', 'mean'), d_std=('d_vs_noself', 'std'),
              pos=('d_vs_noself', lambda x: f'{int((x > 0).sum())} of {len(x)}'), d_vs_cm=('d_vs_cm', 'mean'),
              flag_rate=('flagged', 'sum'), n=('n', 'sum'), zs_wrong_in_flag=('zs_wrong_in_flag', 'sum')).reset_index()
    s['flag_pct'] = 100 * s['flag_rate'] / s['n']
    s['precision_pct'] = 100 * s['zs_wrong_in_flag'] / s['flag_rate'].clip(lower=1)
    s['bar'] = s['dataset'].map(bars)
    s['verdict'] = np.where(s['seeds'] < 5, 'screen (s0)',
                            np.where(s['d_vs_noself'] > s['bar'], 'works',
                                     np.where(s['d_vs_noself'] < -s['bar'], 'hurts', 'null')))
    s.to_csv(os.path.join(HERE, 'results', 'summary.csv'), index=False)
    print(s[['dataset', 'rule', 'seeds', 'd_vs_noself', 'd_std', 'pos', 'd_vs_cm', 'flag_pct', 'precision_pct', 'bar',
             'verdict']].to_string(index=False))


if __name__ == '__main__':
    main()
