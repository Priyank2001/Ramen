"""
Seeds 0-4 confirmation of the class-mean arms (pre-registered tests in cm_configs.ARMS_SEEDS comment).

    python seed_summary.py ImageNetC5K          # prints per-seed table, paired summary, verdicts
    from seed_summary import SeedSummary
    s = SeedSummary('ImageNetC5K').load()
    s.per_seed()      # one row per (seed, arm): acc, vs_ramen, vs_zs_prob (domain-averaged points)
    s.paired()        # mean, std, min, positive seeds of each paired gain
    s.verdicts()      # pre-registered (a) cm_local - ramen > floor on mean and 5/5 seeds; (b) cm_local - zs_prob > floor

Seed 0 comes from the v2 run (cm_push_sweep_v2), seeds 1-4 from cm_push_seeds; the shared arms are identical code.
A seed sets the shuffled stream order and the control's permutation RNG; NoAdapt predictions are seed-independent.
"""
import sys

import pandas as pd

from cm_configs import ARMS_SEEDS, DATASETS, RUN_NAME, RUN_NAME_SEEDS
from cm_experiment import ClassMeanExperiment, domain_avg

ARMS = [kw.get('label', name) for name, kw in ARMS_SEEDS]


class SeedSummary:
    def __init__(self, dataset, seeds=(0, 1, 2, 3, 4)):
        self.dataset, self.seeds = dataset, list(seeds)
        self.floor = DATASETS[dataset]['floor']
        self.exps = {}

    def load(self):
        for s in self.seeds:
            run = RUN_NAME if s == 0 else RUN_NAME_SEEDS
            e = ClassMeanExperiment(self.dataset, seed=s, run_name=run)
            if not (e.is_cached(run)):
                raise FileNotFoundError(f'{self.dataset} seed {s}: {run} not cached yet')
            self.exps[s] = e.run(use_cache=True)
        return self

    def per_seed(self):
        rows = []
        for s, e in self.exps.items():
            f = e.frame()
            acc = {a: domain_avg(f[a] == f['label'], f['domain']) for a in map(str, e.cm['arms']) if a in ARMS}
            same = int((f['ramen'] == f['cached_ramen']).sum())
            for a, v in acc.items():
                rows.append(dict(seed=s, arm=a, acc=v, vs_ramen=v - acc['ramen'], vs_zs_prob=v - acc['zs_prob'],
                                 vs_ramen_img=int((f[a] == f['label']).sum() - (f['ramen'] == f['label']).sum()),
                                 ramen_matches_cached=f'{same:,} of {len(f):,}'))
        return pd.DataFrame(rows).set_index(['arm', 'seed']).sort_index()

    def paired(self):
        t = self.per_seed().reset_index()
        out = []
        for a, g in t.groupby('arm', sort=False):
            for col in ('vs_ramen', 'vs_zs_prob'):
                x = g[col]
                out.append(dict(arm=a, gain=col, seeds=len(x), mean=x.mean(), std=x.std(ddof=1), min=x.min(),
                                max=x.max(), positive=f'{int((x > 0).sum())}/{len(x)}',
                                clears_floor=x.mean() > self.floor))
        return pd.DataFrame(out).set_index(['arm', 'gain'])

    def verdicts(self):
        t = self.per_seed().loc['cm_local']
        a_mean, a_pos = t['vs_ramen'].mean(), int((t['vs_ramen'] > 0).sum())
        b_mean = t['vs_zs_prob'].mean()
        n = len(t)
        return pd.DataFrame([
            dict(test='(a) cm_local - ramen', mean=a_mean, positive=f'{a_pos}/{n}', floor=self.floor,
                 passes=bool(a_mean > self.floor and a_pos == n)),
            dict(test='(b) cm_local - zs_prob', mean=b_mean, positive=f'{int((t["vs_zs_prob"] > 0).sum())}/{n}',
                 floor=self.floor, passes=bool(b_mean > self.floor)),
        ]).set_index('test')


if __name__ == '__main__':
    pd.set_option('display.width', 180)
    s = SeedSummary(sys.argv[1] if len(sys.argv) > 1 else 'ImageNetC5K').load()
    print(s.per_seed().round(3).to_string())
    print('\n--- paired gains (domain-averaged points) ---')
    print(s.paired().round(3).to_string())
    print(f'\n--- pre-registered verdicts (floor {s.floor}) ---')
    print(s.verdicts().round(3).to_string())
