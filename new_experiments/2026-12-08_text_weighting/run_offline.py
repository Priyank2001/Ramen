"""
Runs both offline screens on every dataset in tw_configs.DATASETS and writes tables/ (no model is run).

    CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/tta/bin/python run_offline.py            # all datasets
    CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/tta/bin/python run_offline.py EuroSAT    # one dataset

Writes per dataset: tables/<ds>_sanity.json, <ds>_queue_mass.csv (one row per class-weight config),
<ds>_auroc.csv, <ds>_retention.csv. Then tables/verdicts.json with the pre-registered G1 / G1b / G3 outcomes.
"""
import json
import os
import sys
import time

import pandas as pd

from tw_configs import (DATASETS, G1_RATIO, G1_RIGHT_DROP, G3_DELTA, G3_MIN_DOMAINS, HELD_OUT, REF_T, TUNE,
                        families)
from tw_data import ZeroShotStream
from tw_queue_mass import QueueMassProbe, matched
from tw_reliability import ReliabilityScreen

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, 'tables')


def run_dataset(ds):
    t0 = time.time()
    s = ZeroShotStream(ds)
    sanity = s.sanity()
    print(ds, sanity, flush=True)
    with open(os.path.join(TABLES, f'{ds}_sanity.json'), 'w') as f:
        json.dump({k: float(v) for k, v in sanity.items()}, f, indent=1)

    probe = QueueMassProbe(s)
    rows = [probe.summary(w) for w in families()]
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, f'{ds}_queue_mass.csv'), index=False)

    r = ReliabilityScreen(s)
    r.auroc_table().to_csv(os.path.join(TABLES, f'{ds}_auroc.csv'), index=False)
    ret = r.retention_table()
    ret['spearman_margin_vs_negH'] = r.rank_correlation()
    ret.to_csv(os.path.join(TABLES, f'{ds}_retention.csv'), index=False)
    print(f'{ds} done in {time.time() - t0:.0f}s', flush=True)


def g1(family):
    """Pre-registered G1 (family='sem_soft') / G1b (family='zs_prob_x_sem_soft')."""
    out = {}
    tune = pd.read_csv(os.path.join(TABLES, f'{TUNE}_queue_mass.csv'))
    ref = tune[tune.name == f'zs_prob_T{REF_T:g}'].iloc[0]
    nearest, interp = matched(tune, ref.median_n_eff, family)
    tau_star = float(nearest.param)
    for ds in [TUNE] + HELD_OUT:
        t = pd.read_csv(os.path.join(TABLES, f'{ds}_queue_mass.csv'))
        r = t[t.name == f'zs_prob_T{REF_T:g}'].iloc[0]
        v = t[(t.family == family) & (t.param == tau_star)].iloc[0]
        ratio_wrong = v.M_true_wrong / r.M_true_wrong
        drop_right = 1 - v.M_true_right / r.M_true_right
        out[ds] = {'tau_star': tau_star, 'variant': v['name'],
                   'ref_median_n_eff': float(r.median_n_eff), 'variant_median_n_eff': float(v.median_n_eff),
                   'ref_M_true_wrong': float(r.M_true_wrong), 'variant_M_true_wrong': float(v.M_true_wrong),
                   'ratio_wrong': float(ratio_wrong), 'rel_drop_right': float(drop_right),
                   'pass': bool(ratio_wrong >= G1_RATIO and drop_right <= G1_RIGHT_DROP)}
    out[TUNE]['interp_at_ref_n_eff'] = interp
    out['pass_all'] = all(out[d]['pass'] for d in [TUNE] + HELD_OUT)
    return out


def g3():
    t = pd.read_csv(os.path.join(TABLES, f'{TUNE}_auroc.csv'))
    pooled = float(t[t.domain == 'pooled'].margin_minus_entropy.iloc[0])
    per = t[t.domain != 'pooled'].margin_minus_entropy
    n_ok = int((per >= G3_DELTA).sum())
    return {'pooled_delta': pooled, 'domains_ge_delta': n_ok, 'n_domains': int(len(per)),
            'pass': bool(pooled >= G3_DELTA and n_ok >= G3_MIN_DOMAINS)}


if __name__ == '__main__':
    os.makedirs(TABLES, exist_ok=True)
    todo = sys.argv[1:] or DATASETS
    for ds in todo:
        run_dataset(ds)
    if all(os.path.exists(os.path.join(TABLES, f'{d}_queue_mass.csv')) for d in [TUNE] + HELD_OUT):
        verdicts = {'G1_sem_soft': g1('sem_soft'), 'G1b_zs_prob_x_sem_soft': g1('zs_prob_x_sem_soft'), 'G3': g3()}
        with open(os.path.join(TABLES, 'verdicts.json'), 'w') as f:
            json.dump(verdicts, f, indent=1)
        print(json.dumps(verdicts, indent=1))
