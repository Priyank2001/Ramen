"""Smoke-only check: self_retrieval='temporary' with admission='all' (write, undo, re-write everyone) == ramen32.
    CUDA_VISIBLE_DEVICES=0 python smoke_undo_check.py EuroSAT    (after run_error_admission.py EuroSAT --smoke)
"""
import os
import sys

from ea_configs import arm_cfg
from ea_experiment import HERE, EAExperiment

ds = sys.argv[1]
e = EAExperiment(ds, n_per_domain=200, results_dir=os.path.join(HERE, 'smoke'))
e._ensure_loaded()
cfg = {**arm_cfg(ds, 'wrong_only_self'), 'admission': 'all'}
df = e.exp.run('RamenErrorAdmission', name='ea_undo_check', cfg=cfg)
ref, _, _ = e.load('ramen32')
same = int((df['pred'].to_numpy() == ref['pred'].to_numpy()).sum())
print(f'{ds}: temporary+all == ramen32 on {same:,} of {len(df):,} ({same / len(df):.2%})')
print('done' if same == len(df) else 'UNDO CHECK FAILED')
