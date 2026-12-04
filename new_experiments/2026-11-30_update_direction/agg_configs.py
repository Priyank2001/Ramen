"""
Arms of the aggregate-direction sweep (plain data). Literature: GraTa (AAAI 2025) agreement / cosine-gated step with an
auxiliary label-free gradient; PCGrad projection; Mint-style shared (running-mean) direction.

Pre-registered 2026-11-30, before any full run (seed 0, domain-averaged accuracy, noise floors in dir_configs):
  * an arm WORKS on a dataset if it beats Ramen by more than the floor; it HURTS if it is more than the floor below.
  * the shared_{alpha} arms are a 4-point grid: a pass counts only if ONE alpha works on >= 2 datasets and hurts on none.
  * only arms that work on >= 2 datasets and hurt on none get seeds 1-4.
  * diagnostic, not a pass criterion: median cos(step, ORACLE true-label gradient) on zero-shot-wrong images vs the
    'ramen' arm (the ORACLE gradient is logged only, never used to predict).
  * checks: arm 'ramen' == cached Ramen on 100.00% of images; arm 'shared_-1' == cached dir_centred (same definition).

    from agg_configs import ARMS, RUN_NAME
"""
ARMS = [
    ('ramen', {}),
    ('shared', {'alpha': -1.0}),          # = dir_centred
    ('shared', {'alpha': 0.5}),
    ('shared', {'alpha': 1.0}),
    ('shared', {'alpha': 2.0}),
    ('shared', {'alpha': 4.0}),
    ('shared_only', {}),
    ('agree', {'source': 'aug'}),
    ('agree_rand', {'source': 'aug'}),
    ('agree', {'source': 'self'}),
    ('pcgrad_aug', {}),
    ('sum_aug', {}),
    ('cosgate_aug', {}),
    ('aug_only', {}),
]
AUG = {'aug_views': 2, 'aug_scale': (0.5, 1.0), 'aug_seed': 0}
RUN_NAME = 'aggsweep'   # cache name in new_experiments/results/
