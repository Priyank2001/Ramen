"""
Runs of the EuroSAT held-out test for dist_keep (README "Pre-registered").

    from dk_configs import RUNS, FROZEN_Q
    algo, cfg = RUNS['dist_keep']
"""
DATA_ROOT = '/home/liyana/priyank/data'
DATASETS = {'EuroSAT': dict(model='clip_vitbase16', num_workers=4)}

FROZEN_Q = 0.31267502179244855   # kept share of dom_weight, ImageNet-C 5K seed 0 (domain_oracle README)
_COMMON = {'active_set': 'all', 'log_queue': False}
RUNS = {
    # name: (algo, config overrides on cfg/<ds>/Ramen.yaml)
    'dk_off':    ('RamenNearestQueues', {**_COMMON}),                                  # == Ramen (smoke check)
    'dist_keep': ('RamenNearestQueues', {**_COMMON, 'keep_nearest_queues': FROZEN_Q}),
}
SEEDS = [0, 1, 2, 3, 4]
