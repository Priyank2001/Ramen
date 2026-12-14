"""
Runs of the DomainNet held-out test (README "Pre-registered").

    from dk_configs import RUNS, FROZEN_Q
    algo, cfg = RUNS['dist_keep']
"""
DATA_ROOT = '/home/liyana/priyank/data'
DATASETS = {'DomainNet': dict(model='clip_vitbase32', num_workers=16),
            'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16)}   # ImageNetC5K: check_k1.py only

FROZEN_Q = 0.31267502179244855   # kept share of dom_weight, ImageNet-C 5K seed 0 (domain_oracle README)
_COMMON = {'active_set': 'all', 'log_queue': False}
RUNS = {
    # name: (algo, config overrides on cfg/<ds>/Ramen.yaml)
    'dk_off':    ('RamenNearestQueues', {**_COMMON}),                                  # == Ramen (smoke check)
    'dist_keep': ('RamenNearestQueues', {**_COMMON, 'keep_nearest_queues': FROZEN_Q}),
    # check_k1.py: domain_oracle's entry-level rule with the same q (needs 'domain_order', added by the harness)
    'do_keep_nearest': ('RamenDomainOracle', {**_COMMON, 'domain_oracle': 'keep_nearest', 'keep_prob': FROZEN_Q}),
}
SEEDS = [0, 1, 2, 3, 4]
