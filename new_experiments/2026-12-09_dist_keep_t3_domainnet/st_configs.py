"""
Runs of the dist_keep + T3 stack on DomainNet (README "Pre-registered").

    from st_configs import RUNS, SEEDS, DK_DIR
    algo, cfg = RUNS['dk_t3']
"""
import os
import sys

DK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '2026-12-09_dist_keep_domainnet')
sys.path.insert(1, DK_DIR)
from dk_configs import FROZEN_Q  # noqa: E402  q = 0.31267502, frozen on ImageNet-C seed 0

T3 = {'active_set': 'prob', 'temperature': 3.0, 'log_queue': False}   # == 2026-10-25_stacking 'active_prob_T3'
RUNS = {
    # name: (algo, config overrides; RamenActive -> cfg/<ds>/RamenActive.yaml, RamenNearestQueues -> cfg/<ds>/Ramen.yaml)
    'T3':       ('RamenActive', {**T3}),
    'dkt3_off': ('RamenNearestQueues', {**T3}),                                   # smoke: must == T3 on 100.00%
    'dk_t3':    ('RamenNearestQueues', {**T3, 'keep_nearest_queues': FROZEN_Q}),
}
SEEDS = [0, 1, 2, 3, 4]
