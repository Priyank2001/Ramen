"""
Runs of the same-photo (twin) exclusion check on ImageNet-C 5K (README "Pre-registered").

    from pl_configs import RUNS, BASELINE_OF, FLOOR
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DOMAIN_ORACLE = os.path.join(os.path.dirname(HERE), '2026-12-08_domain_oracle')
FLOOR = 0.54
FROZEN_Q = 0.31267502179244855      # dist_keep's q, frozen from domain_oracle seed 0 (as in its run_seeds.py)

_COMMON = {'active_set': 'all', 'log_queue': False, 'domain_oracle': 'none', 'photo_groups': 'sample_idx'}
RUNS = {
    # name: (algo, config overrides on cfg/<ds>/Ramen.yaml); every run excludes the query's other photo copies
    'xp_check':     ('RamenPhotoExclusion', {**_COMMON, 'photo_groups': 'unique'}),   # masks nothing: must == Ramen
    'Ramen_xp':     ('RamenPhotoExclusion', _COMMON),
    'beta5_xp':     ('RamenPhotoExclusion', {**_COMMON, 'beta': 5.0}),
    'dist_keep_xp': ('RamenPhotoExclusion', {**_COMMON, 'domain_oracle': 'keep_nearest', 'keep_prob': FROZEN_Q}),
}
# baseline runs, cached in 2026-12-08_domain_oracle (results/ or smoke/), and the twin-allowed run each xp run mirrors
BASELINES = ('Ramen', 'NoAdapt', 'beta5', 'dist_keep', 'dom_off')
BASELINE_OF = {'Ramen_xp': 'Ramen', 'beta5_xp': 'beta5', 'dist_keep_xp': 'dist_keep'}
