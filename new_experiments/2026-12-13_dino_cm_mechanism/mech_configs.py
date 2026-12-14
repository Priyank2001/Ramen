"""Datasets, arms, runs and pre-registered thresholds for the dino_cm mechanism probe (2026-12-13).

Usage:
    from mech_configs import DATASETS, ARMS, PROBE_RUN, RESULTS_DIR, THRESH

Datasets and models are those of 2026-12-12_dino_push_all (imported, not copied). `twins`: the domains are corruptions
of one photo set, so (sample_idx) names a photo across domains (ImageNet-C 5K, CIFAR-100-C); elsewhere sample_idx is a
per-domain index and the same-photo share is not defined (logged as 0).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
DPA_DIR = os.path.join(NEW_EXP, '2026-12-12_dino_push_all')
sys.path.insert(0, DPA_DIR)
from dpa_configs import DATA_ROOT, DATASETS as DPA_DATASETS, RESULTS_DIR as DPA_RESULTS, SMOKE_DIR as DPA_SMOKE  # noqa: E402,F401

RESULTS_DIR = os.path.join(HERE, 'results')
SMOKE_DIR = os.path.join(HERE, 'smoke')
PROBE_RUN = 'cm_mech_probe'          # cache name (unique to this experiment)
SWEEP_RUN = 'dino_push_sweep'        # 2026-12-12 sweep, read-only, for the sanity gate

TWIN_DATASETS = ('ImageNetC5K', 'CIFAR100C')
# Run order (fast datasets first); DomainNet last (~6 h)
ORDER = ('ImageNetV2', 'EuroSAT', 'ImageNetC5K', 'ImageNetVariants', 'CIFAR100C', 'DomainNet')
DATASETS = {k: dict(DPA_DATASETS[k], twins=k in TWIN_DATASETS) for k in ORDER}

# Arms: every one is evaluated from theta_0 on Ramen's unchanged memory, one sign step, one forward.
#   weights = per-queue weights w_ic; retrieval = which k entries per queue (CLIP z / DINOv2 u nearest).
# ORACLE arms use the true label y_i to pick a queue. They are measurements, not methods.
ARMS = [
    # name                 weights                         retrieval         label-free?
    ('ramen',              'uniform',                      'clip'),        # Ramen exactly
    ('dino_cm',            'dino_cm',                      'dino'),        # deployed dino_cm exactly
    ('cm_clipret',         'dino_cm',                      'clip'),        # queue weighting alone
    ('dino_search',        'uniform',                      'dino'),        # within-queue DINO retrieval alone
    ('ctrl_perm',          'dino_cm permuted over queues', 'dino'),        # sharpness control (as in the sweep)
    ('cm_noself',          'dino_cm',                      'dino w/o own'),  # own entry hidden (next nearest)
    ('cm_nozsq',           'dino_cm, zero-shot queue = 0', 'dino'),        # zero-shot queue removed (label-free)
    ('oracle_cm_notrue',   'dino_cm, true queue = 0',      'dino'),        # ORACLE: is the true queue necessary?
    ('oracle_trueq_flat',  "true queue = dino_cm's w, rest flat", 'dino'),  # ORACLE: is the true-queue weight sufficient?
    ('oracle_randq_flat',  "a random other queue = dino_cm's true w, rest flat", 'dino'),  # ORACLE control: concentration alone
]
ARM_NAMES = [a[0] for a in ARMS]

# Active sets whose composition is logged entry by entry (subset of the arms)
COMPOSITION_SETS = ('ramen', 'dino_cm', 'cm_clipret', 'dino_search')
# Weight-share groups per image i (entries j of the active set, weight w_ic(j) e^{-H_j} e^{-beta d_ij}, normalised)
SHARE_GROUPS = ('trueq', 'zsq', 'self', 'same', 'same_misfiled', 'same_in_trueq', 'zsq_other', 'clean', 'twin', 'samedom')
# Additive parts of cos(g_hat, g_CE) (rest = everything else)
PARTS = ('self', 'same', 'zsq_other')

# Pre-registered (written 2026-12-13, before any probe run). G = acc(dino_cm) - acc(ramen), seed 0, domain-averaged.
THRESH = dict(
    necessary=0.25,    # M1: oracle_cm_notrue keeps < 25% of G  -> the true-class queue is necessary
    sufficient=0.75,   # M2: oracle_trueq_flat recovers >= 75% of G -> its weight alone is sufficient
    control=0.25,      # M3: oracle_randq_flat gains < 25% of G -> concentration on any one queue is not it
    else_=0.50,        # 'something else' if oracle_cm_notrue keeps >= 50% of G
)
