"""Paths, datasets and pre-registered settings for the cm_noself seed run (2026-12-13).

Usage:
    from ns_configs import ORDER, NOSELF_RUN, RESULTS_DIR, SEEDS
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
DPA_DIR = os.path.join(NEW_EXP, '2026-12-12_dino_push_all')     # deployed RamenDinoCM, Ramen / dino_cm seeds 0-4
MECH_DIR = os.path.join(NEW_EXP, '2026-12-13_dino_cm_mechanism')  # seed-0 probe holding the cm_noself column
for p in (DPA_DIR, MECH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from dpa_configs import DATASETS, DINO_CM_RUN, RESULTS_DIR as DPA_RESULTS, SMOKE_DIR as DPA_SMOKE, SEEDS  # noqa: E402,F401
from mech_configs import RESULTS_DIR as MECH_RESULTS, SMOKE_DIR as MECH_SMOKE  # noqa: E402,F401

RESULTS_DIR = os.path.join(HERE, 'results')
SMOKE_DIR = os.path.join(HERE, 'smoke')
NOSELF_RUN = 'cm_noself'
NOSELF_ALGO = 'RamenDinoCMNoSelf'
NOSELF_CFG = {'dino_T': 3.0}             # same as deployed dino_cm; beta_DINO = 0.5 beta, lr / k / K from Ramen.yaml
ORDER = ('ImageNetV2', 'EuroSAT', 'ImageNetC5K', 'ImageNetVariants', 'CIFAR100C', 'DomainNet')
SMOKE_DATASETS = ('ImageNetC5K', 'EuroSAT', 'CIFAR100C')   # the probe's smoke datasets (n = 200 per domain)
GATE_DATASETS = ('ImageNetV2', 'EuroSAT')                  # full-size seed-0 gate vs the probe (cheap)
