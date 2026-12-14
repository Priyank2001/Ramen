"""Paths, datasets and pre-registered settings for the CLIP-only class-mean push (clip_cm, 2026-12-13).

Usage:
    from cc_configs import ORDER, CLIP_CM_RUN, RESULTS_DIR, SEEDS
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
DPA_DIR = os.path.join(NEW_EXP, '2026-12-12_dino_push_all')   # RamenDinoCM, Ramen / dino_cm seeds 0-4, seed-0 sweep logs
if DPA_DIR not in sys.path:
    sys.path.insert(0, DPA_DIR)

from dpa_configs import (DATASETS, DINO_CM_RUN, RESULTS_DIR as DPA_RESULTS, SEEDS,  # noqa: E402,F401
                         SMOKE_DIR as DPA_SMOKE, SWEEP_RUN)

RESULTS_DIR = os.path.join(HERE, 'results')
SMOKE_DIR = os.path.join(HERE, 'smoke')

CLIP_CM_RUN = 'clip_cm'
CLIP_CM_ALGO = 'RamenClipCM'
CLIP_CM_CFG = {'cm_T': 3.0}            # frozen from dino_cm: T = 3, beta_search = 0.5 beta; k, K, lr from Ramen.yaml

GATE_RUN = 'clip_zsprob_gate'          # same code path with zs_prob queue weights + Ramen's beta: must equal the sweep's zs_prob
GATE_ALGO = 'RamenClipZsProbGate'
GATE_CFG = {}

ORDER = ('ImageNetV2', 'Aircraft', 'EuroSAT', 'ImageNetC5K', 'ImageNetVariants', 'CIFAR100C', 'DomainNet')
SMOKE_DATASETS = ('ImageNetV2', 'Aircraft', 'CIFAR100C', 'DomainNet')   # those with a smoke sweep log (n = 200/domain)
GATE_DATASETS = ('ImageNetV2', 'EuroSAT')                               # full-size seed-0 gate (cheap)
TOPN_LOG = 5                                                            # top-n queue weights logged per image
