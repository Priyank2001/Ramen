"""Datasets, noise floors, and pre-registered arm specifications for Priority 2: DINOv2 push-vector sweep.

Usage:
    from dp_configs import DATA_ROOT, DATASETS, ARMS, RUN_NAME
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = '/home/liyana/priyank/data'
DINO_HUB_DIR = '/home/liyana/priyank/.cache/torch/hub/facebookresearch_dinov2_main'
RESULTS_DIR = os.path.join(HERE, 'results')
SMOKE_DIR = os.path.join(HERE, 'smoke')

RUN_NAME = 'dino_push_sweep'

# Frozen keep ratio q from 2026-12-08_domain_oracle (zero tuning here).
FROZEN_KEEP_Q = 0.31267502

DATASETS = {
    'EuroSAT': dict(model='clip_vitbase16', num_workers=4, floor=1.51, label='EuroSAT'),
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54, label='ImageNet-C 5K'),
    'ImageNetVariants': dict(model='clip_vitbase16', num_workers=16, floor=0.48, label='ImageNet-R/A/Sketch'),
}

# 11 arms evaluated in a single GPU pass on Ramen's exact unchanged FIFO memory.
# Note: `beta_scale=0.5` scales Ramen's dataset `beta` (`0` on IN-C/IN-Variants, `5` -> `2.5` on EuroSAT)
# by the CLIP/DINO distance ratio (~0.65 / 1.34) so `d_ii = 0` never causes self-domination across queues.
ARMS = [
    ('ramen', {}),                                                    # exact baseline (must match Ramen 100.00%)
    ('zs_prob', {'T': 3.0}),                                          # CLIP T=3 queue weights, CLIP retrieval
    ('clip_dist_keep', {'q': FROZEN_KEEP_Q}),                         # CLIP nearest-q queues, CLIP retrieval
    ('dino_search', {}),                                              # 1/|C| queues, DINO top-k search, dataset beta*0.5
    ('dino_dist_keep', {'q': FROZEN_KEEP_Q}),                         # DINO nearest-q queues + DINO top-k search
    ('dino_cm', {'T': 3.0}),                                          # centered DINO class-mean weights + DINO search
    ('dino_blend', {'T': 3.0, 'alpha': 0.5}),                         # 50/50 CLIP text + DINO class-mean + DINO search
    ('dino_blend_noself', {'T': 3.0, 'alpha': 0.5}),                  # dino_blend with self-entry excluded (removes top-1 bonus!)
    ('dino_global_m64', {'M': 64}),                                   # global top-64 DINO neighbors (excl. self, no 1/|C|!)
    ('ctrl_perm_dino', {'T': 3.0}),                                   # MATCHED RANDOM CONTROL: permute dino_cm weights
    ('oracle_true_q', {}),                                            # ORACLE: true-class queue only (uses true label y)
]
