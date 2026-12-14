"""Datasets, baseline sources, floors and runs for the all-dataset DINOv2 push experiment (2026-12-12).

Usage:
    from dpa_configs import DATASETS, SEEDS, RESULTS_DIR

Floors: noise floor = 2 x (max - min) of Ramen's domain-averaged accuracy over seeds 0-4 on THIS server; the bar used
for verdicts is max(this server's floor, the 3090 floor in references/ramen.md) where the 3090 value exists (strict).
`ramen_dirs`: read-only folders that already hold this server's Ramen/NoAdapt caches; they are symlinked into
results/ (never copied or edited). `sweep_dir`: folder holding a finished seed-0 11-arm sweep (2026-12-11_dino_push).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
DATA_ROOT = '/home/liyana/priyank/data'
RESULTS_DIR = os.path.join(HERE, 'results')
SMOKE_DIR = os.path.join(HERE, 'smoke')
TIMING_DIR = os.path.join(HERE, 'timing')
DINO_PUSH_DIR = os.path.join(NEW_EXP, '2026-12-11_dino_push')

SEEDS = (0, 1, 2, 3, 4)
SWEEP_RUN = 'dino_push_sweep'      # seed 0, all 11 arms in one pass (+ inline per-arm timing on new datasets)
DINO_CM_RUN = 'dino_cm'            # the deployed stand-alone method, seeds 0-4 (pre-registered: the only arm carried)

_R = lambda *p: os.path.join(NEW_EXP, *p, 'results')  # noqa: E731

DATASETS = {
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, label='ImageNet-C 5K', floor_3090=0.54,
                        ramen_dirs=[_R('2026-12-08_domain_oracle')], sweep_dir=os.path.join(DINO_PUSH_DIR, 'results')),
    'ImageNetVariants': dict(model='clip_vitbase16', num_workers=16, label='ImageNet-R/A/Sketch', floor_3090=0.48,
                             ramen_dirs=[], sweep_dir=os.path.join(DINO_PUSH_DIR, 'results')),
    'ImageNetV2': dict(model='clip_vitbase16', num_workers=16, label='ImageNet-V2', floor_3090=None,
                       ramen_dirs=[], sweep_dir=None),
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, label='DomainNet', floor_3090=0.11,
                      ramen_dirs=[_R('2026-12-09_dist_keep_domainnet')], sweep_dir=None),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=4, label='EuroSAT', floor_3090=1.51,
                    ramen_dirs=[_R('2026-12-09_dist_keep_eurosat')], sweep_dir=os.path.join(DINO_PUSH_DIR, 'results')),
    'Aircraft': dict(model='clip_vitbase16', num_workers=16, label='FGVC-Aircraft', floor_3090=None,
                     ramen_dirs=[], sweep_dir=None),
    'CIFAR100C': dict(model='clip_vitbase16', num_workers=4, label='CIFAR-100-C', floor_3090=0.21,
                      ramen_dirs=[], sweep_dir=None),
}

HELD_OUT = ('ImageNetV2', 'DomainNet', 'Aircraft', 'CIFAR100C')  # never seen by the 2026-12-11 sweep
