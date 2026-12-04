"""
Datasets and the step-size grid of the raw-gradient (SGD) step sweep (plain data, no logic).

Pre-registered 2026-11-29, before any full run:
  * the update rule  theta_i = theta_0 - eta * g_hat_i  (raw aggregated gradient, no sign, no normalisation)
    BEATS Ramen on a dataset if its best eta in the grid exceeds Ramen (SignSGD, lr 0.01) by more than the
    noise floor (domain-averaged accuracy, seed 0). The best eta is chosen with labels, so even a pass is a
    per-dataset upper bound for a tuned global step, and needs seeds 1-4 and a held-out eta before it counts.
  * it is a GENERAL method only if one eta (the same on every dataset) clears the floor everywhere.

    from sweep_configs import DATASETS, ARMS
"""

# model / num_workers of the cached NoAdapt and Ramen seed-0 runs (num_workers changes stream order), noise floor
DATASETS = {
    'CIFAR10C': dict(model='clip_vitbase32', num_workers=4, floor=0.31),
    'CIFAR100C': dict(model='clip_vitbase16', num_workers=4, floor=0.21),
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54),
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, floor=0.11),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=16, floor=1.51),
}

RAMEN_LR = 0.01   # cfg/<dataset>/Ramen.yaml, SignSGD

# Raw-gradient step sizes: half-decades from 1e-3. The upper end is set from the measured size of g_hat
# (see README, "Choosing the grid"); the probe run on 200 images per domain used PROBE_GRID.
PROBE_GRID = tuple(round(10 ** (k / 2) * 1e-3, 10) for k in range(0, 15))     # 1e-3 ... 1e4
# Full runs: 1-2-5 per decade, 1e-3 ... 50. The probe (CIFAR-10-C, ImageNet-C, 200/domain) peaked at 0.1-0.3 and
# collapsed once eta * max|g_hat_d| ~ 1 (eta >= 1 on C10, >= 3 on IN-C); nothing above 100 recovered.
GRAD_GRID = tuple(m * 10.0 ** e for e in range(-3, 2) for m in (1, 2, 5))          # 15 values

# (rule, eta) arms predicted on every batch. ('sign', RAMEN_LR) must reproduce Ramen exactly (sanity check).
ARMS = [('sign', RAMEN_LR)] + [('grad', eta) for eta in GRAD_GRID]

RUN_NAME = 'sgdsweep'   # cache name in new_experiments/results/ (unique to this experiment)
