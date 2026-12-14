"""
Datasets, baselines and arm definitions for the ClassStats-RAMEN-PTA experiment (2026-12-08).

    from cs_configs import DATASETS, GROUPS, GAMMAS, RUN_NAME
    d = DATASETS['CIFAR10C']   # model, num_workers, noise floor, where this server's Ramen/NoAdapt baselines live

Noise floors = 2 x (max - min) of Ramen over seeds 0-4 (.claude/skills/ramen-experiment/references/ramen.md).
Baselines must come from THIS server (A5000): results are not bitwise comparable with the October 3090 cache.
CIFAR-10-C: 2026-12-08_cifar10c_ramen/results; ImageNet-C: 2026-12-08_domain_oracle/results (num_workers 16);
EuroSAT: run here into ./results.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
DATA_ROOT = '/home/liyana/priyank/data'
RUN_NAME = 'cs_pta_sweep'          # cache name of the single-pass sweep (prefixed with the topic, no collisions)

DATASETS = {
    'CIFAR10C': dict(model='clip_vitbase32', num_workers=4, floor=0.31,
                     baseline_dir=os.path.join(NEW_EXP, '2026-12-08_cifar10c_ramen', 'results')),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=4, floor=1.51,
                    baseline_dir=os.path.join(HERE, 'results')),
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54,
                        baseline_dir=os.path.join(NEW_EXP, '2026-12-08_domain_oracle', 'results')),
}

# Shared defaults of the statistics (cs_stats.ClassStatistics) and the step
STATS = dict(prior_count=1.0, max_count=100.0, eps=1e-6, eta=0.01)

# Push groups: one adapted forward pass each. weighting: mah (spec) | gll (+ log-det) | perm_* (MATCHED RANDOM
# CONTROL) | oracle (ORACLE, true labels). Every group is evaluated with every gamma in GAMMAS.
GROUPS = (
    [dict(weighting='mah', beta=b, n_sub=1) for b in (0.001, 0.01, 0.1, 1.0)]
    + [dict(weighting='gll', beta=b, n_sub=1) for b in (0.001, 0.01, 0.1, 1.0)]
    + [dict(weighting='mah', beta=0.01, n_sub=3),          # M > 1 uses seeded sub-prototypes (cs_stats._update_route)
       dict(weighting='mah', beta=0.01, n_sub=1, fisher=True),
       dict(weighting='perm_mah', beta=0.01, n_sub=1),
       dict(weighting='oracle', n_sub=1)]
    # DIAGNOSTIC, not the spec: SignSGD on the push direction (|g_push| <= 1 per coordinate, mean 0.13 in the smoke
    # run, so the spec's step is ~8x smaller than Ramen's; these arms separate step size from direction)
    + [dict(weighting='mah', beta=b, n_sub=1, step='sign') for b in (0.01, 1.0)]
    + [dict(weighting='gll', beta=0.01, n_sub=1, step='sign'),
       dict(weighting='perm_mah', beta=0.01, n_sub=1, step='sign'),
       dict(weighting='oracle', n_sub=1, step='sign')]
)
GAMMAS = [0.0, 0.1, 0.3, 0.5, 1.0]     # blended classifier; 0 = text only (push-only arm)
CLS_SUBS = [1, 3]                      # eta = 0 (classifier-only) arms for these sub-prototype counts


def sweep_cfg(seed):
    return dict(STATS, groups=GROUPS, gammas=GAMMAS, cls_subs=CLS_SUBS, ctrl_seed=seed)
