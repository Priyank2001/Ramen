"""
Datasets, noise floors, and arm definitions for the class-mean push-vector experiment (2026-12-07).

    from cm_configs import DATASETS, ARMS, RUN_NAME
    d = DATASETS['ImageNetC5K']   # model, num_workers, floor

`run_name` (optional) = cached sweep to load by default (else RUN_NAME, i.e. v2).
Noise floors = 2 x (max - min) of Ramen over seeds 0-4 (from .claude/skills/ramen-experiment/references/ramen.md).
Nothing in src/ or cfg/ is edited; RamenClassMeanSweep starts from cfg/<dataset>/Ramen.yaml.
"""

# v1 = original 10 arms (EuroSAT s0, ImageNetC5K s0 cached under this name).
# v2 = v1 arms + hard top-m queue arms + per-entry helpfulness log (<prefix>_entries.npz).
RUN_NAME_V1 = 'cm_push_sweep'
RUN_NAME = 'cm_push_sweep_v2'
# seeds 1-4 confirmation of the seed-0 screen (slim arm list, no per-entry log); seed 0 comes from the v2 run
RUN_NAME_SEEDS = 'cm_push_seeds'

DATASETS = {
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54),
    'CIFAR100C': dict(model='clip_vitbase16', num_workers=4, floor=0.21),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=4, floor=1.51, run_name='cm_push_sweep'),  # cached as v1
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, floor=0.11),
    'CIFAR10C': dict(model='clip_vitbase32', num_workers=4, floor=0.31),
}

# Every arm runs in one single pass on Ramen's exact (unchanged) memory.
# Order here is the column order saved in <prefix>_cm.npz.
ARMS = [
    ('ramen', {}),                                  # baseline: w_ic = 1 (must equal cached Ramen 100.00%)
    ('zs_prob', {'T': 3.0}),                        # strongest prior active-set baseline (RamenActive prob T=3)
    ('cm_global', {'T': 3.0}),                      # centered global visual class means mu_c
    ('cm_local', {'T': 3.0}),                       # centered query-local active-set class means mu_c(z_i)
    ('cm_blend', {'T': 3.0, 'alpha': 0.5}),         # 50/50 blend of zero-shot text + centered global class means
    ('cm_trojan', {'gamma': 5.0}),                  # equal queues; entry weight * exp(gamma * (z_j^T mu_c - 1))
    ('cm_blend_trojan', {'T': 3.0, 'alpha': 0.5, 'gamma': 5.0}),  # cm_blend queues + trojan entry purity
    ('ctrl_perm', {'T': 3.0}),                      # MATCHED CONTROL: random permutation of cm_global weights
    ('oracle_cm_true', {'T': 3.0}),                 # ORACLE: centered global class means filed by TRUE label y
    ('oracle_true_q', {}),                          # ORACLE: weight 1 on true-class queue y_i only (if non-empty)
    # v2: hard queue choice (dead-end family "hard top-m active sets": diagnostic, not a method candidate)
    ('hard_top', {'source': 'cm_global', 'm': 1, 'label': 'cm_top1'}),  # weight 1 on argmax centered class-mean queue
    ('hard_top', {'source': 'cm_global', 'm': 5, 'label': 'cm_top5'}),  # uniform over top-5 class-mean queues
    ('hard_top', {'source': 'zs', 'm': 1, 'label': 'zs_top1'}),         # MATCHED CONTROL: weight 1 on zero-shot argmax queue
]

# Seeds 1-4 (pre-registered 2026-12-07, before any seed 1-4 result): domain-averaged, paired with seed 0 (v2 run);
#   (a) cm_local - ramen > floor (0.54 ImageNet-C) on the mean and positive on 5/5 seeds -> real gain over Ramen;
#   (b) cm_local - zs_prob > floor -> a class-mean effect beyond zero-shot weighting (seed 0: +0.08, expected to fail).
ARMS_SEEDS = [
    ('ramen', {}),
    ('zs_prob', {'T': 3.0}),
    ('cm_global', {'T': 3.0}),
    ('cm_local', {'T': 3.0}),
    ('cm_blend', {'T': 3.0, 'alpha': 0.5}),
    ('ctrl_perm', {'T': 3.0, 'source': 'cm_local', 'label': 'ctrl_perm_local'}),  # MATCHED CONTROL for cm_local
]

# Per-entry helpfulness log (v2). Per batch: `random` entries drawn uniformly from all (query, queue, rank)
# triples, plus every rank of the zero-shot queue and the true-class queue for up to `q_wrong` zs-wrong and
# `q_right` zs-right queries. Selection of the forced queries uses labels (ORACLE, logging only).
ENTRY_LOG = {
    'ImageNetC5K': dict(random=2000, q_wrong=100, q_right=100),   # k=1: forced = all queries, 2 rows each
    'DomainNet': dict(random=600, q_wrong=10, q_right=5),         # k=10: forced <= 300 rows per batch
    'EuroSAT': dict(random=1000, q_wrong=20, q_right=10),
    'CIFAR100C': dict(random=1000, q_wrong=20, q_right=10),
    'CIFAR10C': dict(random=1000, q_wrong=20, q_right=10),
}
