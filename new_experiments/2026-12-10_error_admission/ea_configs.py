"""Arms and datasets of the error-admission experiment. Every arm is RamenErrorAdmission on top of cfg/<ds>/Ramen.yaml.

    from ea_configs import ARMS, DATASETS, arm_cfg
    cfg = arm_cfg('ImageNetC5K', 'wrong_only')   # dict of overrides for exp.run(..., cfg=cfg)
"""
WARMUP_K = 5  # every class queue must hold >= 5 entries before the gate applies

# warm-up rule per dataset: the literal 'all classes' rule where it fires. On ImageNet-C 5K (seed 0) 2 of 1,000 classes
# are never predicted zero-shot, so it never fires there; the per-queue rule is used instead.
DATASETS = {
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, warmup='queue', floor=0.54),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=16, warmup='all', floor=1.65),
    'CIFAR10C': dict(model='clip_vitbase32', num_workers=4, warmup='all', floor=0.30),
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, warmup='all', floor=0.11),
}

# fp32 priorities in EVERY arm (incl. the baseline): with fp16, full queues stop updating after 65,520 images,
# which on DomainNet is before the gate turns on. 'ramen32' is therefore the baseline, not the cached fp16 Ramen.
COMMON = {'priority_fp32': True}

ARMS = {
    # name: overrides. 'ramen32' = Ramen with fp32 priorities (gate never on) = the baseline.
    'ramen32': {'warmup': 'never', 'admission': 'all'},
    'wrong_only': {'admission': 'wrong_only', 'self_retrieval': 'persist'},                 # ORACLE (the idea)
    'random_skip': {'admission': 'random_matched', 'self_retrieval': 'persist'},            # control
    'wrong_only_self': {'admission': 'wrong_only', 'self_retrieval': 'temporary'},          # ORACLE, keeps self-retrieval
    'random_skip_self': {'admission': 'random_matched', 'self_retrieval': 'temporary'},     # control of the above
}
ORACLE_ARMS = ('wrong_only', 'wrong_only_self')


def arm_cfg(dataset, arm, seed=0):
    cfg = {**COMMON, 'warmup': DATASETS[dataset]['warmup'], 'warmup_k': WARMUP_K, 'random_seed': seed}
    cfg.update(ARMS[arm])
    return cfg


def run_name(arm):
    return f'ea_{arm}'
