"""
Datasets and variants of the update-direction experiment (plain data).

Pre-registered 2026-11-30, before any full run: a variant WORKS on a dataset if it beats Ramen by more than the noise
floor (domain-averaged, seed 0); only variants that work on >= 2 datasets and hurt on none (> floor below Ramen) get
seeds 1-4. Every variant keeps SignSGD at lr 0.01; only the gradient whose sign is taken changes. No true labels.

    from dir_configs import DATASETS, VARIANTS
"""

# model / num_workers of the cached NoAdapt and Ramen seed-0 runs (num_workers changes stream order), noise floor
DATASETS = {
    'CIFAR10C': dict(model='clip_vitbase32', num_workers=4, floor=0.31),
    'CIFAR100C': dict(model='clip_vitbase16', num_workers=4, floor=0.21),
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54),
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, floor=0.11),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=16, floor=1.51),
}

# name -> ('RamenDirection', cfg overrides on cfg/<dataset>/Ramen.yaml)
VARIANTS = {
    'dir_off': ('RamenDirection', {}),                                          # must equal Ramen exactly
    'dir_entry_l2': ('RamenDirection', {'entry_transform': 'unit_l2'}),
    'dir_entry_sign': ('RamenDirection', {'entry_transform': 'sign'}),
    'dir_layer_balanced': ('RamenDirection', {'entry_transform': 'layer_balanced'}),
    'dir_centred': ('RamenDirection', {'aggregate_transform': 'running_centred'}),
}
FULL_RUNS = [v for v in VARIANTS if v != 'dir_off']   # dir_off is checked on the smoke subset
