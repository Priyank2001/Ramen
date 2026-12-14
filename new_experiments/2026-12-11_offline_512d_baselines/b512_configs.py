"""Configuration, datasets, noise floors, and pre-registered method specs for offline 512-D baselines.

Usage:
    from b512_configs import DATASETS, METHODS, SOURCES
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE_DIR = os.path.join(ROOT, 'new_experiments', 'results')
TEXT_DIR = os.path.join(ROOT, 'new_experiments', '2026-11-21_hubness', 'results')
OUT_DIR = os.path.join(HERE, 'results')
SMOKE_DIR = os.path.join(HERE, 'smoke')

# October 3090 cache, seed 0; noise floor = 2 * (max - min) of Ramen over seeds 0-4 (domain-averaged).
DATASETS = {
    'CIFAR10C': dict(model='clip_vitbase32', floor=0.31, label='CIFAR-10-C', classes=10),
    'CIFAR100C': dict(model='clip_vitbase16', floor=0.21, label='CIFAR-100-C', classes=100),
    'ImageNetC5K': dict(model='clip_vitbase16', floor=0.54, label='ImageNet-C 5K', classes=1000),
    'DomainNet': dict(model='clip_vitbase32', floor=0.11, label='DomainNet', classes=345),
    'EuroSAT': dict(model='clip_vitbase16', floor=1.51, label='EuroSAT', classes=10),
}

SOURCES = ('NoAdapt', 'Ramen')

# Pre-registered paper-default hyperparameters (zero tuning on these datasets).
METHODS = {
    'identity': dict(
        cls='IdentityAdapter',
        label='Identity (sanity)',
        cfg={},
    ),
    'tda': dict(
        cls='TDAAdapter',
        label='TDA (pos+neg)',
        cfg=dict(
            pos_k=3, pos_alpha=2.0, pos_beta=5.5,
            neg_k=2, neg_alpha=0.117, neg_beta=1.0,
            neg_tau_l=0.2, neg_tau_h=0.5, neg_p_l=0.03,
        ),
    ),
    'dmn_zs': dict(
        cls='DMNZSAdapter',
        label='DMN-ZS',
        cfg=dict(
            k=3, beta=5.5, alpha_t=0.5, alpha_d=0.5,
        ),
    ),
    'transclip_online': dict(
        cls='OnlineTransCLIPAdapter',
        label='Online-TransCLIP (diag Σ)',
        cfg=dict(
            window=1000, batch_size=100, knn=3, lam=1.0,
            n_iter=10, diagonal=True, eps=1e-4,
        ),
    ),
    'transclip_iso': dict(
        cls='OnlineTransCLIPAdapter',
        label='Online-TransCLIP (iso Σ, ctrl)',
        cfg=dict(
            window=1000, batch_size=100, knn=3, lam=1.0,
            n_iter=10, diagonal=False, eps=1e-4,
        ),
    ),
    'bca_pa': dict(
        cls='BCAAdapter',
        label='BCA-PA (prior only)',
        cfg=dict(
            tau=0.30, n1=30000.0, n2=10.0, update_la=False, update_pa=True,
        ),
    ),
    'bca_full': dict(
        cls='BCAAdapter',
        label='BCA (LA+PA)',
        cfg=dict(
            tau=0.30, n1=30000.0, n2=10.0, update_la=True, update_pa=True,
        ),
    ),
}

METHOD_ORDER = ['tda', 'dmn_zs', 'transclip_online', 'transclip_iso', 'bca_pa', 'bca_full']
