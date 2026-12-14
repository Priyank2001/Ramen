"""
Datasets, sweeps and pre-registered thresholds for the offline text-weighting screens (see README, written first).

    from tw_configs import DATASETS, families
    for w in families(): ...
"""
from tw_selectors import ProbTimesSoft, SemanticHard, SemanticSoft, Uniform, ZeroShotProb

TUNE = 'ImageNetC5K'                                   # tau_s* is picked here (G1) ...
HELD_OUT = ['ImageNetVariants', 'DomainNet']           # ... and applied unchanged here
DESCRIPTIVE = ['CIFAR100C', 'EuroSAT']                 # reported, not part of any test
DATASETS = [TUNE] + HELD_OUT + DESCRIPTIVE
LABEL = {'ImageNetC5K': 'ImageNet-C 5K', 'ImageNetVariants': 'ImageNet-R/A/Sketch', 'DomainNet': 'DomainNet',
         'CIFAR100C': 'CIFAR-100-C', 'EuroSAT': 'EuroSAT'}

REF_T = 3.0                                            # zs_prob T=3: best known active-set weighting
TEMPERATURES = [0.5, 1, 2, 3, 5, 10, 20, 50]
# CLIP class-text cosines sit in a narrow band (~0.5-0.95), so tau needs to be large to concentrate
TAUS = [1, 2, 5, 10, 20, 50, 100, 200, 400]

# Pre-registered thresholds
G1_RATIO = 1.2         # M_true on zero-shot-wrong images, relative to zs_prob T=3 at matched n_eff
G1_RIGHT_DROP = 0.05   # largest allowed relative drop of M_true on zero-shot-right images
G3_DELTA = 0.02        # AUROC(text margin) - AUROC(-H)
G3_MIN_DOMAINS = 8     # of 15 ImageNet-C corruptions


def families():
    yield Uniform()
    for T in TEMPERATURES:
        yield ZeroShotProb(T)
    for tau in TAUS:
        yield SemanticHard(tau)
        yield SemanticSoft(tau)
        yield ProbTimesSoft(REF_T, tau)
