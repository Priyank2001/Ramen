"""
Datasets, noise floors, step arms and pre-registered tests for the step-arm sweep (2026-12-07).

    from sa_configs import DATASETS, ARMS, RUN_NAME
    d = DATASETS['ImageNetC5K']   # model, num_workers, floor

Every arm reuses Ramen's exact aggregated gradient g_hat (same memory, same retrieval) and changes only how the
SignSGD step is applied: which LayerNorm parameters move (masks), or whether the memory is queried again with the
adapted features and a second step is taken (re-query). Noise floors = 2 x (max - min) of Ramen over seeds 0-4.
Nothing in src/ or cfg/ is edited; RamenStepSweep starts from cfg/<dataset>/Ramen.yaml.
"""

RUN_NAME = 'step_sweep'

DATASETS = {
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54),
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, floor=0.11),
    'CIFAR100C': dict(model='clip_vitbase16', num_workers=4, floor=0.21),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=4, floor=1.51),
}

# LayerNorm groups of the CLIP ViT visual encoder (26 LayerNorms: ln_pre, 12 x (ln_1, ln_2), ln_post).
# Block index: ln_pre = -1, resblocks.i = i, ln_post = 12. ln_1 sits before attention, ln_2 before the MLP.
EARLY, MID, LATE = (-1, 0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11, 12)

# (arm type, kwargs). Order = column order in <prefix>_steps.npz. 'n_ln' = LayerNorms moved, out of 26.
ARMS = [
    ('mask', {'label': 'ramen'}),                                   # all 26 LNs: must equal cached Ramen 100.00%
    # where the step acts: block thirds and their complements
    ('mask', {'label': 'early', 'blocks': EARLY}),                  # ln_pre + blocks 0-3 (9 LNs)
    ('mask', {'label': 'mid', 'blocks': MID}),                      # blocks 4-7 (8 LNs)
    ('mask', {'label': 'late', 'blocks': LATE}),                    # blocks 8-11 + ln_post (9 LNs)
    ('mask', {'label': 'no_early', 'blocks': MID + LATE}),          # 17 LNs
    ('mask', {'label': 'no_late', 'blocks': EARLY + MID}),          # 17 LNs
    # which kind of LayerNorm / which affine part
    ('mask', {'label': 'ln_attn', 'kinds': ('ln_1',)}),             # the 12 pre-attention LNs
    ('mask', {'label': 'ln_mlp', 'kinds': ('ln_2',)}),              # the 12 pre-MLP LNs
    ('mask', {'label': 'ln_post', 'kinds': ('ln_post',)}),          # the final LN only (1 LN)
    ('mask', {'label': 'weight_only', 'parts': ('weight',)}),       # scales gamma of all 26 LNs
    ('mask', {'label': 'bias_only', 'parts': ('bias',)}),           # shifts beta of all 26 LNs
    # MATCHED CONTROLS: a fixed random coordinate mask moving the same number of parameters
    ('random_mask', {'label': 'rand_1of26', 'frac': 1 / 26}),       # matches ln_post
    ('random_mask', {'label': 'rand_9of26', 'frac': 9 / 26}),       # matches early / late
    ('random_mask', {'label': 'rand_13of26', 'frac': 13 / 26}),     # matches weight_only / bias_only (attn/mlp 12)
    ('random_mask', {'label': 'rand_17of26', 'frac': 17 / 26}),     # matches no_early / no_late
    # re-query: retrieve again with the features of the adapted model, then step again
    ('requery', {'label': 'requery_2step', 'keep_first': True}),   # theta_0 - eta s(g) - eta s(g')
    ('requery', {'label': 'requery_only', 'keep_first': False}),   # theta_0 - eta s(g')
    ('repeat', {'label': 'double_step', 'n': 2}),                   # MATCHED CONTROL: theta_0 - 2 eta s(g)
]

# Pre-registered 2026-12-07, before any result (seed-0 screen, domain-averaged, per dataset):
#   H1 (late-only step): late - ramen > floor  AND  late - rand_9of26 > floor.
#      Motivation: early CLIP layers are less corruption-robust (2026-12-06_sink_anatomy), so moving them may break.
#   H2 (re-query): requery_2step - ramen > floor  AND  requery_2step - double_step > floor
#      (the second test rules out "just a larger step").
#   All other arms are descriptive (where Ramen's gain lives); no claims from them without seeds 1-4.
#   A dataset that passes H1 or H2 gets seeds 1-4 with the same rule plus 5/5 seeds positive.
