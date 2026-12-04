"""
Datasets and variants of the DINO-keys experiment.

Pre-registered 2026-11-26 before any full run (DomainNet, seed 0 screen, domain-averaged accuracy):
  * a variant HELPS if accuracy - Ramen > noise floor (0.11), HURTS if < -0.11, else null;
  * dk_dino is the variant asked for (both uses of the CLIP distance replaced by DINOv2 distance, beta unchanged);
    dk_dino_search / dk_dino_weight split it into its two parts; dk_dino_bmatch rescales beta for the different
    distance scale of DINO space (rule below), so a null at beta = 5 is not just a temperature mismatch.
  * beta-matching rule: beta_dino = 5 * median(CLIP retrieved distance) / median(DINO retrieved distance), both
    medians taken from the smoke runs dk_off and dk_dino (200 images per domain, seed 0).

    from dk_configs import variants
  * Sharpness control (added 2026-11-26 23:40, after the seed-0 results, before running it): CLIP-only Ramen with a
    sharper weight. dk_clip_bsharp uses beta = 5 * median DINO distance / median CLIP distance (the inverse of the
    beta-matching rule, = 6.861), so beta * typical distance in CLIP equals that of dk_dino at beta = 5; dk_clip_b10
    shows the trend. Reading: if either reaches dk_dino_weight's gain (+0.58) within the floor, the DINO gain is
    explained by sharper weighting; if both stay below +0.58 - 0.11 = +0.47, DINO space adds something.

    variants('DomainNet', beta_matched=7.3)   # name -> ('RamenDinoKeys', cfg overrides on cfg/DomainNet/Ramen.yaml)
"""
DATASETS = {
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, floor=0.11, beta=5.0),
}
DINO_ARCH = 'dinov2_vitb14'


def variants(dataset, beta_matched=None, beta_sharp=None):
    beta = DATASETS[dataset]['beta']
    v = {
        'dk_off': ('RamenDinoKeys', {'search_space': 'clip', 'weight_space': 'clip'}),     # must equal Ramen
        'dk_dino': ('RamenDinoKeys', {'search_space': 'dino', 'weight_space': 'dino', 'beta': beta}),
        'dk_dino_search': ('RamenDinoKeys', {'search_space': 'dino', 'weight_space': 'clip', 'beta': beta}),
        'dk_dino_weight': ('RamenDinoKeys', {'search_space': 'clip', 'weight_space': 'dino', 'beta': beta}),
    }
    if beta_matched is not None:
        v['dk_dino_bmatch'] = ('RamenDinoKeys', {'search_space': 'dino', 'weight_space': 'dino',
                                                 'beta': float(beta_matched)})
    if beta_sharp is not None:
        v['dk_clip_bsharp'] = ('RamenDinoKeys', {'search_space': 'clip', 'weight_space': 'clip',
                                                 'beta': float(beta_sharp)})
    v['dk_clip_b10'] = ('RamenDinoKeys', {'search_space': 'clip', 'weight_space': 'clip', 'beta': 10.0})
    return v
