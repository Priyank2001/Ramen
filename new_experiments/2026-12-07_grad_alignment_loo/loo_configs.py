"""
Runs of the leave-one-out gradient-alignment experiment (plain data).

Pre-registered 2026-12-07, before any full run (ImageNet-C 5K, seed 0; baseline = the cached `ga_probe` run of
2026-11-18_grad_alignment, which is Ramen on every image):
  L1  On ImageNet-C (k = 1) the own entry is the zero-shot queue's whole contribution. Removing it lowers
      cos(g_hat, g_ce) on zero-shot-RIGHT images (the own entropy gradient is +0.99 aligned there) and raises it on
      zero-shot-WRONG images (own entropy gradient is -0.11 there), relative to ga_probe (medians).
  L2  Accuracy: leave-one-out differs from Ramen by more than the ImageNet-C noise floor (0.54, domain-averaged),
      sign not predicted (L1 says it trades fixes on wrong images against breaks on right ones).
  L3  The entry that replaces the own entry in the zero-shot queue is often another corruption of the same photo
      (same sample_idx): reported as a count, no threshold.

    from loo_configs import RUNS, LOO_RUN, OFF_RUN
"""
LOO_RUN = 'ga_probe_loo'           # exclude_self: true  (j != i)
OFF_RUN = 'ga_probe_loo_off'       # exclude_self: false (smoke only: must equal Ramen on 100.00% of images)
RUNS = {LOO_RUN: ('RamenGradientProbeLOO', {'exclude_self': True}),
        OFF_RUN: ('RamenGradientProbeLOO', {'exclude_self': False})}
NOISE_FLOOR = {'ImageNetC5K': 0.54}
