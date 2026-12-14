"""Interpretation text for 01_classstats_pta.ipynb (written after the seed-0 runs; numbers from Sections 4-7)."""

INTERPRETATION = r"""
- **The pre-registered hypothesis is rejected.** The registered arm `mah_b0.001_M1_g0` loses to Ramen on every dataset:
  −8.06 points on CIFAR-10-C (−12,085 images; floor 0.31), −5.63 on EuroSAT (−1,521; floor 1.51), −5.26 on ImageNet-C
  (−3,944; floor 0.54). It is only +3.2 / +8.8 / +0.6 points above zero-shot. Verdict: **hurts** on both held-out datasets.
- **The class statistics do carry the signal; picking the class is what fails.** With $\alpha$ one-hot on the true class
  (ORACLE) the same statistics give +15.47 / +23.58 / +9.55 over Ramen with the spec step and +23.38 / +28.13 / +24.02 with a
  sign step. The label-free weightings put about chance weight on the true class of zero-shot-wrong images (Section 6a:
  0.10–0.17 on CIFAR-10-C against chance 0.10; 0.001–0.002 on ImageNet-C against 0.001). The statistics are filed by the
  zero-shot label, so a sharp weighting mostly re-selects the zero-shot class (mean $\alpha$ on it 0.41–0.66 on CIFAR-10-C).
- **On ImageNet-C the variance never leaves its initial value.** About 75 images per class, at low weight $e^{-H}$, against
  a prior pseudo-count of 1 leave $\sigma^2$ near 1, so $d$ is close to the squared Euclidean distance (median 1.7, spread
  between classes about 1.2) and every $\beta \le 1$ gives a near-uniform $\alpha$ ($N_{\text{eff}} \approx 1{,}000$). The
  spec arms equal the random-permutation control to within 0.01 points there.
- **The spec's step is too small.** $|g^{\text{push}}| \le 1$ per coordinate, and the mean is 0.05 (ImageNet-C) to 0.18. The
  sign-step diagnostic recovers 2.0–2.4 points on ImageNet-C and 1.1–2.1 on CIFAR-10-C (Section 6b), but the best sign arm
  stays 2.73 (ImageNet-C) and 6.07 (CIFAR-10-C) points below Ramen. On EuroSAT `mah_b0.01` with a sign step ties Ramen
  (+0.12, within the 1.51 floor; its permuted control −0.89), while `gll_b0.01` drops to −14.68: its sharp weighting
  ($N_{\text{eff}}$ 2.8, $\alpha$ on the zero-shot class 0.36) pushes towards the zero-shot class.
- **Class-mean gradients lose to Ramen's local retrieval (hypothesis, not measured directly).** With uniform-like
  weights and a sign step, a class-mean push (`perm_mah_b0.01_M1_sign_g0`) is −10.88 on CIFAR-10-C and −2.83 on ImageNet-C
  against Ramen, whose push is also an equal-weight average over classes but of the $k$ nearest stored gradients. The
  likely cost is averaging away the per-neighbourhood (per-corruption) gradient; the logs do not isolate it.
- **The blended classifier helps only where the text classifier is weak.** $\gamma > 0$ lowers accuracy on CIFAR-10-C and
  ImageNet-C (classifier-only $\gamma = 1$: 55.44% and 14.39% vs zero-shot 61.36% and 27.30%), probably because means filed
  by the zero-shot label inherit its sinks (hypothesis; not measured here). On EuroSAT (zero-shot 48.05%) $\gamma$ = 0.3–0.5 gives the best label-free numbers,
  up to +4.44 over Ramen (`gll_b0.001_M1_g0.5`). That is **post hoc** and rejected by the CIFAR-10-C screen. It agrees with
  the 2026-12-07 class-mean result on EuroSAT.
- **Sub-prototypes and Fisher scaling change nothing.** With seeding, $M = 3$ still ends with one active sub-prototype
  per class (0 of 1,000 ImageNet-C classes have two with more than 10 updates), and it is within 0.01 points of $M = 1$
  everywhere. Fisher scaling of `ln_post` is within 0.01 points of the plain arm.
- **Caveats.** Seed 0 only, but the losses are 3.7–26× the floors. $n_0$, $N_{\max}$ and the $\sigma^2$ initialisation
  were not tuned; a data-scaled variance prior could sharpen $\alpha$ on ImageNet-C. Section 6a shows the sharper weightings
  still pick the zero-shot class, so that alone is unlikely to close a 5-point gap.
- **Next step.** Don't run seeds 1–4. The one result worth carrying forward is the ORACLE gap: per-class gradient moments,
  read for the right class, are worth +24 points on ImageNet-C. Any label-free use of them needs a class-identification
  signal better than zero-shot. Earlier work in this repo (GMM labels, prior estimation, pseudo-label targets) has not found
  one.
"""
