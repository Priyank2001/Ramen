# 2026-12-13 · Hide the own entry only when the image is likely misclassified

**Question.** `cm_noself` hides each image's own cache entry from dino_cm's DINOv2 search
(`2026-12-13_cm_noself_seeds`). Over dino_cm it gains +0.12 to +0.83 points, positive on every held-out seed outside
ImageNet-V2. The seed-0 probe shows where that comes from:
- on zero-shot-**wrong** images it adds fixes, because the own entry pushes toward the wrong zero-shot class;
- on zero-shot-**right** images it gives some back on four datasets (CIFAR-100-C net +2,181 → +900 images vs Ramen).

If the own entry is hidden **only when the image is likely misclassified**, can we keep the first and avoid the second?

## Why an offline replay is exact

dino_cm and cm_noself use the same memory: entries are filed by zero-shot class and never written from the adapted
model. Every image's step starts from $\theta_0$ (predict, then reset). Hiding the own entry changes only that image's
own update $\hat g_i$. So a rule that hides for a flagged set $F$ predicts
$$\hat y^{\text{rule}}_i = \begin{cases}\hat y^{\text{noself}}_i & i\in F\\ \hat y^{\text{cm}}_i & i\notin F\end{cases}$$
This is computed from the cached seed 0–4 predictions of deployed dino_cm (`2026-12-12_dino_push_all`) and deployed
cm_noself (`2026-12-13_cm_noself_seeds`); seed 0 of cm_noself comes from the gated probe column. Zero-shot outputs
(NoAdapt) do not depend on stream order, so each image's seed-0 zero-shot values are mapped to the other seeds by
(domain_idx, sample_idx). On ImageNet-C, which has NoAdapt for every seed, the mapped values are checked against the
cached ones. No GPU run is needed. If a rule passes, a deployed GPU run confirms it.

## Pre-registration (written 2026-12-13, before any replay number was computed)

**Rules** (label-free unless marked ORACLE):

| rule | hide the own entry iff | seeds | deployment cost |
|---|---|---|---|
| `disagree` | dino_cm's adapted prediction ≠ zero-shot prediction | 0–4 | a second step for flagged images |
| `high_entropy` | zero-shot entropy / log C > τ; τ tuned on **ImageNet-C seed 0 only** over a grid 0.10–0.90 (step 0.05), then frozen | 0–4 | none |
| `cm_top_not_zs` | dino_cm's highest-weighted queue ≠ the zero-shot class | 0 only (logged in the probe) | none |
| `ORACLE_zs_wrong` | zero-shot prediction ≠ true label (**uses labels**) | 0–4 | upper bound for any flag |
| `random_like_disagree` | random, at the same rate as `disagree` (control) | 0–4 | — |

**Primary quantity.** $\Delta$ = acc(rule) − acc(cm_noself), domain-averaged and paired per seed. cm_noself is what the
rule must beat; Δ vs dino_cm is also reported.

**Bar.** The same as `2026-12-13_cm_noself_seeds`: the larger of Ramen's and dino_cm's noise floor.

| Dataset | Bar |
|---|---|
| ImageNet-V2 | 0.88 |
| EuroSAT | 1.65 |
| ImageNet-C | 0.54 |
| ImageNet-R/A/Sketch | 0.54 |
| CIFAR-100-C | 0.48 |
| DomainNet | 0.17 |

**Verdict per rule and dataset** (seeds 0–4):
- **works** if mean Δ > bar;
- **hurts** if mean Δ < −bar;
- otherwise **null**.

`cm_top_not_zs` is seed 0 only, so it gets a screen result, not a verdict.

**Read first: the ceiling.** If the ORACLE rule's Δ vs cm_noself is below the bar on a dataset, no label-free flag can
pass there. That is reported before the label-free rules.

**Held out.** τ is fitted on ImageNet-C seed 0. ImageNet-C seeds 1–4 and all other datasets are held out for
`high_entropy`. The other rules have no fitted parameter.

## Files

| File | Job |
|---|---|
| `cn_replay.py` | `Replay` (one dataset and seed: aligned predictions, flags, rule accuracy), `tune_tau` |
| `run_replay.py` | tunes τ, replays every rule, dataset and seed, and writes `results/replay.csv` and the tables |

## Results

CPU replay, 2026-12-13. Output is in `results/replay.csv` (per seed) and `results/summary.csv`.

**Mapping check.** On ImageNet-C, zero-shot predictions mapped from seed 0 equal each seed's own NoAdapt cache on
75,000 of 75,000 images (100.0000%), for each of seeds 1–4.

**τ for `high_entropy`.** Tuned on ImageNet-C seed 0, it landed on the grid edge, τ = 0.10: hiding *more* was always
better there. The rule then flags 67–97% of images and behaves almost like cm_noself.

### Δ vs cm_noself, seeds 0–4 (points; mean, positive seeds)

| Dataset | Bar | ORACLE_zs_wrong (ceiling) | disagree | high_entropy | random control | cm_top_not_zs (s0 screen) |
|---|---|---|---|---|---|---|
| ImageNet-V2 | 0.88 | +0.12 (5 of 5) | +0.29 (5 of 5) | −0.00 | −0.11 | +0.06 |
| EuroSAT | 1.65 | +0.33 (5 of 5) | −0.52 (0 of 5) | 0.00 | −0.46 | −0.02 |
| ImageNet-C 5K | 0.54 | **−0.28** (0 of 5) | −0.14 (0 of 5) | −0.04 | −0.25 | −0.41 |
| ImageNet-R/A/Sketch | 0.54 | **−0.06** (0 of 5) | −0.16 (0 of 5) | −0.02 | −0.34 | −0.22 |
| CIFAR-100-C | 0.48 | **+0.84** (5 of 5) | **−0.72** (0 of 5) | −0.02 | −0.46 | +0.14 |
| DomainNet | 0.17 | +0.14 (5 of 5) | −0.07 (0 of 5) | −0.00 | −0.09 | −0.03 |

How many images each rule flags, as a share of all images, and how many of the flagged images zero-shot gets wrong:

| Dataset | `disagree` flags | of which zero-shot wrong | `ORACLE_zs_wrong` flags |
|---|---|---|---|
| CIFAR-100-C | 45.4% | 93.3% | 62.9% |
| ImageNet-C | 50.4% | 94.6% | 72.7% |
| DomainNet | 23.3% | 91.4% | 47.2% |

**Verdicts against the bar, seeds 0–4:**

| Rule | Verdict |
|---|---|
| `disagree` | **hurts** on CIFAR-100-C (−0.72, bar 0.48); null on the other five |
| `high_entropy` | null on all six |
| `ORACLE_zs_wrong` | works on CIFAR-100-C (+0.84) only; null elsewhere, and negative on ImageNet-C and ImageNet-R/A/Sketch |
| `cm_top_not_zs` | screen only: at seed 0 it beats cm_noself on 2 of 6 datasets (+0.06, +0.14), both below the bar |

None of the label-free rules beats cm_noself above the bar anywhere.

### Why it should help / what actually happened

- **Should help.** On zero-shot-right images the own entry's gradient is ≈ the CE gradient, so hiding it there loses a
  good signal. Keeping it there should recover the CIFAR-100-C give-back (net +2,181 → +900 images at seed 0).
- **Happened: the ceiling is low.** Even a perfect flag (`ORACLE_zs_wrong`) clears the bar only on CIFAR-100-C (+0.84).
  - On ImageNet-C (−0.28) and ImageNet-R/A/Sketch (−0.06), hiding only on zero-shot-wrong images is *worse* than hiding
    always. This matches the seed-0 split: there, hiding also helps zero-shot-right images (ImageNet-C +845 → +1,069).
    So the own entry is not "good when zero-shot is right" on those datasets.
  - On ImageNet-V2, EuroSAT and DomainNet the ceiling (+0.12, +0.33, +0.14) is below the bar.
- **Happened: `disagree` picks the wrong images.** It is precise about zero-shot errors (82–95% of the images it flags
  are zero-shot wrong; 93% on CIFAR-100-C), but it hurts on CIFAR-100-C (−0.72). It flags images that dino_cm has *already* moved off the
  zero-shot class. Hiding the own entry there undoes some of those moves.
  - **Hypothesis, not tested:** cm_noself's gain comes from images where dino_cm still predicts the (wrong) zero-shot
    class, which this rule never flags.
- **Happened: `high_entropy` collapses to cm_noself.** The tuned τ sits at the grid edge, so it flags nearly everything.
- **Random control.** Hiding on a random subset at `disagree`'s rate is below cm_noself everywhere (−0.09 to −0.46).
  That is expected: it is an interpolation between dino_cm and cm_noself.

**Conclusion.** Conditional hiding is a dead end with these signals. Even with true labels it beats always-hiding by
more than the bar only on CIFAR-100-C. Keep **cm_noself** (always hide) as the variant. No GPU confirmation run is
needed, because no rule passed.
