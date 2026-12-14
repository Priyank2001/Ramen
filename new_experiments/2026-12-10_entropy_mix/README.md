# Entropy-weighted mix of the zero-shot and adapted predictions (2026-12-10)

**Question (user, 2026-12-10).** After Ramen's one gradient step, can the final prediction weight the softmax
outputs by their entropy, so that the more confident of {zero-shot, adapted} counts more?

Offline and exact: Ramen's memory stores zero-shot features and gradients, so its predictions never feed back into the
stream, and every variant below is a function of the cached softmax pair $(p^0_i, p^1_i)$ alone. No GPU. Inputs: the
October 3090 cache `../results/<ds>_<model>_mixed_nall_bs100_s<seed>_{NoAdapt,Ramen}{.pkl,_probs.npy}`.
Nothing in `src/`, `cfg/`, the harness or earlier folders is edited.

**Prior work.** A zero-shot anchor (4 variants, mostly weight-space) and a hard gate "keep zero-shot when confident"
failed (≤ +0.01; `findings_and_directions.md` §4: harmful and helpful flips have the same margin profile).
`2026-12-10_wrong_alignment` found Ramen gives the zero-shot top-1 class a label-free bonus, and removing it hurts.
A soft per-image mix weighted by *both* entropies is untested. **My prediction: null** (Ramen lowers the entropy of most
images, so the mix will mostly follow Ramen).

## Pre-registration (written before any number of this experiment was computed)

### Math

Ramen (notation `references/ramen.md`): $p^0_i = \operatorname{softmax}(100\,z_i^\top W)$ zero-shot,
$p^1_i = \operatorname{softmax}(100\,\tilde z_i^\top W)$ after the step $\theta_i = \theta_0 - \eta\operatorname{sign}\hat g_i$;
Ramen predicts $\arg\max_c p^1_{ic}$. $H(p) = -\sum_c p_c\log p_c$.

| Variant | Final prediction $\arg\max_c$ of | Weights | Label-free |
|---|---|---|---|
| `ramen` | $p^1_i$ | — | yes |
| `ent_mix` (main) | $w^0_i p^0_i + w^1_i p^1_i$ | $w^k_i = \dfrac{e^{-H(p^k_i)/T}}{e^{-H(p^0_i)/T} + e^{-H(p^1_i)/T}}$, $T = 1$ | yes |
| `ent_mix_T` | same | $T \in \{0.25, 0.5, 2\}$, **tuned on CIFAR-10-C seed 0 only**, then frozen | yes |
| `min_ent` | the one of $p^0_i, p^1_i$ with lower entropy ($T \to 0$) | — | yes |
| `const_mix` (control) | $(1-\bar w)p^0_i + \bar w p^1_i$ | $\bar w$ = mean of $w^1_i$ of `ent_mix` on that dataset and seed | yes (one constant per stream; uses the whole stream, so slightly optimistic) |

The control has the same average weight as `ent_mix` but no per-image entropy information. If `ent_mix` does not beat
it, the entropy is not what helps.

### Datasets, floors, seeds

Seed 0 screen on six datasets: CIFAR-10-C (150,000), CIFAR-100-C (150,000), ImageNet-C 5K (75,000), DomainNet
(596,006), EuroSAT (27,000), ImageNet-R/A/Sketch (88,389). Accuracy is domain-averaged. Floor = 2 × (max − min) of
cached Ramen over seeds 0–4 (3090 cache): 0.31 / 0.21 / 0.54 / 0.11 / 1.51 / 0.48.

### Rules

- **H1 (`ent_mix` works).** `ent_mix − ramen` > floor on at least 2 of 6 datasets, and > −floor on all 6.
- **H2 (the entropy is what helps).** On every dataset where H1's gain clears the floor, `ent_mix − const_mix` > floor.
- **`ent_mix_T`, `min_ent`:** the same two rules. $T$ is chosen on CIFAR-10-C seed 0, and that dataset is then excluded
  from the count for `ent_mix_T` (5 held-out datasets, at least 2 above the floor).
- A variant that passes H1 and H2 at seed 0 gets seeds 1–4 where cached probabilities exist (CIFAR-10-C, CIFAR-100-C,
  EuroSAT, ImageNet-R/A/Sketch). Pass: mean gain > floor and 5/5 seeds positive.

Descriptive: the share of images whose entropy goes down after the step, mean $w^1$, fixed / broken vs Ramen,
`min_ent`'s choice by outcome.

## Files

| File | Job |
|---|---|
| `README.md` | pre-registration, math, results, verdicts |
| `em_data.py` | `PredictionPair`: cached (p0, p1) for a dataset and seed; re-orders seed-0 NoAdapt rows for other seeds |
| `em_combiners.py` | one class per rule: `RamenOnly`, `EntropyMix(T)`, `MinEntropy`, `ConstantMix` |
| `run_entropy_mix.py` | CLI: every rule on the cached pairs, asserts `ramen` == cached Ramen → `results/<ds>_s<seed>_mix.pkl` |
| `em_analysis.py` | pure tables: accuracies, T choice, H1/H2 verdicts, descriptive, disagreement AUROC, oracle threshold bound |
| `em_plots.py` | gain vs noise floor dot plot |
| `make_notebook.py`, `01_entropy_mix.ipynb` | notebook (executed) |
| `logs/` | run and analysis logs |

Run (CPU, ~2 min): `python run_entropy_mix.py CIFAR10C,CIFAR100C,ImageNetC5K,DomainNet,EuroSAT,ImageNetVariants 0`
(with `HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen`, python of the `tta` env).

## Results (seed 0, domain-averaged, vs Ramen; floor in brackets)

Sanity: the `ramen` rule reproduces cached Ramen on 100.00% of images on all six datasets.

| Rule | C10C (0.31) | C100C (0.21) | IN-C (0.54) | DN (0.11) | EuroSAT (1.51) | IN-R/A/S (0.48) |
|---|---|---|---|---|---|---|
| Ramen accuracy | 72.61 | 46.10 | 33.08 | 56.80 | 62.63 | 47.86 |
| `ent_mix` (T = 1) | +0.10 | +0.10 | +0.01 | −0.05 | −0.37 | −0.09 |
| `ent_mix_T0.5` (T chosen on C10C) | (+0.13, tuning set) | +0.11 | +0.04 | −0.01 | −0.21 | −0.05 |
| `min_ent` | +0.09 | +0.05 | −0.02 | +0.04 | −0.05 | +0.07 |
| `const_mix` (control, same mean weight as `ent_mix`) | +0.11 | +0.13 | +0.10 | −0.05 | −0.25 | −0.14 |

The step lowers the entropy on 91.2–98.8% of images; mean $w^1$ 0.60–0.74; `ent_mix` keeps Ramen's prediction on
89.7–95.6% and fixes ≈ as many as it breaks (e.g. ImageNet-C 910 / 899, DomainNet 3,559 / 4,074).

Mechanism (descriptive). On images where zero-shot and Ramen disagree and one is right (6,082–33,879 per dataset), Ramen
is right in 62–82%. $w^1$ ranks "Ramen right" above "zero-shot right" with AUROC 0.60–0.74 (not blind), but the
**label-tuned best threshold** for switching to zero-shot gains only 8–192 images = 0.02–0.13 pooled points, below every floor.

## Why it should help / what happened

*Why it should help.* If adaptation sometimes makes an image less confident, that may signal a wrong step, and the zero-shot
prediction should then get more weight. *What happened:* the step lowers the entropy almost everywhere (top-1 bonus,
`2026-12-10_wrong_alignment`), so the weights barely vary. Where the two disagree the entropy has some signal, but not
enough to find a subset where zero-shot is right more often than Ramen: even the label-tuned bound stays below the floor.
Per-image weighting is no better than a constant mix, so the small CIFAR gains (+0.10) are plain averaging (calibration
smoothing), not entropy.

## Verdicts

| Rule | Verdict |
|---|---|
| `ent_mix` | **null** (0 of 6 above the floor; H1 fails) |
| `ent_mix_T0.5` | **null** (0 of 5 held out above the floor) |
| `min_ent` | **null** |
| entropy switching, any threshold | dead: the label-tuned upper bound is below every floor |

No seeds 1–4 (screen not passed). Entropy-based weighting of the output is closed; add it to the dead ends.
