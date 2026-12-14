# Where does Ramen's true-class lift come from: the image's own re-encoding, or its retrieved step? (2026-12-10)

**Question.** `2026-12-10_wrong_alignment` found that on zero-shot-wrong images, Ramen's logit change raises the true
class more than other classes, after removing rank and class effects (median true-class percentile of $Q^{(2)}$ 0.92 ImageNet-C,
0.81 DomainNet, 0.89 EuroSAT). Is that information in the *step* (the retrieved, image-specific $\hat g_i$), or does
any Ramen-like step produce it, because each image's own forward pass through the adapted LayerNorms turns a generic
change into an image-specific one (re-encoding)?

**Design.** One GPU pass per dataset, seed 0. The memory is filled exactly as in Ramen (zero-shot gradients filed under
the zero-shot prediction), so $\hat g_i$ is Ramen's. Every batch is predicted once per arm, from $\theta_0$:

| Arm | Step $\theta_i = \theta_0 - d_i$ | What it keeps |
|---|---|---|
| `ramen` | $d_i = \eta\operatorname{sign}(\hat g_i)$ | everything (must equal Ramen on 100.00%) |
| `batch_mean` | $d_i = \eta\operatorname{sign}\big(\tfrac1B\sum_{b}\hat g_b\big)$, the same for all images of the batch | a generic Ramen direction, no image-specific retrieval |
| `shuffled` | $d_i = \eta\operatorname{sign}(\hat g_{\sigma(i)})$, $\sigma(i) = i - 1 \bmod B$ (another image of the batch) | a Ramen-like step retrieved for a different image |
| `random` | $d_i = \eta\operatorname{sign}(\xi_i)$, $\xi_i \sim \mathcal N(0, I)$ (seeded) | step size only (metric sanity) |

Batches mix corruptions / domains (mixed stream), so `batch_mean` is not even domain-specific. All arms are label-free.
The run saves the zero-shot softmax $p^0$ and each arm's softmax $p^a$ (full $C$ classes, float32).

**Measurement** (same as `2026-12-10_wrong_alignment`, recomputed per arm). $\Delta^a_i = \widetilde{\log p^a_i} - \widetilde{\log p^0_i}$;
rank profile $f^a_d(r)$ and class offset $G^a_{dc}$ re-estimated from that arm's own changes; $Q^{(2),a} = \Delta^a - F^a - G^a$;
$\pi_i$ = true-class percentile (**oracle**, description only); W = zero-shot-wrong images. Share of Ramen's lift:
$$s_a = \frac{\operatorname{median}_W \pi(Q^{(2),a}) - 0.5}{\operatorname{median}_W \pi(Q^{(2),\text{ramen}}) - 0.5}.$$

## Pre-registration (written 2026-12-10, before any run of this experiment)

- **R0 (metric sanity).** `random`: $s \le 0.25$ on every dataset. If it fails, the percentile credits any perturbation,
  and R1/R2 are not interpreted on that dataset.
- **R1 (main).** `batch_mean`: $s \ge 0.75$ ⇒ the lift comes **mostly from re-encoding** (a generic step suffices);
  $s \le 0.25$ ⇒ **mostly from the image-specific retrieved step**; otherwise **both**. Per dataset.
- **R2 (support).** `shuffled`, same thresholds. Expected to agree with R1. If `shuffled` ≪ `batch_mean`, a step
  retrieved for another image actively hurts.
- **My prediction:** R1 "both" on ImageNet-C and DomainNet ($s$ 0.3–0.7), "mostly retrieval" on EuroSAT (true-class
  queue carries 1/10 of the weight there).
- Descriptive: accuracy per arm (domain-averaged) vs Ramen, fixed / broken vs zero-shot, the top-1 bonus $f(1) - f(2)$
  per arm.

Sanity: arm `ramen` == the run's own Ramen prediction on 100.00% of images. This server (A5000) is not bitwise equal to
the October 3090 cache, so everything is computed from this run's $p^0$ and arms, never mixed with the old cache.
Smoke: 200 images per domain on EuroSAT and ImageNet-C.

## Files

| File | Job |
|---|---|
| `README.md` | question, design, pre-registration, results |
| `ss_methods.py` | arm classes (`RamenStep`, `BatchMeanStep`, `ShuffledStep`, `RandomStep`) and `RamenSameStep(Ramen)`, which predicts every batch once per arm from $\theta_0$ and then takes Ramen's own step |
| `ss_registry.py` | local method registry (`RamenSameStep` on top of Ramen's config) |
| `ss_experiment.py` | `SameStepExperiment(dataset)`: `.run()`, `.load()` (frame + memmapped softmax per arm), `.sanity_check()` |
| `run_same_step.py` | CLI: `python run_same_step.py <ds,...> [--smoke]` (prints peak GPU and the sanity line) |
| `queue.sh` | waited for the GPUs, ran both smoke tests, then the full runs (GPU 0: ImageNet-C, EuroSAT; GPU 1: DomainNet) |
| `ss_analysis.py` | `ArmAnalysis(ds)`: per-arm decomposition (reuses `../2026-12-10_wrong_alignment/wa_decompose.py`), `.summary()`, `.verdicts()` (R0–R2) |
| `ss_posthoc.py` | **post hoc**: continuous share, shuffled arm split by partner domain |
| `ss_plots.py` | share dot plot, accuracy vs noise floor, partner-domain dumbbell |
| `notebook_text.py`, `make_notebook.py` | markdown cells and builder of `01_same_step.ipynb` |
| `01_same_step.ipynb` | the report (executed) |
| `logs/` | `queue.log`, `smoke_*.log`, `full_gpu{0,1}.log` |
| `results/` | `<prefix>_samestep{.pkl,_p0.npy,_p_<arm>.npy}` (run), `<prefix>_samestep_analysis.pkl` (analysis cache) |

Prefix: `<ds>_<model>_mixed_nall_bs100_s0`. Produce: `bash queue.sh`, then `python make_notebook.py` and
`jupyter nbconvert --to notebook --execute --inplace 01_same_step.ipynb` (CPU, ~5 min).

## Results (seed 0, A5000)

**Sanity.** Arm `ramen` == the run's own Ramen prediction on 75,000 / 596,006 / 27,000 of 75,000 / 596,006 / 27,000
images (100.00%) on ImageNet-C / DomainNet / EuroSAT. Peak GPU 13.5 GB (ViT-B/16), 10.2 GB (ViT-B/32). W (zero-shot
wrong) = 54,534 / 281,180 / 14,023 images.

**Pre-registered share** ($s$ from the median of $\pi(Q^{(2)})$ on W; Ramen's median 0.924 / 0.811 / 0.889):

| Arm | ImageNet-C | DomainNet | EuroSAT |
|---|---|---|---|
| `batch_mean` | 0.874 → **s = 0.88** | 0.756 → **0.82** | 0.889 → **1.00** (saturated) |
| `shuffled` | 0.825 → 0.77 | 0.712 → 0.68 | 0.889 → 1.00 (saturated) |
| `random` | 0.529 → 0.07 | 0.509 → 0.03 | 0.556 → 0.14 |

**Accuracy** (domain-averaged, vs Ramen; fixed / broken vs zero-shot; floor 0.54 / 0.11 / 1.51):

| Arm | ImageNet-C | DomainNet | EuroSAT |
|---|---|---|---|
| `ramen` | 33.11 (7,212 / 2,846) | 56.79 (20,446 / 10,309) | 62.46 (4,962 / 1,074) |
| `batch_mean` | −2.29 (5,498 / 2,852) | −0.88 (16,762 / 11,498) | **+2.46** (5,930 / 1,379) |
| `shuffled` | −3.30 (4,524 / 2,635) | −1.06 (14,657 / 11,227) | −1.39 (5,129 / 1,617) |
| `random` | −5.95 (977 / 1,072) | −1.53 (4,251 / 4,792) | −14.91 (442 / 579) |

**Top-1 bonus** $f(1) - f(2)$: ramen +0.26 / +0.84 / +1.42; batch_mean +0.18 / +0.21 / +0.52; shuffled +0.16 / +0.20 / +0.35;
random ≈ 0. Mean $M(Q^{(2)})$ on W as a fraction of Ramen's: batch_mean 0.64 / 0.55 / 0.82, shuffled 0.47 / 0.44 / 0.62.

**Post hoc 1 (continuous share, mean of π on W):** batch_mean 0.83 / 0.82 / 0.91; shuffled 0.69 / 0.66 / 0.79;
random 0.05 / 0.02 / 0.03. Same ordering as the median; EuroSAT is no longer saturated.

**Post hoc 2 (shuffled, split by the partner's domain; Ramen's median on the same images):**

| | ImageNet-C same domain | ImageNet-C other | DomainNet same | DomainNet other |
|---|---|---|---|---|
| images in W | 3,691 (6.8%) | 50,843 (93.2%) | 63,317 (22.5%) | 217,863 (77.5%) |
| share $s$ | **0.95** | 0.75 | **0.92** | 0.59 |
| accuracy shuffled − Ramen (all images of the group) | **−0.10** | −3.53 | −0.57 | −1.28 |

## Why it should help / what happened

**Why the test makes sense.** `wrong_alignment` measured an image-specific true-class lift but could not say where it came from.
The arms keep each image's forward pass and change only the step. So the share that survives a non-own step is the part
of the lift that does not need the image's own retrieval.

**What happened.**
- The random step keeps almost nothing (R0). The metric is specific.
- One step shared by 100 images from mixed domains keeps 82–100% of the true-class *direction* of the lift (R1). So the
  true-class preference is produced mainly by each image's own re-encoding of a generic Ramen direction, not by what
  that image retrieved. This contradicts my prediction ("both", and "mostly retrieval" on EuroSAT).
- The image's own step still makes the lift *larger* (the margin keeps only 0.55–0.82 with the shared step). It also carries
  most of the top-1 bonus (DomainNet +0.84 → +0.21 with the shared step). Self-retrieval from the image's own
  zero-shot class is what makes the step confirm its own prediction.
- Post hoc: what own-image retrieval adds is mostly **domain matching**. A step borrowed from the same domain is nearly as
  good as the own step, both in lift (0.95 / 0.92) and, on ImageNet-C, in accuracy (−0.10, inside the floor). A step from
  another domain is clearly worse. Not tested: whether a *same-domain shared* step (mean over a domain) matches Ramen. The
  stream here is mixed, so no arm did that. Untested hypothesis for *why* re-encoding favours the true class: the step undoes
  part of the normalisation shift caused by the corruption or domain.
- Accuracy: shared steps lose −2.29 / −0.88 on ImageNet-C / DomainNet (beyond floor), because they come from a domain mix.
  On EuroSAT (one domain) the batch mean is +2.46 over Ramen (above floor 1.51, single seed, exploratory). That fits the same
  picture: within one domain, averaging removes per-image noise and most of the self-confirming bonus.

## Verdicts

- **R0** (random s ≤ 0.25): **passes** on all three (0.07 / 0.03 / 0.14).
- **R1** (batch_mean): **mostly re-encoding** on ImageNet-C (0.88), DomainNet (0.82), EuroSAT (1.00, saturated; 0.91 on the
  post-hoc mean). Prediction wrong.
- **R2** (shuffled): **mostly re-encoding** on ImageNet-C (0.77) and EuroSAT (1.00); **both** on DomainNet (0.68).
- **As methods** (descriptive): batch_mean **hurts** on ImageNet-C and DomainNet; **+2.46 on EuroSAT** (single seed, needs
  seeds 0–4); shuffled and random **hurt**.
