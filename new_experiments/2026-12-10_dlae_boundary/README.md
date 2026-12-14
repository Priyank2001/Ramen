# Boundary points after Ramen adaptation, by DLAE's rule (2026-12-10)

**Question.** After Ramen adapts, which test images sit on a class boundary? Use DLAE's own test (Wu et al., CVPR 2026,
"Dynamic Logits Adjustment and Exploration for TTA in VLMs"): an image is a *boundary point* when its top-1 class
**flips under the dynamic logit adjustment** (DLA), the prior-based rescaling that shrinks the logits of classes the
stream has predicted often. Then ask what that split says about Ramen's errors.

Offline (the GPU only does one fp16 matmul to rebuild the logits), seed 0, from the October 3090 cache: Ramen's adapted image features (`Ramen_feats.npy`, the feature
its final prediction is made from) times the text head (`2026-11-21_hubness/results/<ds>_text_features.npy`) give the
exact adapted logits. Labels and domain ids are used only to describe. Nothing in `src/`, `cfg/`, the shared harness or
earlier folders is edited.

**Source of the rule.** DLAE code, github.com/whynotcooper/Dynamic-Logits-Adjustment-and-Exploration-for-Test-Time-Adaptation-in-Vision-Language-Models
(read 2026-12-10): `utils.py` `logits_adjustment`, `exp_decay`, `get_clip_logits` (single-image branch; the
`doubt` flag), `main_dlae.py` `run_test_dlae` (`counter`, `count`, `conf_counter`, `update_mean_conf`),
`configs/*.yaml` (`belta` = α for ViT-B/16). The paper PDF could not be fetched (CVF returns 403), so the rule below
is the released code's, not the paper's text.

## Pre-registration (written 2026-12-10, before any number of this analysis was computed)

### Math

Ramen notation (`.claude/skills/ramen-experiment/references/ramen.md`). Stream position $i = 1,\dots,N$ (seed-0
mixed stream). $\tilde z_i$ = Ramen's adapted, normalised feature of $x_i$; $w_c$ = text embedding of class $c$;
adapted logits $s_{ic} = 100\,\tilde z_i^\top w_c$ (Ramen's prediction is $\hat y^{\,R}_i = \arg\max_c s_{ic}$),
$p_i = \operatorname{softmax}(s_i)$. The same rule run on the zero-shot logits $s^0_{ic} = 100\, z_i^\top w_c$ is the
"before adaptation" reference.

**DLAE state** (label-free, causal: built only from images earlier in the stream), initialised as in DLAE:
$n_c(1) = 1$, $n(1) = C$, $m_c(1) = 0$, $k_c(1) = 0$.

**Dynamic logit adjustment** of image $i$:
$$\pi_c(i) = \frac{n_c(i)}{n(i)},\qquad
\delta_i = p_{i,\hat y^R_i} - m_{\hat y^R_i}(i),\qquad
s'_{ic} = s_{ic}\,\exp\!\big(-\alpha\,(1-\delta_i)\,\pi_c(i)\big),\qquad
\hat y'_i = \arg\max_c s'_{ic}.$$
$\pi_c$ is the running share of images assigned to $c$ (with a +1 prior). $m_c$ is the running mean confidence of
those images. An image less confident than its class's average ($\delta_i < 0$) gets a stronger adjustment. Frequent
classes are shrunk most, since every logit is $>0$ here (CLIP cosines). Note the factor multiplies the raw logits, so
it is not a shift in log-probability space.

**Boundary point** (DLAE's `doubt` flag):
$$b_i = \mathbb 1\big[\hat y'_i \ne \hat y^R_i\big].$$
The image's predicted class is sensitive to the class-frequency correction, so it lies near the boundary between
$\hat y^R_i$ and $\hat y'_i$. Points with $b_i = 0$ are *interior* points.

**State update** (after image $i$, with the adjusted prediction, as DLAE does):
$n_{\hat y'_i} \mathrel{+}= 1$, $n \mathrel{+}= 1$,
$m_{\hat y'_i} \leftarrow \big(k_{\hat y'_i} m_{\hat y'_i} + p'_{i,\hat y'_i}\big)/(k_{\hat y'_i}+1)$,
$k_{\hat y'_i} \mathrel{+}= 1$, with $p'_i = \operatorname{softmax}(s'_i)$.

**Semantic consistency** of a boundary point (DLAE's cache weight uses it, $\text{H}\cdot e^{-\alpha_1\kappa_i}$):
$\kappa_i = \cos(w_{\hat y^R_i}, w_{\hat y'_i})$. Here it is only a descriptor, not used to select anything.

**Controls (matched in count).** With $n_b = \sum_i b_i$:
- *margin-matched*: the $n_b$ images with the smallest adapted logit margin $s_{i(1)} - s_{i(2)}$ (top-1 minus top-2);
- *random-matched*: $n_b$ images drawn uniformly (numpy seed 0).

DLAE's flip test is a margin test whose threshold depends on how often the two classes are predicted. The
margin-matched control asks whether that class-frequency dependence adds anything over a plain small-margin test.

**Read-outs** (true label $y_i$: **oracle, description only**): Ramen error rate $\Pr[\hat y^R_i \ne y_i]$ per group;
outcome of adaptation per image (fixed = zero-shot wrong → Ramen right, broken = right → wrong, both right, both wrong);
on boundary points, whether $y_i = \hat y^R_i$, $y_i = \hat y'_i$, or neither.

**Exploratory E1 (label-free).** Predict with $\hat y'_i$ (DLA on Ramen's logits) instead of $\hat y^R_i$; domain-averaged
accuracy vs Ramen against the noise floor.

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $\alpha$ | adjustment strength | `DLAEBoundary(alpha=…)` | pre-registered per dataset, below |
| $\pi_c$ | running prediction share | `DynamicLogitAdjustment.count / .total` | init 1 / C |
| $m_c$ | running mean adjusted confidence | `DynamicLogitAdjustment.conf_mean` | init 0 |
| $b_i$ | boundary flag | `boundary` column | — |
| $\kappa_i$ | text similarity of the two classes | `kappa` column | — |

**α (pre-registered).** DLAE's own ViT-B/16 value where it has the dataset: ImageNet-C **0.8** (`imagenet.yaml`
`belta`), EuroSAT **1.0** (`eurosat.yaml` `belta`). DomainNet, CIFAR-10-C, CIFAR-100-C: **1.0** (no DLAE config;
DLAE's EuroSAT / Pets value). Sweep $\alpha \in \{0.5, 0.8, 1, 2, 3.2\}$ (3.2 = largest ViT-B/16 value), descriptive only.

### Hypotheses (seed 0; ImageNet-C 5K, DomainNet, EuroSAT, CIFAR-10-C, CIFAR-100-C; main α)

- **H1 (boundary points are where Ramen fails).** Ramen's error rate on boundary points is ≥ 2× its error rate on
  interior points, on every dataset.
- **H2 (the class-frequency term adds to a plain margin test).** Ramen's error rate on DLAE boundary points is higher
  than on the margin-matched set, on ≥ 4 of 5 datasets.
- **H3 (adaptation moves images off the boundary).** Fewer boundary points under Ramen's logits than under the
  zero-shot logits (same rule, same α), on every dataset.
- **E1 (exploratory).** DLA-on-Ramen accuracy − Ramen accuracy > noise floor (CIFAR-10-C 0.31, CIFAR-100-C 0.21,
  ImageNet-C 0.54, DomainNet 0.11, EuroSAT 1.51). A pass would only justify a pre-registered seeds 0–4 test.

Descriptive (no rule): boundary share and error rates per domain, along the stream, by $\kappa$ tertile, the most
common boundary class pairs, the composition of Ramen's fixed / broken images by group, the α sweep.

**Gate.** Sanity check before any result: $\arg\max_c s_{ic}$ must equal the cached Ramen prediction (and
$\arg\max_c s^0_{ic}$ the cached NoAdapt prediction) on ≥ 99.9% of images per dataset (the cached features are fp16).
Images where they differ are reported. Below 99.9% → stop.

## Files

| File | Job |
|---|---|
| `bd_data.py` | `CachedLogits`: cached features × text head → adapted / zero-shot logits (fp16, batches of 100, as the model), aligned frame, class names |
| `bd_rule.py` | `DynamicLogitAdjustment` (DLAE's DLA + doubt flag, ported), boundary selectors (DLAE, margin-, random-matched) |
| `bd_analysis.py` | pure functions over the per-image tables: sanity, hypotheses, tables (no model, no side effects) |
| `bd_plots.py` | one function per figure |
| `run_boundary.py` | CLI: compute per-image tables for datasets and α values → `results/` |
| `notebook_text.py` | markdown cells of the notebook |
| `make_notebook.py` | writes `01_dlae_boundary.ipynb` |
| `01_dlae_boundary.ipynb` | the report (executed) |
| `results/` | `<ds>_s0_a<α>.pkl` per-image tables (25: 5 datasets × 5 α) |
| `logs/` | run logs |

## How to run

```bash
cd new_experiments/2026-12-10_dlae_boundary
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
export CUDA_VISIBLE_DEVICES=0
$PY run_boundary.py CIFAR10C,CIFAR100C,ImageNetC5K,DomainNet,EuroSAT --smoke --alphas 1   # 3,000 images, port check
$PY run_boundary.py CIFAR10C,CIFAR100C,ImageNetC5K,DomainNet,EuroSAT                      # main α + sweep, ~8 min
$PY make_notebook.py
JUPYTER_PATH=/home/liyana/.local/share/jupyter $PY -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=tta 01_dlae_boundary.ipynb   # the default python3 kernel has an older numpy
```

Port check: identical (unadjusted, adjusted) predictions to a line-by-line torch transcription of DLAE's code on
3,000 of 3,000 images, every dataset, both logit sources. Logit check (gate): argmax reproduces the cached Ramen and
NoAdapt predictions on 100.000% of images on all 5 datasets. That needs fp16 in batches of 100: fp32 logits miss
0.3–0.6%, and fp16 in 50k chunks misses 0.16–0.34% of CIFAR-100-C, because the matmul accumulation order differs.

## Results (seed 0, pre-registered α; counts pooled, accuracies domain-averaged)

| Dataset | boundary after (before) | Ramen error: boundary / interior / margin-matched | share of Ramen's errors on boundary | broken enrichment | E1 Δ vs floor |
|---|---|---|---|---|---|
| CIFAR-10-C | 5,950 of 150,000, 4.0% (16,776) | 75.4% / 25.4% / 66.5% | 4,484 of 41,084 (10.9%) | 4.26× | **+0.45** vs 0.31 |
| CIFAR-100-C | 6,694 of 150,000, 4.5% (14,517) | 89.2% / 52.3% / 83.9% | 5,968 of 80,856 (7.4%) | 2.10× | **+0.47** vs 0.21 |
| ImageNet-C 5K | 827 of 75,000, 1.1% (2,957) | 90.6% / 66.7% / 85.6% | 749 of 50,191 (1.5%) | 1.39× | +0.06 vs 0.54 |
| DomainNet | 11,804 of 596,006, 2.0% (34,506) | 93.1% / 44.5% / 87.0% | 10,991 of 271,040 (4.1%) | 2.75× | +0.08 vs 0.11 |
| EuroSAT | 5,484 of 27,000, 20.3% (8,084) | 77.5% / 27.1% / 62.9% | 4,250 of 10,090 (42.1%) | 3.05× | **+4.20** vs 1.51 |

Verdicts: **H1 FAIL** (3 of 5; ratios 2.97 / 1.71 / 1.36 / 2.09 / 2.86, and CIFAR-100-C / ImageNet-C could not reach 2×
because interior error is already 52% / 67%). **H2 PASS** (5 of 5; +5 to +15 points over margin-matched). **H3 PASS**
(5 of 5; 32–72% fewer boundary points after adaptation). **E1** 3 of 5 above floor, exploratory, one seed.

### Math of each method

Baseline (Ramen, unchanged): $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}}g_j$,
$\theta_i = \theta_0 - \eta\operatorname{sign}\hat g_i$, $s_{ic} = 100\,\tilde z_i^\top w_c$, $\hat y^R_i = \arg\max_c s_{ic}$.

Boundary rule (post hoc, label-free): $s'_{ic} = s_{ic}e^{-\alpha(1-\delta_i)\pi_c(i)}$ with $\pi_c = n_c/n$ (running share
of DLA predictions, +1 prior) and $\delta_i = p_{i\hat y^R_i} - m_{\hat y^R_i}$ (confidence minus the class's running mean);
$b_i = \mathbb 1[\arg\max s'_i \ne \hat y^R_i]$. Config: `alpha` 0.8 (ImageNet-C) / 1.0 (others). Controls: the same number of
smallest-margin images; the same number at random. E1: predict $\hat y'_i = \arg\max s'_i$. Read-outs use $y_i$ (oracle,
description only).

### Why it makes sense or not

- **Boundary flag (descriptive).** *Why it should work:* DLA shrinks over-predicted classes, so a flip marks an image
  that sits between a sink class and a less-predicted one with a small margin. *What happened:* exactly that. Boundary
  points have median margin 0.02–0.34 (interior 0.9–3.1), median $C\pi$ of Ramen's class 1.1–3.3 vs 0.8–1.0 for the
  alternative, and median $\delta$ < 0. Ramen is wrong on 75–93% of them. But they hold only 1.5–11% of Ramen's errors
  (42% on EuroSAT). Most errors are confident, so this flag cannot explain Ramen's failures on large label spaces.
- **H2 (class-frequency term).** Among the same number of uncertain images, being filed under an over-predicted class
  adds 5–15 points of error rate. So the sink structure carries information beyond the margin. As a ranking over all
  images, −margin is still better (AUROC 0.74–0.84 vs 0.51–0.67).
- **H3.** Fewer boundary points after adaptation, consistent with Ramen sharpening its logits (measured in
  `2026-12-10_wrong_alignment`, P1). Margins before vs after were not compared here, so that link is a hypothesis.
- **Broken images.** Enriched 1.4–4.3× on boundary points, but keeping the zero-shot prediction there nets only
  +278 / +142 / −5 / +167 / −110 images (CIFAR-10-C / CIFAR-100-C / ImageNet-C / DomainNet / EuroSAT), all below the
  floors. Fixed images sit there too: the same story as the confidence-gate dead end.
- **E1.** An output prior correction, so it helps where the label marginal is near uniform and the label space is
  small (CIFAR, EuroSAT), and is null on 345 / 1,000 classes. That matches the repo's pc results, so it most likely
  re-finds pc. Untested: whether it adds to pc.

### Verdict per method

| Method | Verdict |
|---|---|
| DLAE boundary flag as an error locator | partial: very precise (75–93% Ramen error) but low recall (1.5–11% of errors except EuroSAT) |
| class-frequency term vs plain margin (H2) | works descriptively (5/5) |
| skip adaptation on boundary points (post hoc) | null (all below floor) |
| E1, DLA on Ramen's output | above floor on CIFAR-10-C / CIFAR-100-C / EuroSAT (one seed), null on ImageNet-C / DomainNet; probably = pc, untested |
