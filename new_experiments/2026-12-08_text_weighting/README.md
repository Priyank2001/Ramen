# 2026-12-08 · Text-embedding support weights for Ramen: offline screens for ideas 1 and 3

**Question.** CLIP's class text embeddings $t_c$ are frozen and free. Can they weight Ramen's support better than
what Ramen and the zero-shot-weighted active set (`zs_prob`, $T=3$) already use? Two of three proposed ideas are
screened here offline, from cached zero-shot outputs only (no GPU run of Ramen):

- **Idea 1, semantic-neighbourhood weighting.** Weight class queue $c$ by how close its text embedding is to the query's
  predicted class (hard) or to the query's probability-weighted text embedding (soft).
- **Idea 3, text-margin reliability.** Weight a support entry by its top-1 vs top-2 text margin instead of $e^{-H_j}$.

(Idea 2, domain-prompt weighting, needs a GPU oracle first. Not in this folder.)

Nothing in `src/`, `cfg/` or the shared `new_experiments/*.py` is edited. Nothing here runs the model.

## Pre-registered (2026-12-08, written before any number was computed)

The proxies have no noise floor, so these are go/no-go rules for spending a GPU run, not accuracy claims.
Proxies are pooled over images (not domain-averaged), seed 0 stream order.

**Idea 1.** Proxy: $M_{\text{true}}$ = mean, over zero-shot-wrong images, of the normalised class weight
$\pi_{i,y_i}$ that the query puts on the queue of its true class (0 if that queue is still empty).
Concentration: $N_{\text{eff}} = 1/\sum_c \pi_{ic}^2$ (median over all images). Reference: `zs_prob` $T=3$.

- **G1 (soft semantic as a replacement for `zs_prob`).** On ImageNet-C, at the $\tau_s$ whose median $N_{\text{eff}}$
  matches `zs_prob` $T=3$ (log-linear interpolation along the $\tau_s$ sweep, then the nearest grid value $\tau_s^*$):
  $M_{\text{true}}(\text{sem\_soft}) \ge 1.2 \times M_{\text{true}}(T{=}3)$ on zero-shot-wrong images, **and** the mean
  $\pi_{i,y_i}$ on zero-shot-right images falls by at most 5% relative. With $\tau_s^*$ frozen, the same two conditions
  must hold on ImageNet-R/A/Sketch and DomainNet (held-out).
- **G1b (`zs_prob` $T=3$ × soft semantic, as an add-on).** Same rule, for the product family against $T=3$ alone.
- **Prediction for the hard variant (not a test):** `sem_hard` puts less mass on the true queue than $T=3$ at matched
  $N_{\text{eff}}$, because on ImageNet-C the zero-shot class is wrong for 72.7% of images and is often a
  corruption sink.
- Pass → one GPU run per passing family on ImageNet-C seed 0 (accuracy vs floor 0.54). Fail → recorded as a dead end.

**Idea 3.** Scores for "the zero-shot label of entry $j$ is right": $-H_j$ (Ramen), max probability, and the text
margin $m_j = z_j^\top (t_{(1)} - t_{(2)})$.

- **G3.** Pooled AUROC$(m) -$ AUROC$(-H) \ge 0.02$ on ImageNet-C **and** $\ge 0.02$ on at least 8 of the 15
  corruptions. Otherwise idea 3 is a dead end (no GPU run).
- **Prediction (not a test):** the difference is below 0.01. The margin and $H$ come from the same logits, and the
  2026-10 gate experiments found helpful and harmful flips have the same margin profile.

## Files

| File | Job |
|---|---|
| `tw_data.py` | `ZeroShotStream`: cached NoAdapt probabilities aligned to the seed-0 Ramen stream order, labels, text head, first batch each class queue is non-empty; `sanity()` |
| `tw_selectors.py` | Class-queue weight families (`Uniform`, `ZeroShotProb`, `SemanticHard`, `SemanticSoft`, `ProbTimesSoft`) as log-weights |
| `tw_queue_mass.py` | `QueueMassProbe` (idea 1 oracle probe: share on the true-class queue, $N_{\text{eff}}$, rank); `matched()` (G1 rule); `versus_zs_prob_curve()` (descriptive) |
| `tw_reliability.py` | `ReliabilityScreen` (idea 3: AUROC of $-H$, max prob, text margin; retention; rank correlation) |
| `tw_configs.py` | Datasets and roles, sweeps, pre-registered thresholds |
| `run_offline.py` | Runs both screens on all datasets, writes `tables/` and `tables/verdicts.json` |
| `tw_plots.py` | One function per figure |
| `make_notebook.py`, `notebook_text.py` | Write `01_text_weighting_offline.ipynb` (markdown text in `notebook_text.py`) |
| `01_text_weighting_offline.ipynb` | The report (executed) |
| `tables/` | `<ds>_sanity.json`, `<ds>_queue_mass.csv`, `<ds>_auroc.csv`, `<ds>_retention.csv`, `verdicts.json`, `versus_zs_prob_curve.csv` |
| `logs/` | `run_offline.log` |

## How to run

```bash
cd new_experiments/2026-12-08_text_weighting
CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/tta/bin/python run_offline.py          # ~1 min, all five datasets
~/anaconda3/envs/tta/bin/python make_notebook.py
~/anaconda3/envs/tta/bin/jupyter nbconvert --to notebook --execute --inplace 01_text_weighting_offline.ipynb
```
(The `RAMEN` conda env named in older READMEs is not on this machine. `tta` has torch 2.6 / pandas 3.)

Sanity: on every dataset the cached probabilities, re-aligned to the stream, give the cached NoAdapt prediction on
100.0% of images (75,000 / 88,389 / 596,006 / 150,000 / 27,000).

## Math

Baseline (Ramen notation, `.claude/skills/ramen-experiment/references/ramen.md`): $p_i = \operatorname{softmax}(100\,
z_i^\top T)$, $\hat y_i = \arg\max_c p_{ic}$, $H_i$ its entropy, each image written into $\mathcal{M}_{\hat y_i}$ before
retrieval, and with a class weight $w_{ic}$ (RamenActive):
$$\hat g_i = \frac{\sum_{c \in C_i} w_{ic} \sum_{j \in \mathcal{N}_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j}{\sum_{c \in C_i} w_{ic}}.$$
Ramen: $w_{ic}=1$. `zs_prob` $T$: $w_{ic} \propto p_{ic}^{1/T}$ (config `active_set: prob`, `temperature`).

- **Idea 1** changes $w_{ic}$ only. All entries of $\mathcal{M}_c$ have $\hat y_j = c$, so the proposed per-entry weight is
  class-level: hard $w_{ic} = \exp(\tau_s \cos(t_{\hat y_i}, t_c))$; soft $w_{ic} = \exp(\tau_s \cos(\bar t_i, t_c))$
  with $\bar t_i = \sum_{c'} p_{ic'} t_{c'}$; product $p_{ic}^{1/3} \cdot$ soft. ($\tau_s$ = `tau` in `tw_selectors.py`.)
- **Idea 1 probe (oracle, true label $y_i$):** $\pi_{ic} = w_{ic}/\sum_{c' \in C_i} w_{ic'}$,
  $M_{\text{true}} = \operatorname{mean}_{\hat y_i \ne y_i} \pi_{i,y_i}$, $N_{\text{eff}} = 1/\sum_c \pi_{ic}^2$.
- **Idea 3** would replace $e^{-H_j}$ by $\sigma(\tau_m(m_j - \delta))$, $m_j = z_j^\top(t_{(1)} - t_{(2)}) =
  (\log p_{j(1)} - \log p_{j(2)})/100$. It is monotone in $m_j$, so its ranking quality is the AUROC of $m_j$ for
  $\hat y_j = y_j$ (oracle measurement), compared with $-H_j$ and $p_{j(1)}$.

## Results (seed-0 stream order; pooled over images)

**Idea 1, G1 / G1b (pre-registered): FAIL.** $\tau_s^* = 10$ (soft), $1$ (product), chosen on ImageNet-C.

| Dataset | zero-shot wrong | $M_{\text{true}}$ `zs_prob` T=3 ($N_{\text{eff}}$) | soft τ=10 ($N_{\text{eff}}$), ratio | product τ=1 ($N_{\text{eff}}$), ratio |
|---|---|---|---|---|
| ImageNet-C 5K | 54,532 of 75,000 (72.7%) | 0.0069 (485) | 0.0032 (661), **0.46** | 0.0078 (435), **1.13** |
| ImageNet-R/A/Sketch | 43,447 of 88,389 (49.2%) | 0.0169 (198) | 0.0055 (572), **0.33** | 0.0194 (150), **1.15** |
| DomainNet | 281,161 of 596,006 (47.2%) | 0.0130 (143) | 0.0046 (294), **0.35** | 0.0138 (128), **1.06** |

Descriptive (after the fact): every grid point against the `zs_prob` curve at exactly its own $N_{\text{eff}}$. The
best ratio over all τ is ≤ 1.007 on all five datasets (soft ≤ 0.996, hard ≤ 0.974, product ≤ 1.007 on CIFAR-100-C).
The product family's 1.13 above comes from being more concentrated, not from better ranking (0.998 at equal $N_{\text{eff}}$).

Ranking (temperature-free), zero-shot-wrong images, true class in the top 10:

| Dataset | by $p_i$ | soft text neighbourhood | hard text neighbourhood |
|---|---|---|---|
| ImageNet-C 5K | 22,547 of 54,532 (41.3%) | 14,303 (26.2%) | 11,965 (21.9%) |
| ImageNet-R/A/Sketch | 29,158 of 43,447 (67.1%) | 21,837 (50.3%) | 16,703 (38.4%) |
| DomainNet | 130,741 of 281,161 (46.5%) | 79,752 (28.4%) | 66,231 (23.6%) |
| CIFAR-100-C | 52,505 of 94,356 (55.6%) | 33,662 (35.7%) | 32,728 (34.7%) |

**Idea 3, G3 (pre-registered): FAIL.** AUROC for "zero-shot label is right":

| Dataset | $-H$ (Ramen) | max prob | text margin | margin − entropy |
|---|---|---|---|---|
| ImageNet-C 5K | 0.818 | 0.834 | 0.761 | **−0.057** (0 of 15 corruptions ≥ +0.02; 14 of 15 < 0) |
| ImageNet-R/A/Sketch | 0.798 | 0.820 | 0.784 | −0.014 |
| DomainNet | 0.890 | 0.893 | 0.850 | −0.040 |
| CIFAR-100-C | 0.798 | 0.826 | 0.793 | −0.005 |
| EuroSAT | 0.820 | 0.817 | 0.753 | −0.068 |

## Why it makes sense or not

- **Idea 1, why it should help:** weight the queues of classes semantically close to the query's, where confusions
  happen, so the true-class queue (the only one with mostly correctly labelled entries for that query) gets more weight
  than under Ramen's 1/|C|.
  **What happened:** at equal concentration it puts *less* weight on the true-class queue than `zs_prob` on every
  dataset. Text-text similarity throws away the image's own evidence ($p_i$) and replaces it with the taxonomy around
  the predicted class. When the prediction is wrong (72.7% on ImageNet-C, often a corruption sink), that neighbourhood
  usually does not contain the true class: top-10 hit rate 26% (soft) / 22% (hard) vs 41% for $p_i$. The hard variant
  also piles weight onto the wrong own queue (the "self-gradient dominates" dead end). The product with $T=3$ is
  indistinguishable from a slightly lower $T$.
  **Untested:** entry-level effects (which entry is retrieved, purity); accuracy itself.
- **Idea 3, why it should help:** entropy is miscalibrated under severe corruption, and the margin might separate
  confident-wrong entries better.
  **What happened:** the margin is a *worse* ranking than entropy on all five datasets. It is computed from the same
  logits, so it cannot fix the calibration failure, and it ignores the mass outside the top 2 that $H$ and the max
  probability see. It is slightly better only among the 5% most trusted entries (387 vs 412 wrong of 3,750 on
  ImageNet-C) and worse from 10% on.
  The max probability beats entropy on 4 of 5 datasets (ImageNet-C +0.016). This is descriptive. Earlier gate
  experiments found that better purity does not buy accuracy.

## Verdicts

- Idea 1, soft semantic weighting: **dead end** (G1 fail; ≤ 0.996 of `zs_prob` at equal $N_{\text{eff}}$). No GPU run.
- Idea 1, hard semantic weighting: **dead end** (≤ 0.974; as predicted).
- Idea 1, `zs_prob` T=3 × soft semantic: **null** (G1b fail; ≈ `zs_prob` with a lower T). No GPU run.
- Idea 3, text-margin reliability: **dead end** (G3 fail; worse than entropy everywhere). No GPU run.
- Idea 2 (domain prompts) remains: next step is its true-domain oracle (one GPU run, ImageNet-C seed 0).
