# 2026-12-13 · Why does dino_cm beat Ramen? Active-set purity and gradient alignment

**Question.** `dino_cm` (2026-12-11 / 2026-12-12) beats Ramen by about +4 points on seed 0 on most datasets. Is that
because it **selects better images for the active set** (more weight on the true class's queue, or on entries
whose true label is the query's), or because of **something else**: sharper weights (fewer effective queues), the image's
own entry, pull toward the zero-shot class, or a domain / same-photo match?

**What is the same in both.** Ramen and dino_cm use the *same memory*. Each image is filed under its zero-shot class, the newest
$K$ are kept, and nothing is written from the adapted model. So the cache itself has the same purity under both (logged per
batch as `mem_clean / mem_stored`). The two methods differ only in the **active set**, i.e. which queues they weight and
which $k$ entries they take from each queue, and so in the update they step along.

Nothing in `src/`, `cfg/`, the shared harness or earlier experiment folders is edited. `2026-12-11_dino_push`
(`RamenDinoPushSweep`, `DualKeyMeanCache`), `2026-12-12_dino_push_all` (datasets, `RamenDinoCM`, Ramen caches and the
seed-0 sweep) and `2026-11-18_grad_alignment` (`projection_share`) are imported read-only.

## Already known before this run (offline, from the 12-12 sweep log, seed 0)

The sweep logged per image `true_w` (weight on the true-class queue), `cos_s` = cos(sign ĝ, g_CE) and `cos_u`. Against
Ramen, dino_cm:
- puts far more weight on the true-class queue: ImageNet-C 0.236 vs 0.001, ImageNet-R/A/Sketch 0.35 vs 0.001,
  DomainNet 0.256 vs 0.003, ImageNet-V2 0.615 vs 0.001, CIFAR-100-C 0.075 vs 0.010, EuroSAT 0.211 vs 0.100;
- most of that true-queue weight is on images zero-shot gets right (true queue = zero-shot queue, which also holds the image's own entry),
  e.g. ImageNet-C 0.601 (zero-shot right) vs 0.098 (zero-shot wrong);
- its net gain comes mostly from images zero-shot gets wrong (ImageNet-C: 4,953 fixed / 2,343 broken vs Ramen on 54,534 zero-shot-wrong
  images; 1,696 / 851 on 20,466 zero-shot-right ones);
- among images both zero-shot and Ramen get wrong, its fix rate climbs with its true-queue weight (ImageNet-C quintiles 1.4 → 35.0%,
  DomainNet 0.1 → 28.5%; flat on EuroSAT), but this is correlational;
- yet on zero-shot-wrong images its **mean** cos(sign ĝ, g_CE) is *not* higher than Ramen's (ImageNet-C 0.015 vs 0.022,
  ImageNet-R/A/Sketch −0.015 vs 0.000). Its higher overall cosine is from zero-shot-right images, where the own entry's
  gradient is ≈ the CE gradient. `dino_blend_noself` keeps the accuracy while its cosine on those images collapses
  (ImageNet-V2 0.78 → 0.08). So the global cosine with $g_{CE}$ is not what tracks accuracy.

That leaves open whether the true-queue weight *causes* the gain. This run tests it with arms that change one thing at
a time, on identical memory.

## Pre-registration (written 2026-12-13, before any probe run)

- **Data**: seed 0, mixed stream, batch 100, the six datasets with a 12-12 sweep: ImageNet-V2 (10,000), EuroSAT
  (27,000), ImageNet-C 5K (75,000), ImageNet-R/A/Sketch (88,389), CIFAR-100-C (150,000), DomainNet (596,006). FGVC-Aircraft is
  left out (its sweep log is not there). Single seed: this is a mechanism probe of oracle and ablation arms, not a method claim.
- **Gain** $G$ = acc(`dino_cm`) − acc(`ramen`), domain-averaged, both from this pass.
- **M1, necessary.** `oracle_cm_notrue` keeps < 25% of $G$.
- **M2, sufficient.** `oracle_trueq_flat` recovers ≥ 75% of $G$.
- **M3, not concentration.** `oracle_randq_flat` gains < 25% of $G$.
- **Verdict per dataset**: *true-queue selection* if M1, M2 and M3 all hold; *something else* if `oracle_cm_notrue` keeps
  ≥ 50% of $G$; otherwise *mixed*. Arms whose $G$ is below the dataset's noise floor get no verdict.
- **Descriptive (no threshold)**:
  - queue weighting vs within-queue retrieval: `cm_clipret` and `dino_search` vs `ramen`;
  - the own entry: `cm_noself` vs `dino_cm`;
  - the zero-shot queue: `cm_nozsq` vs `dino_cm`;
  - weight shares and cosine parts, split by zero-shot right / wrong and by fixed / broken vs Ramen, along the stream.
- **Sanity gates** (must be 100.00% before any number is read):
  - the probe's output equals Ramen s0, and so does its `ramen` column;
  - its `dino_cm`, `dino_search` and `ctrl_perm` columns equal the 12-12 sweep's `dino_cm`, `dino_search` and
    `ctrl_perm_dino` columns.
- **Smoke** (200 images per domain; ImageNet-C, EuroSAT, CIFAR-100-C): the same gates. Where no smoke sweep exists, the `dino_cm`
  column must equal the deployed `RamenDinoCM` instead.

## Method

Ramen's notation (`.claude/skills/ramen-experiment/references/ramen.md`). For image $x_i$:
- CLIP feature $z_i$, zero-shot prediction $\hat y_i$, entropy $H_i$, entropy gradient $g_i$;
- DINOv2 CLS feature $u_i$;
- write $(z_i, u_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$;
- $C_i$ = the non-empty queues.

A general active set has queue weights $w_{ic}$ ($\sum_c w_{ic} = 1$) and a within-queue retrieval $\mathcal N^{c,r}_k(i)$,
$r \in \{\text{CLIP}, \text{DINO}\}$:
$$\hat g_i = \sum_{c\in C_i} w_{ic} \sum_{j\in\mathcal N^{c,r}_k(i)} \underbrace{e^{-H_j} e^{-\beta_r d^r_{ij}}}_{a_{ij}} g_j,\qquad
\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i).$$
- **Ramen**: $w_{ic} = 1/|C_i|$, $r$ = CLIP, $d = \lVert z_i - z_j\rVert$, $\beta_r = \beta$.
- **dino_cm**: $w_{ic} = \operatorname{softmax}_c(s^{\text{cm}}_{ic}/3)$, the centred DINOv2 class-mean score of
  `2026-12-12_dino_push_all/README.md`; $r$ = DINO, $d = \lVert u_i - u_j\rVert$, $\beta_r = \beta/2$.

| arm | $w_{ic}$ | retrieval | uses $y_i$ |
|---|---|---|---|
| `ramen` | $1/\lvert C_i\rvert$ | CLIP | no |
| `dino_cm` | $w^{\text{cm}}_{ic}$ | DINO | no |
| `cm_clipret` | $w^{\text{cm}}_{ic}$ | CLIP | no |
| `dino_search` | $1/\lvert C_i\rvert$ | DINO | no |
| `ctrl_perm` | $w^{\text{cm}}_{i\sigma_i(c)}$, $\sigma_i$ a random permutation | DINO | no |
| `cm_noself` | $w^{\text{cm}}_{ic}$ | DINO, own entry hidden ($d_{ii} = \infty$) | no |
| `cm_nozsq` | $w^{\text{cm}}_{ic}\,[c \ne \hat y_i]$, renormalised | DINO | no |
| `oracle_cm_notrue` | $w^{\text{cm}}_{ic}\,[c \ne y_i]$, renormalised | DINO | **ORACLE** |
| `oracle_trueq_flat` | $t_i$ if $c = y_i$, else $(1-t_i)/(\lvert C_i\rvert-1)$, with $t_i = w^{\text{cm}}_{iy_i}$ | DINO | **ORACLE** |
| `oracle_randq_flat` | $t_i$ on a random queue $\rho_i \notin \{y_i, \hat y_i\}$, else $(1-t_i)/(\lvert C_i\rvert-1)$ | DINO | **ORACLE** (control) |

If the true class has no queue yet, the oracle arms fall back to $w^{\text{cm}}$ (`notrue`) or uniform (`flat`).

**Measured, per image (ORACLE: uses true labels, never fed back).** Normalised entry weights
$\tilde\omega_{ij} = w_{ic(j)} a_{ij} / \sum_{j'} w_{ic(j')} a_{ij'}$ over the active set $\mathcal A_i$, for `ramen`, `dino_cm`,
`cm_clipret` and `dino_search`:
- `trueq` $=\sum_{j: c(j)=y_i}\tilde\omega_{ij}$, `zsq` $=\sum_{j: c(j)=\hat y_i}\tilde\omega_{ij}$,
  `self` $=\tilde\omega_{ii}$;
- `same` $=\sum_{j\ne i: y_j=y_i}\tilde\omega_{ij}$ (active-set label purity), split into `same_in_trueq` and
  `same_misfiled`;
- `clean` $=\sum_{j\ne i: y_j=c(j)}\tilde\omega_{ij}$ (correctly filed);
- `twin` = same photo in another corruption (ImageNet-C, CIFAR-100-C only);
- `samedom` = same domain;
- `neff` $= 1/\sum_j\tilde\omega_{ij}^2$.

For every arm:
- $\cos(\hat g_i, g^{CE}_i)$ and $\cos(\operatorname{sign}\hat g_i, g^{CE}_i)$, with
  $g^{CE}_i = \nabla_\theta[-\log p_{iy_i}]|_{\theta_0}$;
- $\log p_{iy_i}$ and $\log p_{i\hat y_i}$ after the step.

For `ramen` and `dino_cm`, the additive parts of $\cos(\hat g_i, g^{CE}_i)$ from the own entry, the same-label entries and the other
entries of the zero-shot queue (`projection_share`). Also $\cos(\hat g^{\text{ramen}}_i, \hat g^{\text{cm}}_i)$, and per batch the memory's purity.

Code: `mech_methods.ActiveSetProbe` (`QueueWeights` builds every arm's $w$). $T = 3$; $k$, $\beta$, $\eta$, $K$ come from each
dataset's `Ramen.yaml`. `ctrl_seed` = 0 (as in the sweep), `randq_seed` = 1.

## Files

| File | Job |
|---|---|
| `mech_configs.py` | datasets (from 12-12), arms, logged groups, pre-registered thresholds |
| `mech_methods.py` | `ActiveSetProbe(RamenDinoPushSweep)`, `QueueWeights`, `StreamMeta` |
| `mech_experiment.py` | `MechExperiment`: local `build_method` + stream-metadata injection, run, sanity gates, accuracy table |
| `run_mech.py` | CLI: `smoke`, `run`, `summary` |
| `after_timing.sh` | waits for 12-12's clean timing pass, then smoke → full runs on both GPUs |
| `mech_analysis.py` | `MechData` (one dataset's log), `MechReport` (overview, sanity, arm table, verdicts, shares, composition, cosine tables / parts, stream, mediation, Δlog p) |
| `mech_plots.py` | one function per figure (arm gains dot plot, composition bars, stream lines, mediation, cosine parts) |
| `interpretation.md` | the notebook's interpretation cell (written after the runs) |
| `make_notebook.py` → `01_dino_cm_mechanism.ipynb` | report notebook (`interpretation.md` holds the interpretation cell) |
| `results/`, `smoke/`, `logs/` | probe caches (`*_cm_mech_probe.pkl`, `_mech.npz`), symlinked Ramen / sweep caches, logs |

## Results

Seed 0. Probe runs:
- Smoke: 06:37–06:42.
- GPU 0: 06:44–09:36. That chain hit an out-of-memory error at start-up because another process, since exited,
  held 17 GB; it was relaunched unchanged, and its log is kept as `logs/run_gpu0_oom.log`.
- GPU 1: 06:42–13:21.

**Sanity gates: 100.00% on every dataset.** The probe output equals Ramen s0. Its `dino_cm`, `dino_search` and
`ctrl_perm` columns equal the 12-12 sweep's columns:
- 10,000 of 10,000 images on ImageNet-V2;
- 27,000 of 27,000 on EuroSAT;
- 75,000 of 75,000 on ImageNet-C;
- 88,389 of 88,389 on ImageNet-R/A/Sketch;
- 150,000 of 150,000 on CIFAR-100-C;
- 596,006 of 596,006 on DomainNet.

Smoke, at n = 200 per domain, passed the same gates. Full tables are in `01_dino_cm_mechanism.ipynb`; the
interpretation is in `interpretation.md`.

### Arms vs Ramen (accuracy points, domain-averaged; share of $G$ in brackets)

| Dataset | Ramen | $G$ = dino_cm − Ramen (floor) | cm_clipret | dino_search | ctrl_perm | cm_noself | cm_nozsq | **oracle_cm_notrue** | **oracle_trueq_flat** | **oracle_randq_flat** | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-V2 | 62.48 | +2.70 (0.52) | +2.61 (97%) | −0.25 | −0.51 | +2.66 (99%) | −2.53 | −9.82 | +6.41 (237%) | −0.19 | true-queue selection |
| EuroSAT | 62.46 | +4.31 (1.65) | +2.14 (50%) | +3.09 (72%) | −1.67 | +4.96 (115%) | −10.21 | −31.41 | +8.16 (189%) | +0.61 (14%) | true-queue selection |
| ImageNet-C 5K | 33.11 | +4.61 (0.54) | +4.19 (91%) | −0.59 | −2.85 | +5.11 (111%) | +3.22 (70%) | −3.95 | +7.78 (169%) | −1.74 | true-queue selection |
| ImageNet-R/A/Sketch | 47.84 | +4.08 (0.54) | +4.35 (107%) | −0.41 | −1.54 | +4.47 (110%) | +1.42 (35%) | −6.53 | +9.08 (223%) | −1.10 | true-queue selection |
| CIFAR-100-C | 46.12 | +5.24 (0.21) | +3.73 (71%) | +0.17 (3%) | −0.52 | +6.06 (116%) | +2.22 (42%) | −8.75 | +8.63 (165%) | −0.30 | true-queue selection |
| DomainNet | 56.79 | +2.16 (0.11) | +1.94 (90%) | −0.02 | −0.63 | +2.28 (105%) | −0.74 | −6.27 | +5.90 (273%) | −0.43 | true-queue selection |

The pre-registered tests hold on all six datasets. M1: `oracle_cm_notrue` keeps less than 25% of $G$; it actually ends below Ramen.
M2: `oracle_trueq_flat` recovers at least 75%. M3: `oracle_randq_flat` gains less than 25%. On zero-shot-wrong images
alone, `oracle_cm_notrue` is also below Ramen everywhere. Its net images vs Ramen are −134, −2,880, −1,401, −935, −5,736 and −8,864, so M1 is
not only the zero-shot-right images losing their own-class queue.

### Cache purity vs active-set purity (zero-shot-wrong images, Ramen → dino_cm)

| Dataset | memory: correctly filed at end (same for both) | active set: same label as query (not own entry) | active set: correctly filed | effective entries $N_{\text{eff}}$ |
|---|---|---|---|---|
| ImageNet-V2 | 6,228 of 10,000 (62.3%) | 0.001 → 0.153 | 0.81 → 0.43 | 552 → 15 |
| EuroSAT | 12,977 of 27,000 (48.1%) | 0.416 → 0.457 | 0.38 → 0.47 | 342 → 273 |
| ImageNet-C 5K | 16,761 of 52,083 (32.2%) | 0.003 → 0.156 | 0.52 → 0.50 | 177 → 53 |
| ImageNet-R/A/Sketch | 27,384 of 58,370 (46.9%) | 0.003 → 0.186 | 0.65 → 0.56 | 395 → 32 |
| CIFAR-100-C | 29,084 of 67,007 (43.4%) | 0.033 → 0.175 | 0.44 → 0.48 | 188 → 72 |
| DomainNet | 63,849 of 103,038 (62.0%) | 0.010 → 0.087 | 0.67 → 0.63 | 1,221 → 230 |

### Gradient alignment (zero-shot-wrong images)

The columns:
- mean, standard deviation and 99th percentile of $\cos(\operatorname{sign}\hat g, g^{CE})$, Ramen → dino_cm;
- accuracy on images where dino_cm puts more than 0.5 of its weight on the true queue, and on images where it puts
  more than 0.5 on the zero-shot queue (Ramen → dino_cm).

| Dataset | mean cos_s | std | p99 | true queue > 0.5: images, acc | zero-shot queue > 0.5: images, acc |
|---|---|---|---|---|---|
| ImageNet-V2 | −0.004 → −0.070 | 0.021 → 0.140 | 0.046 → 0.223 | 510 (13.5%): 19.4 → 60.0% | 1,673 (44.4%): 6.6 → 3.9% |
| EuroSAT | 0.026 → 0.044 | 0.093 → 0.089 | 0.205 → 0.219 | 307 (2.2%): 63.5 → 98.4% | 402 (2.9%): 8.5 → 1.2% |
| ImageNet-C 5K | 0.022 → 0.015 | 0.044 → 0.080 | 0.128 → 0.195 | 5,155 (9.5%): 34.0 → 66.1% | 4,263 (7.8%): 9.8 → 3.7% |
| ImageNet-R/A/Sketch | 0.000 → −0.015 | 0.021 → 0.095 | 0.048 → 0.181 | 5,114 (11.8%): 21.2 → 64.9% | 5,791 (13.3%): 4.3 → 2.9% |
| CIFAR-100-C | 0.025 → 0.029 | 0.073 → 0.090 | 0.165 → 0.203 | 5,143 (5.4%): 49.6 → 84.7% | 2,842 (3.0%): 8.3 → 3.9% |
| DomainNet | −0.005 → −0.010 | 0.044 → 0.058 | 0.085 → 0.111 | 15,432 (5.5%): 21.5 → 74.4% | 17,740 (6.3%): 2.5 → 0.7% |

Along the stream, on zero-shot-wrong ImageNet-C images:
- dino_cm's true-queue weight rises from 0.04 in the first decile to 0.14 in the last;
- its label purity rises from 0.06 to 0.19;
- its gap over Ramen grows from +0.6 to +7.2 points.

On DomainNet the gap is +2.4 points in the first decile and +4.2 by the fifth.

### Why it should help / what actually happened, per arm

- **dino_cm (true-queue selection).** *Should help:* the DINOv2 class-mean score ranks the true class's queue higher than
  CLIP does, so the update averages entries of the right class. *Happened:* confirmed causally. Removing that queue sends dino_cm below Ramen.
  Giving the true queue only its dino_cm weight, with the rest flat, beats dino_cm. The same weight on a random queue is null.
  The memory is identical, so this is selection from the same cache, not a cleaner cache. The active set gains same-label
  weight, not correctly-filed weight. **Verdict: the gain is true-queue selection, on 6 of 6 datasets.**
- **cm_clipret** (dino_cm queue weights, CLIP retrieval in a queue). Keeps 71–107% of $G$, but only 50% on EuroSAT.
  **Queue weighting is the main lever.**
- **dino_search** (uniform queue weights, DINO retrieval). Null on 5 of 6 datasets: −0.59 to +0.17, below the floor or negative.
  It gives +3.09 on EuroSAT (floor 1.65), where 10 classes leave Ramen's own queue weighting less diluted (Ramen's true-queue
  weight there is 0.13, against about 0.001 on ImageNet). **Better neighbours within a queue matter only on EuroSAT.**
- **cm_noself** (own entry hidden). Keeps 98–116% of $G$: above dino_cm on 5 of 6 datasets (+0.12 to +0.83 over it) and −0.04 on ImageNet-V2.
  **The own entry is not the source;** if anything it costs a little on zero-shot-wrong images. This is one seed: it would
  need seeds 1–4 before being called a method.
- **cm_nozsq** (zero-shot queue removed). Roughly doubles the fixes on zero-shot-wrong images. It breaks thousands of
  zero-shot-right ones: net −2.53, −10.21 and −0.74 on ImageNet-V2, EuroSAT and DomainNet. **The zero-shot queue protects correct predictions;** removing it wholesale hurts.
- **ctrl_perm** (dino_cm weights given to random queues). Below Ramen everywhere. **Peaky weights alone hurt.**

**Why the mean cosine misled.** dino_cm's step is concentrated (fewer effective entries, 2–7× wider cosine spread on
ImageNet). It is well aligned when the true queue dominates and anti-aligned when the wrong zero-shot queue dominates.
The anti-aligned images were already lost under Ramen, so they cost little accuracy but drag the mean down.

**Hypothesis, not tested here:** the gain grows as more classes have queues, because Ramen's uniform weighting dilutes
the true queue as $1/|C_i|$ (about 0.001 with 1,000 classes), while the DINOv2 class-mean score does not.
