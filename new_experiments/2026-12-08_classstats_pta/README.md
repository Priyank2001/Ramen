# 2026-12-08 · ClassStats-RAMEN-PTA: per-class running statistics instead of Ramen's FIFO queues

**Question.** Ramen stores raw $(z_j, g_j)$ entries in one FIFO queue per class. Can a much smaller state, a running
mean/variance of each class's features and a running first/second moment of its normalised entropy gradients
(PTA-style prototypes), drive the push vector and a blended text-visual classifier well enough to beat Ramen?

**Hypothesis (pre-registered, 2026-12-08 21:55, before any full-run result).** ClassStats-RAMEN-PTA with the
configuration selected on CIFAR-10-C seed 0 beats Ramen by more than the noise floor on the held-out datasets
EuroSAT (floor 1.51) and ImageNet-C 5K (floor 0.54), seed 0.

**Selection rule (pre-registered, same time).** Candidates = every label-free, spec-faithful arm
(`mah_*` / `gll_*`, plain push step, any $\beta$, $\gamma$, $M$, Fisher on/off, plus the classifier-only `cls_*` arms).
Excluded = `*_sign` (diagnostic), `perm_*` (control), `oracle_*` (ORACLE). The registered arm is the candidate with the
highest domain-averaged CIFAR-10-C seed-0 accuracy. It is then read, unchanged, on EuroSAT and ImageNet-C (whose runs
are made with `--quiet`, so their numbers are not looked at before this choice). The best `*_sign` arm on CIFAR-10-C is
registered the same way, as a diagnostic. Verdict per held-out dataset: registered − Ramen > floor = works;
within ±floor = null; < −floor = hurts. Seeds 1–4 only if the registered arm works on a held-out dataset.

The spec was received truncated (it stops at step 5). The statistics update rule, the datasets and the hyperparameter
protocol were chosen with the user on 2026-12-08: hard update of the zero-shot class with weight $e^{-H_i}$, after
predicting; CIFAR-10-C (tuning) + EuroSAT + ImageNet-C (held-out); ablation arms, tuned on CIFAR-10-C only.

## Files

| File | Job |
|---|---|
| `cs_stats.py` | `ClassStatistics`: per-class, per-sub-prototype $(\mu, \sigma^2, \bar g, v)$; routing, Mahalanobis, log-det, gradient moments, blended classifier, Fisher ratio, causal update |
| `cs_push.py` | Class weightings $\alpha_{ic}$ (`MahalanobisWeighting` = spec, `GaussianLogLikWeighting`, `PermutedWeighting` = matched random control, `OracleTrueClassWeighting` = ORACLE), `preconditioned_push`, `FisherScaler` |
| `cs_methods.py` | `ClassStatsRamenPTA` (the method, no Ramen queues) and `RamenClassStatsSweep` (Ramen unchanged + every ClassStats arm in one pass, ORACLE alignment logs) |
| `cs_registry.py` | Local method lookup; both methods start from `cfg/<dataset>/Ramen.yaml` (lr, templates) |
| `cs_configs.py` | `DATASETS` (model, `num_workers`, floor, where this server's baselines are), `STATS`, push `GROUPS`, `GAMMAS`, `CLS_SUBS` |
| `cs_experiment.py` | `ClassStatsExperiment`: baselines, sweep, standalone runs, `sanity_check`, `standalone_check`, `table`, `scale_table`, `per_domain` |
| `run_classstats.py` | CLI: `--smoke` (200 images per domain), `--standalone ARM ...`, `--quiet` (held-out: sanity checks only) |
| `cs_plots.py` | Notebook figures: gain vs floor, accuracy vs $\gamma$, $\alpha$ on the true class vs chance |
| `make_notebook.py`, `notebook_text.py` | Write `01_classstats_pta.ipynb` (structure / interpretation text) |
| `01_classstats_pta.ipynb` | Executed notebook, all three datasets, seed 0 |
| `gpu_queue.sh` | waits until a shared GPU is free, then runs a chain of commands |
| `test_cs_stats.py` | CPU unit tests of `cs_stats` / `cs_push` against brute-force formulas |
| `logs/`, `smoke/`, `results/` | run logs; smoke caches; full-run caches (`<ds>_..._s0_cs_pta_sweep.pkl` + `_cs.npz`) |

## How to run (A5000 server)

```bash
cd new_experiments/2026-12-08_classstats_pta
export HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen
PY=/home/liyana/anaconda3/envs/tta/bin/python
CUDA_VISIBLE_DEVICES= $PY test_cs_stats.py
CUDA_VISIBLE_DEVICES=0 $PY run_classstats.py CIFAR10C 0 --smoke --standalone mah_b0.01_M3_g0.3 mah_b0.01_M1_sign_g0
setsid nohup bash gpu_queue.sh 1 "$PY run_classstats.py CIFAR10C 0 > logs/CIFAR10C_s0.log 2>&1" > logs/queue_gpu1.log 2>&1 < /dev/null &
setsid nohup bash gpu_queue.sh 0 "$PY run_classstats.py EuroSAT 0 --quiet > logs/EuroSAT_s0.log 2>&1" \
    "$PY run_classstats.py ImageNetC5K 0 --quiet > logs/ImageNetC5K_s0.log 2>&1" > logs/queue_gpu0.log 2>&1 < /dev/null &
```

Baselines come from this server (results here are not bitwise comparable with the October 3090 cache): CIFAR-10-C from
`2026-12-08_cifar10c_ramen/results`, ImageNet-C from `2026-12-08_domain_oracle/results` (`num_workers` 16), EuroSAT
run here into `results/`.

## Math

**Ramen baseline** (`references/ramen.md` notation). $\theta_0$ = norm-layer affine parameters, $w_c$ = text embedding.
$z_i = f_{\theta_0}(x_i)/\lVert\cdot\rVert$, $p_i = \operatorname{softmax}(100\,z_i^\top W)$, $\hat y_i = \arg\max_c p_{ic}$,
$H_i = -\sum_c p_{ic}\log p_{ic}$, $g_i = \nabla_\theta H_i|_{\theta_0}$. Write $(z_i, g_i, H_i)$ into queue $\mathcal M_{\hat y_i}$,
retrieve $k$ nearest per non-empty queue, $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}} g_j$,
$\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$, predict with $\tilde z_i = f_{\theta_i}(x_i)$, reset.

**ClassStats-RAMEN-PTA** replaces the queues and the retrieval. State per class $c$ and sub-prototype $m \le M$:
$\mu_{cm}$ (init $w_c$), $\sigma^2_{cm}$ (init $\mathbf 1$), $\bar g_{cm}$ (init $0$), $v_{cm}$ (init $\epsilon = 10^{-6}$),
weight count $n_{cm}$ (init 0). With $\hat g_i = g_i/(\lVert g_i\rVert + \epsilon)$:

1. Route: $m^*(c) = \arg\max_m z_i^\top\mu_{cm}$ (nearest, unit vectors).
2. Score: $d_{ic} = \sum_h (z_{ih} - \mu_{c m^* h})^2/(\sigma^2_{c m^* h} + \epsilon)$;
   `mah` (spec): $\alpha_{ic} = \operatorname{softmax}_c(-\beta d_{ic})$;
   `gll` (added): $\alpha_{ic} = \operatorname{softmax}_c\big(-\tfrac{\beta}{2}(d_{ic} + \sum_h\log(\sigma^2_{c m^* h}+\epsilon))\big)$.
3. Push: $m_i = \sum_c \alpha_{ic}\bar g_{c m^*}$, $V_i = \sum_c \alpha_{ic} v_{c m^*}$,
   $g^{\text{push}}_i = m_i/(\sqrt{V_i} + \epsilon)$. Since $v - \bar g^2 \ge 0$ is preserved by the update,
   $|g^{\text{push}}_{ih}| \le 1$ for every coordinate (Jensen).
   Fisher (optional): $r_h = \operatorname{Var}_c(\mu_{ch})/(\overline{\sigma^2_{\cdot h}} + \epsilon)$ over updated prototypes;
   $s = |P|\operatorname{softmax}(r)$, rescaled to mean 1, multiplies the `ln_post` weight and bias slices of $g^{\text{push}}$
   ($P$ = CLIP's width$\times D$ projection; this mapping from $D$ to the LayerNorm width is our reading of the spec).
4. Step and predict: $\theta_i = \theta_0 - \eta\, g^{\text{push}}_i$, $z'_i = f_{\theta_i}(x_i)/\lVert\cdot\rVert$,
   $\text{logits}_{ic} = 100\, z_i'^\top \operatorname{normalise}\big((1-\gamma) w_c + \gamma\mu_{c m^*}\big)$, reset $\theta_i \leftarrow \theta_0$.
5. Update (after predicting, stream order) class $c = \hat y_i$ (zero-shot) and sub-prototype $m$ (M = 1: 0; M > 1: the
   first unused one, else the nearest): $w = e^{-H_i}$, $n \mathrel{+}= w$,
   $\lambda = w/\min(n_0 + n, N_{\max})$, $\delta = z_i - \mu$,
   $\mu \leftarrow \operatorname{normalise}(\mu + \lambda\delta)$, $\sigma^2 \leftarrow (1-\lambda)(\sigma^2 + \lambda\delta^2)$,
   $\bar g \leftarrow \bar g + \lambda(\hat g_i - \bar g)$, $v \leftarrow v + \lambda(\hat g_i^2 - v)$.

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $M$ | sub-prototypes per class | `ClassStatistics.M` | `n_sub` | 1, 3 |
| $\beta$ | score temperature | `MahalanobisWeighting.beta` | `beta` | 0.001, 0.01, 0.1, 1 |
| $\gamma$ | visual share of the classifier prototype | `blended_cosine(gamma)` | `gamma` | 0, 0.1, 0.3, 0.5, 1 |
| $\eta$ | step size | `NormParams.step` | `eta` | 0.01 (Ramen's lr); 0 for `cls_*` |
| $n_0$ | pseudo-weight of the initial values | `prior_count` | `prior_count` | 1 |
| $N_{\max}$ | cap on the effective count (EMA momentum $1 - 1/N_{\max}$) | `max_count` | `max_count` | 100 |
| $\epsilon$ | numerical floor | `eps` | `eps` | $10^{-6}$ |

**Arms** (`<group>_g<gamma>`; one adapted forward pass per group, every $\gamma$ read from it):
`mah_b<β>_M1` (spec), `gll_b<β>_M1` (log-det added), `mah_b0.01_M3` (seeded sub-prototypes), `mah_b0.01_M1_fisher`,
`perm_mah_b0.01_M1` (**matched random control**: each row's $\alpha$ shuffled across classes, same $N_{\text{eff}}$),
`oracle_M1` (**ORACLE**: $\alpha = $ one-hot of the true label), `cls_M<M>` ($\eta = 0$: classifier only; `cls_M1_g0` = zero-shot),
and the **diagnostic** `*_sign` groups, $\theta_i = \theta_0 - \eta\operatorname{sign}(g^{\text{push}}_i)$ (not the spec; separates
step size from direction).

Deviations from the spec, and why:
- **Sub-prototype seeding ($M > 1$).** As written, every sub-prototype starts at $w_c$, ties go to $m = 0$, and once
  $m = 0$ has moved towards the image features it stays the nearest, so $M = 3$ is identical to $M = 1$
  (smoke: 3,000 of 3,000 updates went to $m = 0$). The first $M$ samples filed under a class now each claim a sub-prototype.
- **`gll` weighting (added, the spec's `mah` is kept).** With $\sigma^2$ initialised to 1, a class with few updates has
  a small $d$ and attracts weight; the Gaussian log-likelihood's log-det term penalises that.
- **`*_sign` arms (diagnostic).** $|g^{\text{push}}| \le 1$ per coordinate and averaged 0.13 in the smoke run, so the
  spec's step is about 8x smaller than Ramen's SignSGD step.

## Sanity checks

- `test_cs_stats.py`: routing, Mahalanobis, log-det, moments, blended classifier against brute force; $|g^{\text{push}}| \le 1$;
  update values; permutation keeps each row's weights; seeding; Fisher touches only `ln_post`. All pass.
- Full runs (seed 0): sweep's returned predictions == this server's Ramen on **150,000 of 150,000** (CIFAR-10-C),
  **27,000 of 27,000** (EuroSAT), **75,000 of 75,000** (ImageNet-C), all 100.00%.
- CIFAR-10-C smoke (3,000 images; capacity capped at 3,000, which no queue can exceed on this subset):
  sweep's returned predictions == Ramen on **3,000 of 3,000 (100.00%)**; standalone `ClassStatsRamenPTA` == its sweep arm
  on **3,000 of 3,000** for `mah_b0.01_M1_g0.3`, `mah_b0.01_M3_g0.3` and `mah_b0.01_M1_sign_g0`.
  Not asserted: the zero-shot pass inside Ramen == the NoAdapt run on 2,993 of 3,000 (fp16 numerics, as on this server
  before); `cls_M1_g0` (fp32 cosine) == NoAdapt on 2,990 of 3,000, all 10 differences at NoAdapt confidence < 0.49.

## Smoke screen (CIFAR-10-C, 3,000 images, seed 0; not a result, the statistics are immature)

Ramen 68.13%, NoAdapt 58.73%. Best spec arm `mah_b0.1_M1_g0` 62.37% (−5.77); `perm_mah_b0.01_M1_g0` 62.20% (control);
best diagnostic `gll_b0.01_M1_sign_g0` 65.37% (−2.77); ORACLE `oracle_M1_g0` 85.67% (+17.53), `oracle_M1_sign_g0` 93.37% (+25.23).
Label-free $\alpha$ is near-uniform for $\beta \le 0.1$ ($N_{\text{eff}}$ 8.4–10.0 of 10) and, when sharp, picks the zero-shot
class: mean $\alpha$ on the true class of zero-shot-wrong images 0.08–0.12 (chance 0.10). $\gamma > 0$ lowers accuracy in every group.

## Registered configuration (2026-12-08 22:52, from CIFAR-10-C seed 0, before reading EuroSAT / ImageNet-C)

- Registered arm: **`mah_b0.001_M1_g0`** (spec Mahalanobis weighting, $\beta = 0.001$, $M = 1$, no Fisher, $\gamma = 0$,
  $\eta = 0.01$): 64.50% on CIFAR-10-C, Ramen 72.56%.
- Registered diagnostic: **`gll_b0.01_M1_sign_g0`**: 66.48%.

## Results

Seed 0, domain-averaged accuracy. Ramen and NoAdapt from this server. Full tables: notebook Section 5.

| Arm | CIFAR-10-C (floor 0.31) | EuroSAT (floor 1.51) | ImageNet-C (floor 0.54) |
|---|---:|---:|---:|
| NoAdapt | 61.32 | 48.05 | 27.30 |
| Ramen | 72.56 | 62.46 | 33.11 |
| **registered `mah_b0.001_M1_g0`** | 64.50 (−8.06, −12,085 img) | 56.83 (**−5.63**, −1,521 img) | 27.85 (**−5.26**, −3,944 img) |
| diagnostic `gll_b0.01_M1_sign_g0` | 66.48 (−6.07) | 47.78 (−14.68) | 29.90 (−3.21) |
| `mah_b0.01_M1_sign_g0` (diagnostic) | 65.49 (−7.07) | 62.58 (+0.12) | 30.28 (−2.83) |
| control `perm_mah_b0.01_M1_g0` | 63.89 (−8.67) | 55.57 (−6.89) | 27.86 (−5.25) |
| control `perm_mah_b0.01_M1_sign_g0` | 61.68 (−10.88) | 61.57 (−0.89) | 30.28 (−2.83) |
| `mah_b0.01_M3_g0` / `mah_b0.01_M1_fisher_g0` | 64.35 / 64.35 | 57.47 / 57.49 | 27.85 / 27.86 |
| classifier only `cls_M1_g1` ($\eta=0$, $\gamma=1$) | 55.44 | 61.04 | 14.39 |
| ORACLE `oracle_M1_g0` | 88.03 (+15.47) | 86.04 (+23.58) | 42.66 (+9.55) |
| ORACLE `oracle_M1_sign_g0` | 95.94 (+23.38) | 90.59 (+28.13) | 57.13 (+24.02) |
| post hoc best label-free | 66.48 (`gll_b0.01_M1_sign_g0`) | 66.90 (`gll_b0.001_M1_g0.5`, +4.44) | 30.38 (`mah_b1_M1_sign_g0`, −2.73) |

**Verdict on the hypothesis: rejected.** The registered arm hurts on both held-out datasets, by 3.7× (EuroSAT) and 9.7×
(ImageNet-C) the floor. Seeds 1–4 are not run (pre-registered condition not met).

## Why it does or doesn't work, per method

- **Spec weighting `mah` (registered, −8.06 / −5.63 / −5.26: hurts).** *Why it should help:* each class's statistics
  summarise all of its history, and a Mahalanobis score with learned per-dimension variance should find the right class better
  than Euclidean kNN. *What happened:* the weighting does not find the true class. Mean $\alpha$ on the true class of
  zero-shot-wrong images is at chance (CIFAR-10-C 0.106 vs 0.10, ImageNet-C 0.001 vs 0.001). When $\beta$ is sharp it
  re-selects the zero-shot class (mean $\alpha$ on it 0.41–0.62 on CIFAR-10-C), because the statistics are filed under the
  zero-shot label. On ImageNet-C the variance stays near its initial value 1 (about 75 images per class, weighted by
  $e^{-H}$, against a prior pseudo-count of 1), so $d \approx$ squared Euclidean distance (median 1.7, between-class
  spread 1.2), $\alpha$ is uniform ($N_{\text{eff}} \approx 1{,}000$), and the arm equals its permuted control to within 0.01.
- **Preconditioned push magnitude.** $|g^{\text{push}}_h| \le 1$ by construction and averages 0.05–0.18, against 1
  for Ramen's SignSGD. With the same direction, a sign step gains 1.1–2.4 points on CIFAR-10-C / ImageNet-C. That is
  part of the gap, not all of it: the best sign arm is still −6.07 / −2.73.
- **`gll` (added, log-det).** It sharpens $\alpha$ as intended ($N_{\text{eff}}$ 6.7 on CIFAR-10-C at $\beta = 0.01$, 1.0–1.1 at
  $\beta \ge 0.1$), but towards the zero-shot class, not the true one. On EuroSAT with a sign step this is −14.68.
- **Class-mean gradients vs Ramen's local retrieval (hypothesis).** With near-uniform weights and a sign step, a class-mean push
  (`perm_mah_b0.01_M1_sign_g0`) is −10.88 / −0.89 / −2.83 against Ramen, which also averages over classes with equal weight,
  but of the $k$ nearest stored gradients. The likely cost is averaging away the neighbourhood-specific (per-corruption)
  gradient. The logs do not isolate this.
- **Blended classifier $\gamma$.** It hurts where zero-shot is decent: classifier-only $\gamma = 1$ is −5.92 (CIFAR-10-C)
  and −12.91 (ImageNet-C) against zero-shot. Visual means filed by the zero-shot label probably inherit its sinks
  (hypothesis). It helps on EuroSAT, where zero-shot text is weak: $\gamma = 0.3$–0.5 is +3.6 to +4.4 over Ramen, **post hoc**,
  matching the class-mean classifier result of `2026-12-07_class_mean_push` (+13.00 over zero-shot there).
- **$M = 3$ sub-prototypes (null).** Even with seeding, every class ends with one active sub-prototype (0 of 10 / 10 / 1,000
  classes have two with more than 10 updates). The seeds are single images whose variance is still near 1, and the matured
  prototype wins every routing. Within 0.01 of $M = 1$.
- **Fisher scaling (null).** Rescaling only the `ln_post` slice (1,536 of 39,936 coordinates) changes accuracy by ≤ 0.02.
- **ORACLE (upper bound).** The statistics of the true class are a very good push: +24.02 on ImageNet-C with a sign step,
  above the 2026-12-07 queue ORACLE `oracle_true_q` (+14.17 on the October cache). The information is in the per-class
  gradient moments. The method fails at reading the right class without labels.

**One-line verdicts.** `mah` (spec, registered): hurts. `gll`: hurts. Sign step: hurts less (diagnostic). $M = 3$: null vs
$M = 1$. Fisher: null. $\gamma > 0$: hurts on CIFAR-10-C / ImageNet-C, post hoc gain on EuroSAT only. ORACLE: +9.5 to +28.

**Not tested.** A data-scaled variance prior (instead of $\sigma^2 = 1$) or smaller $n_0$; soft (α-weighted) updates; seeds 1–4.
Given Section 6a, sharper weighting still lands on the zero-shot class, so these are unlikely to close a 5-point gap.
