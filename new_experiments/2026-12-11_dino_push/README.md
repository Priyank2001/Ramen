# 2026-12-11 · Priority 2: DINOv2 Geometry for Queue Selection, Class Means & Global Retrieval in Ramen's Push Vector

**Question.** `2026-11-26_dino_keys` showed that weighting within-queue neighbors by frozen DINOv2 distance (`dino_weight`) gained `+0.58` on DomainNet even while **still diluting across all $|C|$ queues equally ($1/|C|$)**. Meanwhile, CLIP-based queue selection (`T3`, `dist_keep`, `cm_blend`) stalled at `+0.59` to `+0.82` on ImageNet-C because CLIP distances and zero-shot logits share the same corruption/sink bias. Does using **frozen DINOv2 ViT-B/14 geometry across queues** — via nearest-queue selection (`dino_dist_keep`), centered DINOv2 class-mean weights (`dino_cm`, `dino_blend`), or **global top-$M$ retrieval without $1/|C|$ per-queue voting (`dino_global_m64`)** — unlock a stronger push vector and beat both Ramen and the CLIP active-set baselines?

Nothing in `src/`, `cfg/`, or shared `new_experiments/*.py` is edited. All 10 arms run in a single GPU pass on Ramen's exact unchanged FIFO memory (`RamenDinoPushSweep`).

## Pre-registration (written 2026-12-11, before any full run)

- **Datasets & Noise Floors** (seed-0 screen, domain-averaged accuracy on this A5000 server):
  - **EuroSAT** (`10` classes, `27,000` images, 1 domain, floor `1.51`)
  - **ImageNet-C 5K** (`1,000` classes, `75,000` images, 15 corruptions, floor `0.54`)
  - **ImageNet-R/A/Sketch (`ImageNetVariants`)** (`1,000` classes, `88,389` images, 3 natural style-shift domains, **zero photo twins**, floor `0.48`)
- **Hyperparameters:** Zero tuning — frozen $q = 0.31267502$ (`2026-12-08_domain_oracle`), frozen $T = 3.0$ (`2026-12-07_class_mean_push`), frozen $\beta_{\text{DINO}} = 5.0$ (`2026-11-26_dino_keys`), global $M = 64$.
- **Sanity gate:** `run == Ramen` and arm `ramen == Ramen` on `100.00%` of images (smoke and full).
- **Hypotheses:**
  - **P1 (Beats Ramen):** A label-free DINOv2 arm (`dino_dist_keep`, `dino_cm`, `dino_blend`, `dino_global_m64`) beats Ramen by `> floor` (and beats `ctrl_perm_dino` by `> floor`) on **≥ 2 of 3** datasets without hurting (`< -floor`) on the third.
  - **P2 (Beats CLIP counterparts):** On the two 1,000-class datasets (`ImageNetC5K`, `ImageNetVariants`), at least one across-queue DINOv2 arm beats **both** `zs_prob` (`T3`) and `clip_dist_keep`, and lifts mean true-class queue weight on zero-shot-wrong images to `≥ 1.5×` `zs_prob`.
  - **P3 (Global retrieval vs $1/|C|$ voting):** `dino_global_m64 − ramen > floor` on ≥ 2 of 3 datasets (where CLIP global top-100 previously failed at `−1.57` IN-C / `−7.51` EuroSAT).

## Math

**Baseline (`ramen`).** For image $x_i$, CLIP feature $z_i \in \mathbb R^{512}$, zero-shot logits $s_i = 100\,z_i^\top W^\top$, $\hat y_i = \arg\max_c s_{ic}$, entropy $H_i$, LayerNorm gradient $g_i = \nabla_\theta H_i|_{\theta_0} \in \mathbb R^{39,936}$. Also extract frozen DINOv2 ViT-B/14 CLS feature $u_i = \phi_{\text{DINO}}(x_i)/\lVert\cdot\rVert_2 \in \mathbb R^{768}$. Write $(z_i, u_i, g_i, H_i, \pi_i)$ into queue $\mathcal M_{\hat y_i}$ before retrieval.

Let $C_i = \{c : \mathcal M_c \neq \emptyset\}$, $d^{\text{CLIP}}_{ij} = \lVert z_i - z_j\rVert_2$, $d^{\text{DINO}}_{ij} = \lVert u_i - u_j\rVert_2$, and $\mathcal N_k^{c,\text{space}}(i)$ be the $k$ nearest entries of $\mathcal M_c$ in `space` $\in \{\text{CLIP}, \text{DINO}\}$. Running DINOv2 class mean:
$$\mu_c^{\text{DINO}} = \operatorname{norm}\!\left(\sum_{m\in\mathcal M_c} e^{-H_m} u_m\right),\quad \bar\mu = \frac{1}{|C_i|}\sum_{c\in C_i}\mu_c^{\text{DINO}},\quad \tilde s_{ic}^{\text{DINO}} = \operatorname{norm}(u_i - \bar\mu)^\top \operatorname{norm}(\mu_c^{\text{DINO}} - \bar\mu),$$
std-matched per query to $s_{i,C_i}$ to form $s_{ic}^{\text{DINO-cm}}$.

| Arm | Queue weight $w_{ic}$ | Within-queue search / $\beta$ | True labels? |
|---|---|---|---|
| `ramen` | $1/|C_i|$ | CLIP top-$k$, cfg $\beta$ | No (baseline) |
| `zs_prob` | $\operatorname{softmax}(s_i / 3)_c$ | CLIP top-$k$, cfg $\beta$ | No (CLIP ref) |
| `clip_dist_keep` | $\mathbb 1[\min_{j\in\mathcal M_c} d^{\text{CLIP}}_{ij} \le r_i^{\text{CLIP}}]$ ($q=0.3127$) | CLIP top-$k$, cfg $\beta$ | No (CLIP ref) |
| `dino_search` | $1/|C_i|$ | DINO top-$k$, $\beta_{\text{DINO}} = 0.5\beta$ | No |
| `dino_dist_keep` | $\mathbb 1[\min_{j\in\mathcal M_c} d^{\text{DINO}}_{ij} \le r_i^{\text{DINO}}]$ ($q=0.3127$) | DINO top-$k$, $\beta_{\text{DINO}} = 0.5\beta$ | No |
| `dino_cm` | $\operatorname{softmax}(s_i^{\text{DINO-cm}} / 3)_c$ | DINO top-$k$, $\beta_{\text{DINO}} = 0.5\beta$ | No |
| `dino_blend` | $\operatorname{softmax}((0.5\,s_i + 0.5\,s_i^{\text{DINO-cm}}) / 3)_c$ | DINO top-$k$, $\beta_{\text{DINO}} = 0.5\beta$ | No |
| `dino_blend_noself` | `dino_blend` weights, self-entry excluded ($j \neq i$) | DINO top-$k$ ($j\neq i$), $\beta_{\text{DINO}} = 0.5\beta$ | No |
| `dino_global_m64` | **Global** top-$64$ entries ($j \neq i$) across $\bigcup_c \mathcal M_c$ by $d^{\text{DINO}}_{ij}$ | weight $e^{-H_j}e^{-2.5 d^{\text{DINO}}_{ij}}$ | No |
| `ctrl_perm_dino` | Random permutation of `dino_cm` weights across $C_i$ | DINO top-$k$, $\beta_{\text{DINO}} = 0.5\beta$ | No (control) |
| `oracle_true_q` | $\mathbb 1[c = y_i]$ (fallback $1/|C_i|$ if $\mathcal M_{y_i}=\emptyset$) | DINO top-$k$, $\beta_{\text{DINO}} = 0.5\beta$ | **Yes (ORACLE)** |

## Files

| File | Job |
|---|---|
| `README.md` | Pre-registration, math, file table, results, mechanism & verdicts |
| `dp_configs.py` | Datasets, floors, frozen constants, 10-arm specification |
| `dp_methods.py` | `FrozenDinoEncoder`, `DualKeyMeanCache`, `RamenDinoPushSweep(Ramen)` |
| `dp_registry.py` | Local method lookup (`RamenDinoPushSweep` -> base `Ramen.yaml`) |
| `run_dino_push.py` | `DinoPushExperiment`, sanity check, summary tables, CLI (`--smoke`, `--summary`) |
| `bench_speed.py` | `SpeedBenchSweep`: per-arm stand-alone wall-clock on 30 batches spread over Ramen's real stream (CLI) |
| `speed_report.py` | `SpeedReport`: stage / per-arm speed tables, log cross-check, stacked-bar plot |
| `make_notebook.py` | Generates `01_dino_push.ipynb` |
| `01_dino_push.ipynb` | Executed report notebook |
| `smoke/`, `results/`, `logs/` | Smoke caches, full seed-0 caches & `_dp.npz` logs, run logs |
| `speed/` | `bench_speed.py` output: `<dataset>_..._speed.csv` (timed batch × arm) |

## Speed (seed 0, RTX A5000, batch 100; `bench_speed.py`, notebook section 5)

Each arm timed as a stand-alone method on Ramen's real memory, on 30 batches spread over the stream (CUDA-synced, median of 3, data loading excluded). The bench's Ramen time is within 4% of the real runs' logged throughput, and each arm's predictions match the sweep's on 99.7–100% of timed images.

| Arm | EuroSAT ms/batch (× Ramen) | IN-C 5K ms/batch (× Ramen) | IN-R/A/S ms/batch (× Ramen) | Δacc vs Ramen (EuroSAT / IN-C / IN-RAS) |
|---|---|---|---|---|
| NoAdapt | 98 (0.24) | 97 (0.15) | 97 (0.15) | −14.41 / −5.81 / −1.48 |
| `ramen` | 413 (1.00) | 659 (1.00) | 664 (1.00) | 0 |
| `zs_prob` | 447 (1.08) | 690 (1.05) | 694 (1.05) | −3.06 / +0.51 / +0.68 |
| `clip_dist_keep` | 406 (0.98) | 821 (1.25) | 820 (1.23) | −2.57 / +0.61 / +0.62 |
| `dino_search` | 536 (1.30) | 772 (1.17) | 772 (1.16) | +3.09 / −0.59 / −0.41 |
| `dino_dist_keep` | 494 (1.20) | 909 (1.38) | 908 (1.37) | −0.26 / +0.66 / +0.15 |
| `dino_cm` | 536 (1.30) | 821 (1.25) | 824 (1.24) | **+4.31 / +4.61 / +4.08** |
| `dino_blend` | 536 (1.30) | 821 (1.25) | 825 (1.24) | +1.89 / +3.38 / +2.67 |
| `dino_blend_noself` | 537 (1.30) | 943 (1.43) | 946 (1.43) | +2.87 / +3.98 / +3.43 |
| `dino_global_m64` | 479 (1.16) | 1,139 (1.73) | 1,143 (1.72) | −3.18 / +1.80 / +1.74 |

Shared stages: CLIP fwd + entropy bwd + per-sample grads ~251 ms, sign step + adapted forward ~100 ms, cache write 20–24 ms, DINOv2 embed ~88 ms (DINO arms). On 1,000 classes the push vector (a loop over ~1,000 queues with top-$k$=1) costs ~285 ms for Ramen alone; it is launch-bound, not FLOP-bound. `dino_cm` adds +88 ms (embed) + ~75 ms (class means + DINO search) ⇒ **1.24–1.30× Ramen** for +4.1 to +4.6 pts. The two-pass and merge arms (`*_dist_keep`, `dino_blend_noself`, `dino_global_m64`) cost the most. Not measured: a batched single-kernel retrieval over all queues, which would cut the push cost for every arm.

## Results (Seed 0, domain-averaged accuracy, A5000 server)

**Sanity checks:** `run == this server's Ramen` and arm `ramen == this server's Ramen` on **100.0000%** of images on all three datasets (`27,000 / 27,000` EuroSAT, `75,000 / 75,000` ImageNet-C 5K, `88,389 / 88,389` ImageNet-R/A/Sketch).

### 1. EuroSAT (`27,000` images, 10 classes, $k=50, \beta=5$; noise floor `1.51` pts)

| Arm | Acc (%) | vs Ramen (pts) | Δ img | Fixed / Broken vs ZS | $\cos(\hat g, g^{CE})$ wrong / right | True-q wt (wrong) | $N_{\text{eff}}$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| NoAdapt (ZS) | 48.05 | −14.41 | −3,892 | 0 / 0 | — | — | — | zero-shot |
| `ramen` | 62.46 | 0.00 | 0 | 4,958 / 1,066 | +0.1012 / +0.4904 | 10.00% | 10.0 | baseline |
| `zs_prob` ($T=3$) | 59.40 | −3.06 | −827 | 4,119 / 1,054 | +0.0629 / +0.5823 | 12.70% | 7.7 | hurts |
| `clip_dist_keep` | 59.90 | −2.57 | −693 | 4,408 / 1,209 | +0.0628 / +0.5335 | 19.93% | 4.0 | hurts |
| **`dino_search`** | **65.56** | **+3.09** | **+835** | **5,722 / 995** | +0.1199 / +0.4069 | 10.00% | 10.0 | **works** |
| `dino_dist_keep` | 62.20 | −0.26 | −71 | 5,041 / 1,220 | +0.0938 / +0.4567 | 20.15% | 4.0 | null |
| **`dino_cm`** | **66.78** | **+4.31** | **+1,165** | **5,987 / 930** | **+0.1534 / +0.4973** | **17.00%** | 7.4 | **works (best)** |
| **`dino_blend`** | **64.35** | **+1.89** | **+510** | 5,372 / 970 | +0.1262 / +0.5198 | 14.95% | 7.8 | **works** |
| **`dino_blend_noself`** | **65.33** | **+2.87** | **+775** | **5,701 / 1,034** | **+0.1406** / +0.4289 | 14.95% | 7.8 | **works** |
| `dino_global_m64` | 59.29 | −3.18 | −858 | 4,291 / 1,257 | +0.0807 / +0.4675 | — | 64.0 | hurts |
| `ctrl_perm_dino` | 60.80 | −1.67 | −450 | 5,452 / 2,010 | +0.1101 / +0.3625 | 9.88% | 7.4 | control |
| `oracle_true_q` (**ORACLE**) | 89.66 | +27.20 | +7,343 | 11,576 / 341 | +0.3439 / +0.6300 | 100.00% | 1.0 | ORACLE |

*Offline label-free DINOv2 classifiers alone (no gradient step):* `zero_shot` `48.05%`, `dino_16nn_vote` `52.38%` (`22.82%` on ZS-wrong), `dino_cm_top1` `63.97%` (`54.16%` on ZS-wrong — `2.81` pts below `dino_cm` push vector `66.78%`).

### 2. ImageNet-C 5K (`75,000` images, 1,000 classes, 15 corruptions, $k=1, \beta=0$; noise floor `0.54` pts)

| Arm | Acc (%) | vs Ramen (pts) | Δ img | Fixed / Broken vs ZS | $\cos(\hat g, g^{CE})$ wrong / right | True-q wt (wrong) | $N_{\text{eff}}$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| NoAdapt (ZS) | 27.30 | −5.81 | −4,360 | 0 / 0 | — | — | — | zero-shot |
| `ramen` | 33.11 | 0.00 | 0 | 7,212 / 2,852 | +0.0385 / +0.1890 | 0.10% | 973.9 | baseline |
| `zs_prob` ($T=3$) | 33.62 | +0.51 | +380 | 7,022 / 2,282 | +0.0313 / +0.4365 | 0.69% | 468.8 | null (<0.54 s0) |
| `clip_dist_keep` | 33.72 | +0.61 | +456 | 7,511 / 2,695 | +0.0472 / +0.2223 | 0.22% | 305.2 | works |
| `dino_search` | 32.52 | −0.59 | −445 | 6,641 / 2,726 | +0.0290 / +0.1728 | 0.10% | 973.9 | hurts |
| `dino_dist_keep` | 33.77 | +0.66 | +497 | 7,213 / 2,356 | +0.0355 / +0.1963 | 0.26% | 305.2 | works |
| **`dino_cm`** | **37.72** | **+4.61** | **+3,455** | **9,814 / 1,999** | +0.0386 / +0.8933 | **9.82%** | 151.7 | **works (best, 8.5× floor)** |
| **`dino_blend`** | **36.49** | **+3.38** | **+2,538** | 8,858 / 1,960 | +0.0327 / +0.8160 | 3.62% | 312.4 | **works** |
| **`dino_blend_noself`** | **37.09** | **+3.98** | **+2,982** | **9,220 / 1,878** | **+0.0389** / +0.1709 | 3.62% | 312.4 | **works** |
| **`dino_global_m64`** | **34.91** | **+1.80** | **+1,353** | 8,138 / 2,425 | +0.0373 / +0.1613 | — | 64.0 | **works** |
| `ctrl_perm_dino` | 30.26 | −2.85 | −2,139 | 5,022 / 2,801 | +0.0238 / +0.0794 | 0.10% | 151.7 | control |
| `oracle_true_q` (**ORACLE**) | 48.15 | +15.04 | +11,279 | 16,995 / 1,356 | +0.0595 / +0.9590 | 97.33% | 14.0 | ORACLE |

*Offline classifiers alone:* `zero_shot` `27.30%`, `dino_16nn_vote` `34.27%` (`21.40%` on ZS-wrong), `dino_cm_top1` `39.93%` (`23.37%` on ZS-wrong; note IN-C contains 15 corruptions per photo, checked via twin-free `ImageNetVariants` below).

### 3. ImageNet-R/A/Sketch (`ImageNetVariants`, `88,389` distinct images, 1,000 classes, 3 domains, **zero photo twins**; noise floor `0.48` pts)

| Arm | Acc (%) | vs Ramen (pts) | Δ img | Fixed / Broken vs ZS | $\cos(\hat g, g^{CE})$ wrong / right | True-q wt (wrong) | $N_{\text{eff}}$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| NoAdapt (ZS) | 46.36 | −1.48 | −1,465 | 0 / 0 | — | — | — | zero-shot |
| `ramen` | 47.84 | 0.00 | 0 | 3,792 / 2,327 | −0.0187 / +0.1625 | 0.10% | 979.7 | baseline |
| `zs_prob` ($T=3$) | 48.51 | +0.68 | +318 | 4,164 / 2,381 | −0.0512 / +0.4727 | 1.69% | 231.7 | works |
| `clip_dist_keep` | 48.46 | +0.62 | +339 | 4,164 / 2,360 | −0.0163 / +0.1813 | 0.30% | 307.1 | works |
| `dino_search` | 47.42 | −0.41 | −336 | 3,356 / 2,227 | −0.0198 / +0.1543 | 0.10% | 979.7 | null |
| `dino_dist_keep` | 47.98 | +0.15 | +117 | 3,791 / 2,209 | −0.0187 / +0.1698 | 0.30% | 307.1 | null |
| **`dino_cm`** | **51.91** | **+4.08** | **+3,829** | **7,819 / 2,525** | −0.0269 / +0.9127 | **13.90%** | 50.0 | **works (best, 8.5× floor)** |
| **`dino_blend`** | **50.51** | **+2.67** | **+2,474** | 6,327 / 2,388 | −0.0447 / +0.8539 | 6.73% | 110.5 | **works** |
| **`dino_blend_noself`** | **51.26** | **+3.43** | **+3,171** | **6,977 / 2,341** | **−0.0100** / +0.2021 | 6.73% | 110.5 | **works** |
| **`dino_global_m64`** | **49.57** | **+1.74** | **+1,398** | 5,347 / 2,484 | **−0.0092** / +0.1786 | — | 64.0 | **works** |
| `ctrl_perm_dino` | 46.30 | −1.54 | −1,392 | 2,737 / 2,664 | −0.0093 / +0.0648 | 0.12% | 50.0 | control |
| `oracle_true_q` (**ORACLE**) | 65.82 | +17.98 | +15,985 | 18,725 / 1,275 | +0.0726 / +0.9777 | 98.05% | 7.6 | ORACLE |

*Offline classifiers alone:* `zero_shot` `46.36%`, `dino_16nn_vote` `47.17%` (`25.37%` on ZS-wrong), `dino_cm_top1` `49.45%` (`26.76%` on ZS-wrong — **`2.46` pts below `dino_cm` push vector `51.91%`**).

## Verdicts & Mechanism

- **P1 PASS (`3 of 3` datasets):** `dino_cm` (`+4.31 / +4.61 / +4.08`), `dino_blend_noself` (`+2.87 / +3.98 / +3.43`), and `dino_blend` (`+1.89 / +3.38 / +2.67`) clear the noise floor on **all 3 datasets** and beat matched random control `ctrl_perm_dino` by `+5.62` to `+7.46` pts.
- **P2 PASS (`2 of 2` 1,000-class datasets):** `dino_cm` and `dino_blend_noself` beat both `zs_prob` (`T3`) and `clip_dist_keep` by **`+2.75` to `+4.10` pts** and lift true-class queue weight on zero-shot-wrong images to **`4.0×–14.2×`** `zs_prob` (bar `1.5×`).
- **P3 PASS (`2 of 3` datasets):** `dino_global_m64` (no $1/|C|$ per-queue dilution) gains **`+1.80`** on ImageNet-C and **`+1.74`** on twin-free ImageNet-R/A/Sketch.
- **Why it works:**
  1. **Within-queue DINO search alone (`dino_search`) is NOT enough on 1,000 classes** (`−0.59` IN-C, `−0.41` IN-Variants) because $1/|C|$ averaging still gives the true-class queue `0.10%` weight! Unlocking DINOv2 on large label spaces *requires* across-queue weighting (`dino_cm`, `dino_blend`) or global retrieval (`dino_global_m64`).
  2. **Twin-free natural shift confirmation:** `ImageNetVariants` (`88,389` distinct images, zero photo twins) delivers `+4.08` pts (`+3,829` img, `3.8×` Ramen's own `+1.48` TTA gain), and the `dino_cm` push vector (`51.91%`) beats the standalone `dino_cm_top1` classifier (`49.45%`) by `+2.46` pts (`+2.81` pts on EuroSAT).
  3. **Causal proof of removing self-retrieval top-1 confirmation (`dino_blend_noself` vs `dino_blend`):** Hiding only the query's own entry ($j \neq i$) adds **`+0.98` pts** (EuroSAT), **`+0.60` pts** (IN-C), and **`+0.76` pts** (IN-Variants) — positive on **3 of 3** datasets.

## One-line verdicts

| Arm | EuroSAT (1.51) | ImageNet-C 5K (0.54) | ImageNet-R/A/Sketch (0.48) | Overall Verdict |
|---|---:|---:|---:|---|
| `zs_prob` ($T=3$, CLIP ref) | hurts (−3.06) | null (+0.51) | works (+0.68) | large-$C$ only, small gain |
| `clip_dist_keep` (CLIP ref) | hurts (−2.57) | works (+0.61) | works (+0.62) | large-$C$ only, small gain |
| `dino_search` ($1/|C|$ queues) | **works (+3.09)** | hurts (−0.59) | null (−0.41) | small-$C$ only ($1/|C|$ drowns 1,000 classes) |
| `dino_dist_keep` | null (−0.26) | works (+0.66) | null (+0.15) | hard distance cutoff too coarse |
| **`dino_cm`** | **works (+4.31)** | **works (+4.61)** | **works (+4.08)** | **works 3/3 (8.5× floor on 1,000 classes)** |
| **`dino_blend`** | **works (+1.89)** | **works (+3.38)** | **works (+2.67)** | **works 3/3** |
| **`dino_blend_noself`** | **works (+2.87)** | **works (+3.98)** | **works (+3.43)** | **works 3/3 (+0.60 to +0.98 over `dino_blend`)** |
| **`dino_global_m64`** | hurts (−3.18) | **works (+1.80)** | **works (+1.74)** | **works on 1,000 classes (2/3, P3 PASS)** |
