# 2026-12-12 · DINOv2 push vector on all datasets, with accuracy and speed benchmarks

**Question.** `2026-12-11_dino_push` (seed 0) found that centred DINOv2 class-mean queue weights (`dino_cm`) beat Ramen by +4.31 / +4.61 / +4.08 on EuroSAT / ImageNet-C 5K / ImageNet-R/A/Sketch, at 1.24–1.30× Ramen's per-batch cost. Does that hold (a) over seeds 0–4, (b) on datasets the arm was never looked at on (ImageNet-V2, DomainNet, FGVC-Aircraft, CIFAR-100-C), and (c) what does the deployed method really cost end to end?

Nothing in `src/`, `cfg/` or shared `new_experiments/*.py` is edited. `2026-12-11_dino_push` and `2026-11-20_aircraft_flowers` are imported read-only. This server's existing Ramen / NoAdapt caches and the finished seed-0 sweeps are **symlinked** into `results/`.

## Pre-registration (written 2026-12-12, before any full run on the new datasets)

- **Datasets** (CLIP, mixed stream, batch 100):
  - ImageNet-C 5K, 75,000 images, 1,000 classes, ViT-B/16
  - ImageNet-R/A/Sketch, 88,389 images, ViT-B/16
  - **ImageNet-V2** matched-frequency, 10,000 images, ViT-B/16. New loader. Cache config from `cfg/ImageNetVariants`, untuned.
  - **DomainNet**, 596,006 images, 345 classes, ViT-B/32
  - EuroSAT, 27,000 images, ViT-B/16
  - **FGVC-Aircraft**, 3,333 test images, 100 variants, ViT-B/16. Config copied from CIFAR-100-C, untuned.
  - **CIFAR-100-C**, 150,000 images, ViT-B/16
  - **Bold** = held-out: never seen by the 12-11 sweep.
- **Seen before registration:** the 200-images-per-domain smoke runs only (Aircraft 200, ImageNet-V2 200, CIFAR-100-C 3,000, DomainNet 1,200). These are too small to judge; e.g. `dino_cm` read −0.42 on the DomainNet smoke and +4.90 on CIFAR-100-C.
- **Carried arm:** `dino_cm` only, frozen as in 12-11: $T = 3$, $\beta_{\text{DINO}} = 0.5\beta$, DINOv2 ViT-B/14. Zero tuning on any dataset.
- **Floor:** $2 \times (\max - \min)$ of Ramen's domain-averaged accuracy over seeds 0–4 on this server. The verdict uses max(this server's floor, the 3090 floor) where the 3090 value exists.
- **Hypotheses:**
  - **H1 (seeds):** the deployed `dino_cm` (`RamenDinoCM`) beats Ramen by more than the floor (mean of the paired per-seed gains, seeds 0–4) on **≥ 5 of 7** datasets, and is below −floor on none.
  - **H2 (held-out):** passes the floor on **≥ 3 of the 4** held-out datasets.
  - **H3 (cost):** end-to-end stream wall-clock ≤ **1.5×** Ramen and peak GPU memory ≤ **1.15×** Ramen on every dataset (clean seed-0 pass, one job on the machine).
- **Sanity gates:**
  - The sweep's `run` and `ramen` columns equal this server's Ramen s0 (100.00%).
  - Deployed `dino_cm` s0 equals the sweep's `dino_cm` column (100.00%).
  - The timing-pass Ramen and `dino_cm` equal their cached s0 predictions (100.00%).

## Method (deployed `dino_cm`)

Ramen's notation (`references/ramen.md`). Per image $x_i$:
- CLIP feature $z_i$, zero-shot logits $s_i = 100\, z_i^\top W^\top$, entropy $H_i$, LayerNorm gradient $g_i \in \mathbb R^{39,936}$.
- Frozen DINOv2 ViT-B/14 CLS feature $u_i \in \mathbb R^{768}$, $\ell_2$-normalised.
- Write $(z_i, u_i, g_i, H_i, \pi_i)$ into $\mathcal M_{\hat y_i}$ (Ramen's filing and eviction, unchanged).

With $C_i$ the non-empty queues:
$$\mu_c = \operatorname{norm}\Big(\sum_{m\in\mathcal M_c} e^{-H_m}u_m\Big),\quad \bar\mu = \tfrac{1}{|C_i|}\sum_{c\in C_i}\mu_c,\quad \tilde s_{ic} = \operatorname{norm}(u_i-\bar\mu)^\top\operatorname{norm}(\mu_c-\bar\mu),$$
$$s^{\text{cm}}_{ic} = \frac{\tilde s_{ic}-\operatorname{mean}_c \tilde s_{i\cdot}}{\operatorname{std}_c \tilde s_{i\cdot}}\operatorname{std}_c s_{i,C_i},\qquad w_{ic} = \operatorname{softmax}_c(s^{\text{cm}}_{i}/T),\ T=3,$$
$$\hat g_i = \sum_{c\in C_i} w_{ic}\sum_{j\in\mathcal N^{c,\text{DINO}}_k(i)} e^{-H_j}e^{-\beta_{\text{DINO}}\lVert u_i-u_j\rVert}g_j,\qquad \theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i),\ \eta = 0.01.$$
Ramen is $w_{ic} = 1/|C_i|$ with CLIP top-$k$ and $\beta$. No term uses true labels. Code: `dpa_methods.RamenDinoCM` (`dino_T` = 3.0; `topk`, `beta`, `lr` from each dataset's Ramen config). The 11-arm sweep and its arm definitions are in `../2026-12-11_dino_push/README.md`.

## Files

| File | Job |
|---|---|
| `dpa_configs.py` | Datasets, models, baseline / sweep sources (symlinked), 3090 floors, run names |
| `dpa_datasets.py` | Dataset registry: harness datasets + `AircraftExperiment` + new `ImageNetV2` / `ImageNetV2Experiment` |
| `dpa_methods.py` | `SweepWithSpeed` (11-arm sweep + inline stand-alone per-arm timing), `RamenDinoCM` (deployed method) |
| `dpa_harness.py` | `AllDataset`: runs (sweep, seeds, timing), `StreamClock` wall-clock / peak-memory wrapper, floors, paired seed table, sanity |
| `dpa_report.py` | `Report`: cross-dataset tables and plots for the notebook |
| `run_all.py` | CLI: `smoke`, `sweep`, `Ramen`, `dino_cm`, `timing`, `summary` |
| `jobs.txt`, `worker.sh`, `timing_after.sh`, `rerun_aircraft.sh` | Job list; one queue worker per GPU; clean timing pass once both workers finish; Aircraft sweep rerun |
| `interpretation.md` | Interpretation cell text, read by `make_notebook.py` |
| `make_notebook.py` → `01_dino_push_all.ipynb` | Report notebook |
| `results/`, `timing/`, `smoke/`, `logs/` | Caches (+ `_dp.npz`, `_speed.csv`, `_clock.json`), clean timing runs, smoke runs, logs |

## Results (2026-12-13; runs 2026-12-12 17:45 → 2026-12-13 06:43, 2 × RTX A5000)

**Sanity gates:** every gate is 100.00% on all 7 datasets except one: the timing-pass Ramen on ImageNet-R/A/Sketch matches cached Ramen on 88,388 of 88,389 images. That is GPU nondeterminism in a fresh Ramen run, and it affects timing only.
- The sweep's `run` and `ramen` columns equal Ramen s0.
- Deployed `dino_cm` s0 equals the sweep's `dino_cm` column (e.g. 596,006 of 596,006 on DomainNet).
- The timing runs equal the cached runs.

### Accuracy: deployed `dino_cm` vs Ramen, seeds 0–4 (paired; domain-averaged)

| Dataset | Ramen | dino_cm | Gain (mean ± std) | Seeds + | Floor (used) | Verdict |
|---|---|---|---|---|---|---|
| ImageNet-C 5K | 33.04 | 37.63 | **+4.60 ± 0.12** | 5 of 5 | 0.54 | works |
| ImageNet-R/A/Sketch | 47.84 | 51.85 | **+4.01 ± 0.09** | 5 of 5 | 0.55 | works |
| ImageNet-V2 (held-out) | 62.33 | 65.07 | **+2.74 ± 0.22** | 5 of 5 | 0.52 | works |
| DomainNet (held-out) | 56.81 | 59.01 | **+2.20 ± 0.03** | 5 of 5 | 0.11 | works |
| EuroSAT | 62.32 | 66.53 | **+4.21 ± 0.16** | 5 of 5 | 1.65 | works |
| FGVC-Aircraft (held-out) | 23.91 | 24.24 | +0.32 ± 0.28 | 4 of 5 | 0.54 | null |
| CIFAR-100-C (held-out) | 46.11 | 51.43 | **+5.31 ± 0.10** | 5 of 5 | 0.21 | works |

**Per domain** (mean of seeds 0–4):
- ImageNet-R +3.16, ImageNet-A +3.92, ImageNet-Sketch +4.96.
- ImageNet-C: all 15 corruptions positive, +1.70 to +7.63.
- DomainNet: 5 of 6 domains positive, but **quickdraw −1.24** (5 of 5 seeds).
- CIFAR-100-C: 14 of 15 corruptions positive, but **pixelate −1.12**.

**Seed-0 11-arm sweep (gain vs Ramen, pts):**

| Arm | IN-C | IN-R/A/S | IN-V2 | DomainNet | EuroSAT | Aircraft | C100-C |
|---|---|---|---|---|---|---|---|
| `zs_prob` | +0.51 | +0.68 | +0.44 | +0.26 | −3.06 | −0.54 | −0.25 |
| `clip_dist_keep` | +0.61 | +0.62 | +0.15 | +0.15 | −2.57 | −0.12 | −0.81 |
| `dino_search` | −0.59 | −0.41 | −0.25 | −0.02 | +3.09 | +0.45 | +0.17 |
| `dino_dist_keep` | +0.66 | +0.15 | +0.13 | +0.63 | −0.26 | +0.54 | +2.24 |
| **`dino_cm`** | **+4.61** | **+4.08** | **+2.70** | **+2.16** | **+4.31** | +0.33 | **+5.24** |
| `dino_blend` | +3.38 | +2.67 | +2.11 | +1.95 | +1.89 | +0.90 | +3.27 |
| `dino_blend_noself` | +3.98 | +3.43 | +2.24 | +2.17 | +2.87 | +0.66 | +4.35 |
| `dino_global_m64` | +1.80 | +1.74 | +1.07 | +2.12 | −3.18 | −0.60 | +3.53 |
| `ctrl_perm_dino` (control) | −2.85 | −1.54 | −0.51 | −0.63 | −1.67 | −0.15 | −0.52 |
| `oracle_true_q` (ORACLE) | +15.04 | +17.98 | +12.76 | +17.02 | +27.20 | +18.27 | +28.41 |

### Speed and memory (clean seed-0 pass, GPU 0 alone, data loading included)

| Dataset | NoAdapt min | Ramen min (img/s) | dino_cm min (img/s) | dino_cm / Ramen time | Peak GB Ramen → dino_cm |
|---|---|---|---|---|---|
| ImageNet-C 5K | 1.16 | 8.03 (156) | 10.30 (121) | 1.28× | 13.47 → 13.76 |
| ImageNet-R/A/Sketch | 1.37 | 9.51 (155) | 12.10 (122) | 1.27× | 13.47 → 13.76 |
| ImageNet-V2 | 0.16 | 1.02 (163) | 1.31 (128) | 1.28× | 13.47 → 13.76 |
| DomainNet | 4.54 | 42.73 (232) | 77.93 (127) | **1.82×** | 10.25 → 10.55 |
| EuroSAT | 0.41 | 1.80 (251) | 2.40 (188) | 1.34× | 13.48 → 13.74 |
| FGVC-Aircraft | 0.07 | 0.23 (243) | 0.30 (186) | 1.30× | 13.56 → 13.84 |
| CIFAR-100-C | 2.31 | 10.43 (240) | 14.00 (179) | 1.34× | 13.56 → 13.84 |

**Per-stage breakdown** (stand-alone arms on 30 batches per stream, notebook section 5), in ms per batch:

| Stage | CLIP ViT-B/16 sets | DomainNet (ViT-B/32) |
|---|---|---|
| CLIP fwd + bwd + per-sample grads | ~251 | 72 |
| Step + adapted forward | ~100 | 31 |
| Cache write | 19–24 | 19–24 |
| DINOv2 ViT-B/14 embed | ~88 | ~88 |
| Push vector, Ramen → `dino_cm` | 41–289 → 75–363 | 320 → 578 |

These per-batch ratios (1.24–1.32×, DomainNet 1.78×) predict the end-to-end ones within 0.04.

### Verdicts

- **H1 PASS:** 6 of 7 datasets above the floor, none below −floor.
- **H2 PASS:** 3 of 4 held-out datasets (Aircraft null).
- **H3 FAIL** on time for DomainNet only (1.82× > 1.5×). Memory is 1.02–1.03× everywhere.

**Why it works / where it doesn't**
- **The information is DINOv2's.** The matched random permutation of the same weights is negative on 7 of 7 datasets.
- **The gain tracks how well the DINOv2 class means classify on their own.**
  - Aircraft: the offline `dino_cm_top1` gets 18.69% and 16-NN 14.52%, against 24.96% zero-shot. 100 near-identical variants, ~33 images per class.
  - CIFAR-100-C: 53.28% offline vs 37.07% zero-shot, and the largest gain.
  - This is a correlation over 7 datasets, not a tested mechanism. Quickdraw and pixelate are likewise hypotheses (DINOv2 weak on line drawings and blocky images), not measured.
- **Why DomainNet is the slow case:** ViT-B/32 makes CLIP cheap (72 ms), so the 88 ms DINOv2 encode weighs more. The push vector also costs +258 ms per batch.
  - That +258 ms is the fp32 gather of the top-10 × 345-queue gradients, not the DINOv2 search: `zs_prob`, which uses CLIP search with the same fp32 aggregation, costs 562 vs 578 ms.
  - Untested fixes: an fp16 gather, or DINOv2 ViT-S/14.

Full write-up: `01_dino_push_all.ipynb` (sections 3–8). A partial-batch bug in the inline timing crashed the first Aircraft sweep; it was fixed (`SweepWithSpeed._bench_step` restores `recent_B`) and rerun. Full batches were never affected, as the 100% sanity gates on every other sweep confirm. The log of the crashed run is `logs/sweep_Aircraft_crashed_partial_batch.log`.
