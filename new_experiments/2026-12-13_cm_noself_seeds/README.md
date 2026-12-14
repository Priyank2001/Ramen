# 2026-12-13 · cm_noself on seeds 0–4: does hiding the own entry beat dino_cm?

**Question.** In the seed-0 mechanism probe (`2026-12-13_dino_cm_mechanism`), the `cm_noself` arm beat deployed dino_cm on
5 of 6 datasets. `cm_noself` is dino_cm with the image's own cache entry hidden from the DINOv2 top-k search. Its margins
were +0.65 on EuroSAT, +0.51 on ImageNet-C, +0.40 on ImageNet-R/A/Sketch, +0.83 on CIFAR-100-C, +0.12 on DomainNet and
−0.04 on ImageNet-V2. Is that a real improvement over dino_cm, or seed-0 noise?

Seed 0 is where the arm was picked, so it is the **screen**. Seeds 1–4 are the **test**.

## Pre-registration (written 2026-12-13, before any seed 1–4 run)

- **Data**: mixed stream, batch 100, on six datasets:

  | Dataset | Images |
  |---|---|
  | ImageNet-V2 | 10,000 |
  | EuroSAT | 27,000 |
  | ImageNet-C 5K | 75,000 |
  | ImageNet-R/A/Sketch | 88,389 |
  | CIFAR-100-C | 150,000 |
  | DomainNet | 596,006 |

  FGVC-Aircraft is not run: it has no seed-0 probe, and dino_cm is null there.

- **Seeds**: 0–4. A seed changes the stream order; it is the same order for Ramen, dino_cm and cm_noself at that seed, so
  results are **paired**. Ramen and dino_cm seeds 0–4 are reused read-only from `2026-12-12_dino_push_all/results`.
- **Primary quantity**: Δ = acc(cm_noself) − acc(dino_cm), domain-averaged, paired per seed.
- **Bar**: max(Ramen's noise floor, dino_cm's noise floor), where a noise floor is 2 × (max − min) of a method's accuracy
  over seeds 0–4. dino_cm is the baseline here, so its own seed spread counts.

  | Dataset | Ramen floor | dino_cm floor | Bar |
  |---|---|---|---|
  | ImageNet-V2 | 0.52 | 0.88 | 0.88 |
  | EuroSAT | 1.65 | 1.35 | 1.65 |
  | ImageNet-C | 0.54 | 0.34 | 0.54 |
  | ImageNet-R/A/Sketch | 0.54 | 0.42 | 0.54 |
  | CIFAR-100-C | 0.21 | 0.48 | 0.48 |
  | DomainNet | 0.11 | 0.17 | 0.17 |

- **Verdict per dataset**:
  - **works** if mean Δ over seeds 0–4 > bar;
  - **hurts** if mean Δ < −bar;
  - otherwise **null**.

  Also reported:
  - mean Δ over held-out seeds 1–4 alone;
  - number of positive seeds;
  - std of Δ;
  - Δ vs Ramen.

  The seed-0 margins above are all below their bars except CIFAR-100-C (+0.83 > 0.48). So the expected outcome is
  "null" on most datasets, with CIFAR-100-C as the one to watch.
- **Gates** (must be 100.00% before any seed 1–4 number is read):
  1. Smoke, n = 200 per domain, seed 0, on ImageNet-C, EuroSAT and CIFAR-100-C: the deployed `RamenDinoCMNoSelf` must
     equal the probe's smoke `cm_noself` column.
  2. Full seed 0 on ImageNet-V2 and EuroSAT: the same comparison against the full probe.

  Seed 0 of cm_noself on the other four datasets is taken from the probe's column (`noself_source = probe`). This is
  justified only because the gates show the deployed method and that column are the same computation.

## Method

Notation as in `2026-12-13_dino_cm_mechanism/README.md`. dino_cm's update is
$$\hat g_i = \sum_{c\in C_i} w^{\text{cm}}_{ic} \sum_{j\in\mathcal N^{c,\text{DINO}}_k(i)} e^{-H_j} e^{-\beta_D d_{ij}} g_j ,
\qquad d_{ij} = \lVert u_i - u_j\rVert,\ \beta_D = \beta/2 .$$
Here $w^{\text{cm}}$ is the softmax of the centred DINOv2 class-mean score, with $T = 3$.

The image's own entry $i$ is written into $\mathcal M_{\hat y_i}$ before retrieval. At $d_{ii} = 0$ it is always in
$\mathcal N_k$ and gets the largest within-queue weight.

**cm_noself** changes only the distance:
$$d^{\text{ns}}_{ij} = \begin{cases} +\infty & j = i \text{ (slot\_pos = stream position of } i)\\ d_{ij} & \text{otherwise}\end{cases}$$
So $\mathcal N_k$ takes the $k$ nearest *other* entries. If a queue holds fewer than $k$ other entries, the missing slots
get weight 0 (`isfinite` mask; the exponent is clamped at 20). The queue weights $w^{\text{cm}}$, the filing, the own
entry's contribution to the DINOv2 class mean, the sign step and the predict-and-reset are unchanged. It is label-free.

Code: `ns_methods.RamenDinoCMNoSelf._push`, which mirrors `RamenDinoCM._push` plus the mask. Settings: `dino_T` = 3.0; $k$,
$\beta$, $\eta$ and $K$ come from Ramen.yaml.

## Files

| File | Job |
|---|---|
| `ns_configs.py` | paths, datasets, run names, gate datasets |
| `ns_methods.py` | `RamenDinoCMNoSelf(RamenDinoCM)`: own entry hidden in the DINOv2 search |
| `ns_harness.py` | `NoSelfDataset`: symlinks Ramen / dino_cm seeds, runs cm_noself seeds, gate vs the probe, paired seed table and verdict |
| `run_ns.py` | CLI: `smoke`, `gate`, `seeds <ds> <seeds>`, `summary` |
| `launch.sh` | smoke → gate (GPU 1) → if both pass, `worker.sh` on GPU 0 and GPU 1 over `jobs.txt` |
| `worker.sh`, `jobs.txt` | job queue, one worker per GPU |
| `results/`, `smoke/`, `logs/` | caches (`*_cm_noself.pkl`, symlinked Ramen / dino_cm), logs |

## Results

Runs 2026-12-13:
- smoke 14:23;
- gate 14:24–14:29;
- seeds 1–4 on GPU 0 and GPU 1, 14:29–18:51, with no failures.

A DomainNet seed takes 79 min, the same as dino_cm (77.8 min): hiding the own entry adds no cost.

**Gates: 100.00%.**
- Smoke: 3,000 of 3,000 images on ImageNet-C and CIFAR-100-C, 200 of 200 on EuroSAT.
- Full seed 0: 10,000 of 10,000 on ImageNet-V2, 27,000 of 27,000 on EuroSAT.

Each compared the deployed cm_noself with the probe's `cm_noself` column.

### Paired gain over dino_cm, seeds 0–4 (accuracy points, domain-averaged)

Δ = cm_noself − dino_cm. The seed-0 Δ is the screen; the seeds 1–4 mean is the held-out test.

| Dataset | dino_cm | cm_noself | Δ mean ± std | Δ > 0 | Δ seeds 1–4 | Bar | Verdict | vs Ramen |
|---|---|---|---|---|---|---|---|---|
| ImageNet-V2 | 65.07 | 65.23 | +0.16 ± 0.22 | 3 of 5 | +0.21 (3 of 4) | 0.88 | null | +2.89 |
| EuroSAT | 66.53 | 67.20 | +0.67 ± 0.09 | 5 of 5 | +0.67 (4 of 4) | 1.65 | null | +4.88 |
| ImageNet-C 5K | 37.63 | 38.15 | +0.52 ± 0.06 | 5 of 5 | +0.52 (4 of 4) | 0.54 | null (just under) | +5.11 |
| ImageNet-R/A/Sketch | 51.85 | 52.30 | +0.45 ± 0.09 | 5 of 5 | +0.47 (4 of 4) | 0.54 | null | +4.46 |
| CIFAR-100-C | 51.43 | 52.25 | +0.83 ± 0.03 | 5 of 5 | +0.82 (4 of 4) | 0.48 | **works** | +6.14 |
| DomainNet | 59.01 | 59.12 | +0.12 ± 0.01 | 5 of 5 | +0.11 (4 of 4) | 0.17 | null | +2.31 |

Per-seed Δ:

| Dataset | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| ImageNet-V2 | −0.04 | +0.31 | +0.32 | −0.13 | +0.32 |
| EuroSAT | +0.65 | +0.62 | +0.73 | +0.56 | +0.78 |
| ImageNet-C | +0.51 | +0.60 | +0.44 | +0.54 | +0.49 |
| ImageNet-R/A/Sketch | +0.40 | +0.33 | +0.45 | +0.58 | +0.51 |
| CIFAR-100-C | +0.83 | +0.80 | +0.87 | +0.78 | +0.84 |
| DomainNet | +0.12 | +0.12 | +0.11 | +0.12 | +0.11 |

The bar is the larger of Ramen's and dino_cm's noise floor (pre-registered). Against Ramen's floor alone, DomainNet's
+0.115 would just clear 0.11, and ImageNet-C's +0.515 would still miss 0.54.

### Why it should help / what actually happened

- **Should help.** Under dino_cm the image's own entry, which sits at DINOv2 distance 0, takes the largest weight
  within its zero-shot queue.
  - When zero-shot is wrong, that entry's gradient pushes toward the wrong class. In the probe, its part of
    $\cos(\hat g, g^{CE})$ on zero-shot-wrong images was −0.21 on ImageNet-V2 and −0.09 on ImageNet-R/A/Sketch.
  - Hiding it lets the step come from the queue's other entries.
- **Happened, from the seed-0 probe's split.**
  - The gain is on zero-shot-wrong images. Net images vs Ramen go from +5,673 to +8,197 on CIFAR-100-C and from +2,610
    to +2,765 on ImageNet-C.
  - On zero-shot-right images, where the own entry's gradient is ≈ the CE gradient, it partly gives back on four
    datasets: +2,181 → +900 on CIFAR-100-C, +142 → +55 on EuroSAT, +85 → +64 on ImageNet-V2 and −1,777 → −2,615 on
    DomainNet. On ImageNet-C (+845 → +1,069) and ImageNet-R/A/Sketch (−204 → −109) it gains there too.
  - The net is positive on 5 of 6 datasets at seed 0, and positive on every held-out seed of every dataset.
- **Verdict.** The gain is small but very stable: paired std 0.01–0.09 on five datasets, positive on 20 of 20 held-out
  dataset-seeds outside ImageNet-V2, and on 3 of 4 there. Only CIFAR-100-C clears the pre-registered bar. Everywhere
  else the strict floor, which measures how much the *baseline* moves across seeds, is larger than the gain.
- **What is not shown.**
  - Whether the zero-shot-right loss can be avoided, e.g. by hiding the own entry only when the image is likely
    misclassified. That would be a new hypothesis.
  - FGVC-Aircraft was not run.

**One-line verdicts, against the bar:**

| Dataset | Verdict |
|---|---|
| CIFAR-100-C | **works** (+0.83, bar 0.48) |
| ImageNet-C | null (+0.52, bar 0.54) |
| ImageNet-R/A/Sketch | null (+0.45, bar 0.54) |
| EuroSAT | null (+0.67, bar 1.65) |
| DomainNet | null (+0.12, bar 0.17) |
| ImageNet-V2 | null (+0.16, bar 0.88) |

None of the six hurts. The change costs nothing extra to run.
