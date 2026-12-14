# Error-driven cache admission: write only the images zero-shot gets wrong (2026-12-10)

**Question.** Ramen writes every test image into the queue of its zero-shot prediction. Suppose the cache already
covers every class (each queue holds at least $k$ entries, so the cache's feature cloud has a Voronoi cell of every
class). Is it better to write only the images that zero-shot gets *wrong*? Each new entry would then add a point
where the current classifier fails, instead of more points where it already works. This resembles Hart's condensed
nearest neighbour, which adds a point only if the current store misclassifies it.

**This is an ORACLE.** The admission test compares the zero-shot prediction with the true label. A gain would show the
direction can pay off. It would still need a label-free error detector before it is a method.

## Method

### Baseline (Ramen; shared notation, `../../.claude/skills/ramen-experiment/references/ramen.md`)

Batch $t$ holds $x_1,\dots,x_B$ ($B = 100$), $z_i$ = normalised CLIP feature, $p_i = \mathrm{softmax}(100\,z_i^\top W)$,
$\hat y_i = \arg\max_c p_{ic}$, $H_i$ = entropy of $p_i$, $g_i = \nabla_\theta H_i|_{\theta_0}$.

1. **Write** (before retrieval): add $(z_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$; a full queue (capacity $K$)
   replaces its lowest-priority (oldest) entry.
2. **Retrieve**: $\mathcal N_k^c(z_i)$ = the $k$ entries of $\mathcal M_c$ nearest to $z_i$.
3. **Aggregate**: $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}}g_j$.
4. **Update**: $\theta_i = \theta_0 - \eta\,\mathrm{sign}(\hat g_i)$. 5. **Predict** with $\theta_i$, then reset.

All arms here use fp32 priorities (`priority_fp32: true`). With fp16, full queues stop updating after 65,520 images,
which on DomainNet happens before the gate turns on. The baseline is therefore **`ramen32`**: Ramen with fp32
priorities, run in this experiment.

### The variant: gated write (only step 1 changes)

**Warm-up.** $n_c(t)$ = size of $\mathcal M_c$ before batch $t$ is written. Image $i$ is *warm* if

- `all` (the literal rule): $w_i = \mathbb 1\big[\min_c n_c(t) \ge k\big]$. Every class has at least $k$ entries.
- `queue` (ImageNet-C only): $w_i = \mathbb 1\big[n_{\hat y_i}(t) \ge k\big]$. Only its own queue has to have $k$
  entries. On ImageNet-C 5K (seed 0), 2 of the 1,000 classes are never predicted zero-shot, so the `all` rule never
  fires there.

**Admission** $a_i \in \{0,1\}$ (non-warm images are always admitted, $a_i = 1$ if $w_i = 0$):

- `wrong_only` (**ORACLE**, uses the true label $y_i$): $a_i = 1 - w_i\,\mathbb 1[\hat y_i = y_i]$.
- `random_skip` (control): in batch $t$, let $s_t = \sum_i w_i\,\mathbb 1[\hat y_i = y_i]$ be the number `wrong_only`
  would skip. Skip a uniformly random subset $R_t$ of the batch's warm images with $|R_t| = s_t$. Then
  $a_i = 1 - \mathbb 1[i\in R_t]$. The labels are used only to count.

**Write.** Add $(z_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$ only if $a_i = 1$. The filing class is still the
zero-shot prediction $\hat y_i$, never $y_i$. Retrieval, aggregation, the update and the prediction are unchanged, and
**every** image is adapted.

**Self-retrieval.** Ramen writes before it retrieves, so an image normally retrieves its own entry (distance 0). A skipped
image loses it. Two variants separate the two effects:

- `persist`: skipped images are never written, so a skipped image cannot retrieve itself (the literal rule).
- `temporary` (arms `*_self`): every image is written as in Ramen, the batch retrieves, and then the batch's writes are
  undone (exact restore of evicted rows) and only admitted images are re-written. The images in the cache are the
  same as under `persist`, and every image keeps its own entry for its own step.

| Arm | Admission | Self-retrieval | Uses true labels? |
|---|---|---|---|
| `ramen32` | all (gate never on) | — | no (baseline) |
| `wrong_only` | wrong only, once warm | persist | **yes (oracle)** |
| `random_skip` | random, same count per batch | persist | counts only (control) |
| `wrong_only_self` | wrong only, once warm | temporary | **yes (oracle)** |
| `random_skip_self` | random, same count per batch | temporary | counts only (control) |

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $k$ | warm-up entries per class | `WarmupRule.k` | `warmup_k` | 5 |
| $w_i$ | gate on for image $i$ | `AllClassesWarm` / `QueueWarm` | `warmup` | `all` (IN-C: `queue`) |
| $a_i$ | written to the cache | `AdmitWrongOnly` / `AdmitRandomMatched` | `admission` | per arm |
| — | own entry during own step | `RamenErrorAdmission.forward` | `self_retrieval` | `persist` / `temporary` |
| $K, k_{\text{ret}}, \beta$ | Ramen's cache | `PriorityCache` | `max_capacity`, `topk`, `beta` | `cfg/<ds>/Ramen.yaml` |

**Logged** (`<prefix>_ealog.npz`, one row per image): $\hat y_i$, $w_i$, $a_i$, and the image's **Voronoi cell** in the
cache *before* its batch is written. This is the nearest entry over all queues: its filed class (= the 1-NN
prediction of the cache), its true label, and the distance. `<prefix>_stats.pkl`, per batch: cache size, entries whose
true label equals their filed class, queues with $\ge k$ entries, warm / admitted / zero-shot-wrong counts.

## Pre-registration (written 2026-12-10, before any full run)

- **P1 (main).** `wrong_only` − `ramen32` > noise floor on a dataset, **and** `wrong_only` − `random_skip` > floor
  ⇒ "works" on that dataset. Below −floor ⇒ "hurts". Otherwise "null".
- **P2.** The same test for `wrong_only_self` vs `ramen32` and vs `random_skip_self`.
- Floors (2 × range of Ramen over seeds 0–4, the larger of the 3090 cache and this server): ImageNet-C 0.54,
  DomainNet 0.11, EuroSAT 1.65, CIFAR-10-C 0.30. Seed 0 is a screen. Seeds 1–4 only for an arm that passes.
- **My prediction:** `wrong_only` *hurts* on all four datasets and loses to `random_skip`. I expect two causes. (a) Once
  warm, queue $c$ fills with images *mistaken* for $c$, and their entropy gradients push towards $c$. (b) Skipped
  (correct) images lose their own entry, which carries the top-1 bonus that protects correct images
  (`2026-12-10_wrong_alignment`). `wrong_only_self` removes (b), so I expect it to be closer to `ramen32`, but still
  not above the floor. Earlier work found purity never bought accuracy; this is anti-purity, the opposite direction.
- Descriptive: fixed / broken vs zero-shot, cache purity over the stream, the 1-NN (Voronoi-cell) accuracy of the
  cache vs zero-shot accuracy, and the fraction of images skipped.

## Sanity

- `ramen32` == the repo's `Ramen` with the same config, on 100.00% of the smoke subset (200 images / domain).
- `temporary` + admission `all` (write, undo, re-write everyone) == `ramen32` on 100.00% of the smoke subset. This
  checks the undo.

## Files

| File | Job |
|---|---|
| `README.md` | question, method math, pre-registration, results |
| `ea_methods.py` | `LabeledPriorityCache` (labels for diagnostics, undo log), warm-up rules, admission rules, `RamenErrorAdmission(Ramen)` |
| `ea_registry.py` | local method registry (`RamenErrorAdmission` on top of `cfg/<ds>/Ramen.yaml`) |
| `ea_configs.py` | `ARMS`, `DATASETS` (model, workers, warm-up rule, floor), `WARMUP_K` |
| `ea_experiment.py` | `EAExperiment(dataset)`: `.run(arms)`, `.load(arm)`, `.sanity_check()` |
| `run_error_admission.py` | CLI: `python run_error_admission.py <ds,...> [--smoke] [--arms ...] [--seed s]` |
| `smoke_undo_check.py` | smoke-only: `temporary` + `all` == `ramen32` |
| `queue.sh` | smoke (must pass) → full seed-0 runs (GPU 0: ImageNet-C, EuroSAT, CIFAR-10-C; GPU 1: DomainNet) |
| `ea_analysis.py` | `ArmTable(ds)`: `.summary()`, `.verdicts()` (P1/P2), `.cache_over_stream(arm)`, `.voronoi()`; `python ea_analysis.py` prints all |
| `ea_plots.py` | gain vs noise floor, fixed / broken bars, cache purity over the stream |
| `notebook_text.py`, `make_notebook.py` | markdown cells and builder of `01_error_admission.ipynb` |
| `01_error_admission.ipynb` | the report (executed) |
| `logs/` | `queue.log`, `smoke_gpu{0,1}.log`, `full_gpu{0,1}.log` |
| `results/`, `smoke/` | `<ds>_<model>_mixed_n<all|200>_bs100_s0_ea_<arm>{.pkl,_stats.pkl,_ealog.npz}` |

Run (A5000 server): `setsid nohup bash queue.sh > logs/queue.log 2>&1 < /dev/null &`.

## Results (seed 0, A5000)

Sanity (smoke, 200 images / domain): `ramen32` == repo `Ramen`(fp32) on 200 / 3,000 / 3,000 / 1,200 of the same
(100.00%) on EuroSAT / CIFAR-10-C / ImageNet-C / DomainNet. `temporary` + `all` == `ramen32` on 3,000 of 3,000
(100.00%), CIFAR-10-C and ImageNet-C.

### ImageNet-C 5K (warm-up rule `queue`; floor 0.54)

Gate on for 69,968 of 75,000 images (93.3%); 18,802 (25.1%) skipped. Domain-averaged accuracy:

| Arm | Correct | Acc | vs `ramen32` | vs control | Fixed / broken vs zero-shot | Cache purity (end) | Verdict |
|---|---|---|---|---|---|---|---|
| `ramen32` | 24,831 of 75,000 | 33.11 | — | — | 7,211 / 2,846 | 32.2% | baseline |
| `wrong_only` (oracle) | 24,226 | 32.30 | −0.81 (−605 img) | −0.73 | 6,823 / 3,063 | 3.7% | **hurts** |
| `random_skip` | 24,771 | 33.03 | −0.08 (−60) | — | 7,183 / 2,878 | 31.4% | — |
| `wrong_only_self` (oracle) | 24,472 | 32.63 | −0.48 (−359) | −0.42 | 6,823 / 2,817 | 3.7% | null (negative) |
| `random_skip_self` | 24,790 | 33.05 | −0.06 (−41) | — | 7,169 / 2,845 | 31.4% | — |

Split by zero-shot correctness (pooled accuracy):

| Arm | on zero-shot-right (20,467) | on zero-shot-wrong (54,533) |
|---|---|---|
| `ramen32` | 86.09 | 13.22 |
| `wrong_only` | 85.03 | 12.51 |
| `wrong_only_self` | 86.24 | 12.51 |

Voronoi cells (warm images, cache before the batch is written): the cache's 1-NN prediction is right for 15.4%
(`ramen32`) vs 8.7% (`wrong_only`); zero-shot is right for 26.9% of the same images.

**Why it should have helped / what happened.** The idea: once every class has a cell, add points only where the
classifier fails, so the cache covers the error regions. What happened: (1) the cache becomes almost all confusers. Queue
$c$ holds images *mistaken* for $c$ (purity 32% → 3.7%), and the 1-NN accuracy of the cache halves. Errors are fixed
*less* often (13.22 → 12.51% of zero-shot-wrong images), in both oracle arms. (2) Without its own entry, a skipped
(correct) image loses protection (86.09 → 85.03%). Keeping it (`_self`) removes that part (86.24%), which leaves −0.48.
The random control shows the count of skipped writes is harmless (−0.08). It is *which* images are skipped that hurts.
Both parts of my pre-registered prediction held on ImageNet-C.

### EuroSAT (warm-up rule `all`, gate on at image 400; floor 1.65)

Gate on for 26,600 of 27,000 (98.5%); 12,779 (47.3%) skipped. The cache never fills (K = 7,500 per class).

| Arm | Correct | Acc | vs `ramen32` | vs control | Fixed / broken | Purity (end) | Verdict |
|---|---|---|---|---|---|---|---|
| `ramen32` | 16,865 of 27,000 | 62.46 | — | — | 4,962 / 1,074 | 48.1% | baseline |
| `wrong_only` (oracle) | 14,011 | 51.89 | −10.57 (−2,854 img) | −11.61 | 3,449 / 2,415 | 1.4% | **hurts** |
| `random_skip` | 17,147 | 63.51 | +1.04 (+282) | — | 5,277 / 1,107 | 48.2% | — |
| `wrong_only_self` (oracle) | 14,717 | 54.51 | −7.96 (−2,148) | −8.68 | 3,522 / 1,782 | 1.4% | **hurts** |
| `random_skip_self` | 17,061 | 63.19 | +0.73 (+196) | — | 5,129 / 1,045 | 48.2% | — |

Zero-shot-right (12,977) / zero-shot-wrong (14,023) pooled accuracy: `ramen32` 91.72 / 35.38, `wrong_only` 81.39 / 24.60,
`wrong_only_self` 86.27 / 25.12, `random_skip` 91.47 / 37.63. Cache 1-NN accuracy 47.8% → 26.7%.

### CIFAR-10-C (warm-up rule `all`, gate on at image 100; floor 0.30)

Gate on for 149,900 of 150,000; 91,937 (61.3%) skipped. The cache never fills (K = 7,500 per class).

| Arm | Correct | Acc | vs `ramen32` | vs control | Fixed / broken | Purity (end) | Verdict |
|---|---|---|---|---|---|---|---|
| `ramen32` | 108,889 of 150,000 | 72.59 | — | — | 25,198 / 8,307 | 64.9% | baseline |
| `wrong_only` (oracle) | 100,727 | 67.15 | −5.44 (−8,162 img) | −4.44 | 20,749 / 12,020 | 0.1% | **hurts** |
| `random_skip` | 107,381 | 71.59 | −1.01 (−1,508) | — | 25,536 / 10,153 | 62.1% | — |
| `wrong_only_self` (oracle) | 105,341 | 70.23 | −2.37 (−3,548) | −1.78 | 20,812 / 7,469 | 0.1% | **hurts** |
| `random_skip_self` | 108,013 | 72.01 | −0.58 (−876) | — | 24,432 / 8,417 | 62.1% | — |

Zero-shot-right (91,998) / zero-shot-wrong (58,002) pooled accuracy: `ramen32` 90.97 / 43.44, `wrong_only` 86.93 / 35.77,
`wrong_only_self` 91.88 / 35.88, `random_skip` 88.96 / 44.03. Cache 1-NN accuracy 55.0% → 34.6%.

**Across the three finished datasets** the pattern is the same and grows as the class count falls (10-class datasets
skip about half of all writes): the oracle arms fix *fewer* zero-shot errors than Ramen (IN-C 13.22 → 12.51, EuroSAT
35.38 → 24.60, CIFAR-10-C 43.44 → 35.77), while the random control with the same number of skipped writes does not
(+2.25 / +0.59 on zero-shot-wrong). Keeping the own entry (`_self`) recovers the zero-shot-right images (CIFAR-10-C 91.88 vs
90.97) but not the errors.

### DomainNet (warm-up rule `all`, gate on at image 69,500; floor 0.11)

Gate on for 526,506 of 596,006 (88.3%); 278,126 (46.7%) skipped. Run time 226 min for the five arms (GPU 1).

| Arm | Correct | Acc | vs `ramen32` | vs control | Fixed / broken | Purity (end) | Verdict |
|---|---|---|---|---|---|---|---|
| `ramen32` | 325,246 of 596,006 | 56.83 | — | — | 18,257 / 7,837 | 62.1% | baseline |
| `wrong_only` (oracle) | 320,252 | 55.94 | −0.90 (−4,994 img) | −0.86 | 17,155 / 11,729 | 8.8% | **hurts** |
| `random_skip` | 325,101 | 56.79 | −0.04 (−145) | — | 19,965 / 9,690 | 61.9% | — |
| `wrong_only_self` (oracle) | 323,879 | 56.63 | −0.20 (−1,367) | −0.19 | 17,176 / 8,123 | 8.8% | **hurts** |
| `random_skip_self` | 325,230 | 56.82 | −0.01 (−16) | — | 18,309 / 7,905 | 61.9% | — |

Zero-shot-right (314,826) / zero-shot-wrong (281,180) pooled accuracy: `ramen32` 97.51 / 6.49, `wrong_only` 96.27 / 6.10,
`wrong_only_self` 97.42 / 6.11, `random_skip` 96.92 / 7.10. Cache 1-NN accuracy 46.3% → 38.6%.

## Verdicts (pre-registered P1 / P2, seed 0)

| Dataset (floor) | `wrong_only` vs Ramen / vs control | `wrong_only_self` vs Ramen / vs control |
|---|---|---|
| ImageNet-C (0.54) | −0.81 / −0.73 → **hurts** | −0.48 / −0.42 → null (negative) |
| DomainNet (0.11) | −0.90 / −0.86 → **hurts** | −0.20 / −0.19 → **hurts** |
| EuroSAT (1.65) | −10.57 / −11.61 → **hurts** | −7.96 / −8.68 → **hurts** |
| CIFAR-10-C (0.30) | −5.44 / −4.44 → **hurts** | −2.37 / −1.78 → **hurts** |

**Error-only admission is a dead end, even as an oracle.** 7 of 8 calls hurt by more than the floor; the 8th is negative
within it. The random controls skip exactly as many writes per batch and stay within the floor of Ramen on all four
datasets (−0.08, −0.04, +1.04, −1.01; CIFAR-10-C's −1.01 exceeds its 0.30 floor but is 4.4 points better than the
oracle). No seeds 1–4: the screen fails everywhere.

**Why it does not make sense (measured).**
1. *The cache becomes a store of confusers.* Filing stays by zero-shot label, so after warm-up queue $c$ only receives
   images zero-shot **mistook** for $c$. Purity at the end: 3.7% / 8.8% / 1.4% / 0.1% (Ramen 32% / 62% / 48% / 65%). The
   cache's 1-NN (Voronoi-cell) prediction gets worse on every dataset (15.4 → 8.7, 46.3 → 38.6, 47.8 → 26.7, 55.0 → 34.6).
2. *The errors it targets are fixed less often, not more.* Accuracy on zero-shot-wrong images: 13.22 → 12.51,
   6.49 → 6.10, 35.38 → 24.60, 43.44 → 35.77, the same in the `_self` arm. A wrong image's neighbours are now other errors
   filed under the same wrong class, and their entropy gradients sharpen that wrong class.
3. *Correct images lose their own entry.* Without it, zero-shot-right images drop 1.1–10.3 points. Keeping it (`_self`)
   restores them to Ramen's level (86.24 vs 86.09, 97.42 vs 97.51, 91.88 vs 90.97 on IN-C / DN / C10; EuroSAT 86.27 vs 91.72
   does not fully recover). This is consistent with the own-entry top-1 bonus (`2026-12-10_wrong_alignment`).
4. *How many writes are skipped does not matter*; the random controls show that. Which ones are skipped does.

What it rules out: "a cache that covers the error regions" as a direction, *as long as entries are filed by zero-shot
label*. Untested: filing the admitted errors under their **true** label (a much stronger oracle that relabels the
cache; comparable to the RamenTrueLabel / ClassStats ORACLE results, which already show class identity is the bottleneck).
