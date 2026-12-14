# 2026-12-09 — Does `dist_keep` hold out on EuroSAT?

**Question.** `dist_keep` keeps, for each query, only the 31.3% of class queues whose nearest entry is closest to the query. It passed on ImageNet-C (+0.71 ± 0.16; +0.60 ± 0.15 without twins) and held out on DomainNet (+0.17 ± 0.02, 5/5 seeds, floor 0.08). This run tests it unchanged on EuroSAT (10 classes, single domain, 27,000 images).

## Pre-registered (2026-12-09, written before any run of this folder)

**Method, applied unchanged.**
- **Keep share:** q = 0.31267502 (frozen; the kept share of `dom_weight`, ImageNet-C seed 0).
- **Everything else** comes from `cfg/EuroSAT/Ramen.yaml`: capacity 7500, k = 50 entries per queue, β = 5, SignSGD lr 0.01.
- **Queue-level rule:** a kept queue contributes all k of its entries, as in DomainNet; with 10 classes, ⌈0.3127 × 10⌉ = 4 queues are kept per query once all queues are non-empty.

**Runs.** EuroSAT, all 27,000 images, CLIP ViT-B/16, mixed stream, batch 100, this A5000 server, seeds 0–4:
- `Ramen` (each seed)
- `dist_keep` (each seed)
- `NoAdapt` (seed 0; identical across seeds)
- `dk_off` (smoke only: `keep_nearest_queues` unset, must equal Ramen on 100.00% of images)

**Floor.** 2 × (max − min) of this server's Ramen over seeds 0–4 (for reference, 1.65 in `2026-12-09_eurosat_blend` and 1.51 on the 3090 server).

**Test (one).** $G = \text{dist\_keep} - \text{Ramen}$, paired by seed.
- **Holds out** if mean G over seeds 0–4 > floor.
- **Hurts** if mean G < −floor.
- **Null** otherwise.

## Results (seeds 0–4, run 2026-12-09)

`dk_analyse.py` writes `results/summary.csv` and `results/per_domain.csv`.

**Data and sanity checks:**
- EuroSAT: 27,000 images, 1 domain (`satellite`), 10 classes, CLIP ViT-B/16, mixed stream.
- NoAdapt (seed 0): 48.05%.
- Smoke: `dk_off` == Ramen on 200 of 200 images (100.00%).
- Ramen seeds 0–4 (62.46, 62.31, 62.39, 62.63, 61.80) match `2026-12-09_eurosat_blend` exactly.

| seed | Ramen | `dist_keep` | G | agreement with Ramen | fixed | broken |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 62.46 | 59.87 | −2.59 | 23,446 (86.84%) | 693 | 1,392 |
| 1 | 62.31 | 59.25 | −3.06 | 23,250 (86.11%) | 670 | 1,497 |
| 2 | 62.39 | 59.55 | −2.84 | 23,350 (86.48%) | 632 | 1,399 |
| 3 | 62.63 | 59.36 | −3.26 | 23,245 (86.09%) | 658 | 1,539 |
| 4 | 61.80 | 59.33 | −2.47 | 23,566 (87.28%) | 678 | 1,344 |
| **mean ± std** | **62.32** | **59.47** | **−2.84 ± 0.33** (0/5 > 0) | **86.56%** | **666** | **1,434** |

**Floor** (this server) = 2 × (62.63 − 61.80) = **1.65**.

**Mechanism counts:**
- Kept 4.0 of 10.0 non-empty queues per query (40.1%).
- `dist_keep` fixes an average of 666 errors per seed but breaks 1,434 correct predictions (net −768 images).

### Verdict

**`dist_keep` HURTS on EuroSAT: −2.84 ± 0.33, 0/5 seeds positive, floor 1.65.**
