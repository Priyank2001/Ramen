# 2026-12-09 — Does `dist_keep` hold out on DomainNet?

**Question.** `dist_keep` keeps, for each query, only the 31.3% of class queues whose nearest entry is closest to the query. On ImageNet-C it beats Ramen by +0.71 ± 0.16 over seeds 0–4:
- 5/5 seeds positive; floor 0.54 (`../2026-12-08_domain_oracle/`, "Seeds 0–4").
- +0.60 ± 0.15 survives with same-photo twins excluded (`../2026-12-09_photo_leak/`).

ImageNet-C is where the keep share q was set. DomainNet has none of ImageNet-C's duplicate photos, and no setting of `dist_keep` was tuned on it. This run is the held-out test.

## Pre-registered (2026-12-09, written before any run of this folder)

**Method, applied unchanged.**
- **Keep share:** q = 0.31267502 (frozen; the kept share of `dom_weight`, ImageNet-C seed 0).
- **Everything else** comes from `cfg/DomainNet/Ramen.yaml`: capacity 300, k = 10 entries per queue, β = 5, SignSGD lr 0.01.
- **One ambiguity, resolved here:** on ImageNet-C, k = 1, so "keep the nearest queues" and "keep entries within the distance of the ⌈q·n⌉-th nearest queue" are the same rule. With k = 10 they differ. The run uses the rule as stated and named: **queue-level**. A kept queue contributes all k of its entries, exactly as in Ramen; a dropped queue contributes nothing. The entry-level reading is not run.

**Runs.** DomainNet, all 596,006 images, CLIP ViT-B/32, mixed stream, batch 100, this A5000 server, seeds 0–4:
- `Ramen` (each seed)
- `dist_keep` (each seed)
- `NoAdapt` (seed 0; identical across seeds)
- `dk_off` (smoke only: `keep_nearest_queues` unset, must equal Ramen on 100.00% of images)

**Floor.** 2 × (max − min) of this server's Ramen over seeds 0–4, domain-averaged accuracy. For reference, the 3090 value is 0.11.

**Test (one).** $G = \text{dist\_keep} - \text{Ramen}$, domain-averaged, paired by seed.
- **Holds out** if mean G over seeds 0–4 > floor.
- **Hurts** if mean G < −floor.
- **Null** otherwise.

**Reported, not tests:**
- G ± std and how many seeds are positive
- per-domain G
- sample-weighted G
- kept queues per query (count and share)
- agreement with Ramen

**Prediction (not a test): null.** DomainNet's Ramen already uses β = 5. On ImageNet-C, β = 5 alone gave +0.59 and agreed with `dist_keep` on about 75% of predictions, so part of what `dist_keep` adds may already be in this baseline. Distance-sharpening also helped little elsewhere on DomainNet: T3 gave only +0.24.

## Math

Ramen (shared notation; DomainNet: k = 10, β = 5). For query $i$ with feature $z_i$ and non-empty class queues $Q_c$:

$$\hat g_i = \frac{\sum_{c\in C_i} a_{ic} \sum_{j\in N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j}{\sum_{c\in C_i} a_{ic}},\qquad a_{ic}=1,$$

where $N_k^c(z_i)$ is the k entries of $Q_c$ nearest $z_i$, and $d_{ij}=\lVert z_i - z_j\rVert_2$.

`dist_keep` (queue-level) changes only $a_{ic}$:

$$\delta_{ic} = \min_{j\in Q_c} d_{ij},\qquad r_i = \text{the } \lceil q\,|C_i|\rceil\text{-th smallest of } \{\delta_{ic}\}_{c\in C_i},\qquad a_{ic} = \mathbb 1[\delta_{ic} \le r_i].$$

Kept queues keep all k entries with Ramen's weights. No labels are used.

| Symbol | Code | Config key / value |
|---|---|---|
| $q$ | `RamenNearestQueues.keep_share` | `keep_nearest_queues: 0.31267502` (unset = Ramen) |
| $\delta_{ic}$, $r_i$ | `RamenNearestQueues.queue_distances`, `aggregate` | — |
| $k$, $\beta$ | `cfg['topk']`, `self.beta` | 10, 5 (`cfg/DomainNet/Ramen.yaml`) |

## Files

| File | Job |
|---|---|
| `dk_methods.py` | `RamenNearestQueues(RamenActive)`: queue-level nearest-queue filter; unset = RamenActive's own `aggregate` |
| `dk_registry.py` | local method registry (also exposes `RamenDomainOracle` for the k = 1 equivalence check) |
| `dk_configs.py` | runs, frozen q, data root |
| `dk_experiment.py` | `DistKeepExperiment`: harness wrapper, accuracy (domain-avg and sample-weighted), per-domain table, kept-queue log |
| `run_dist_keep.py` | CLI: `run_dist_keep.py DomainNet <seeds> [--smoke]` |
| `check_k1.py` | ImageNet-C smoke: with k = 1, `RamenNearestQueues` must equal domain_oracle's `keep_nearest` on 100.00% of images |
| `dk_analyse.py` | floor, the test, reported quantities; writes `results/summary.csv` |
| `results/`, `smoke/`, `logs/` | caches and logs |

## Results (seeds 0–4, run 2026-12-09)

`dk_analyse.py` writes `results/summary.csv` and `results/per_domain.csv`.

**Data and sanity checks:**
- The stream has 596,006 images over 6 domains and 345 classes.
- NoAdapt (seed 0): 55.37 domain-averaged, 52.82 sample-weighted. That matches the 3090 value.
- Smoke: `dk_off` == Ramen on 1,200 of 1,200 images.
- `check_k1.py`: on ImageNet-C, `dist_keep` == domain_oracle's `keep_nearest` on 3,000 of 3,000 images.
- Each seed's two runs see the same stream.
- Runs took 43 min (Ramen) and 50 min (`dist_keep`); peak GPU 10.2 GB.

| seed | Ramen | `dist_keep` | G | G, sample-weighted | agreement with Ramen |
|---|---:|---:|---:|---:|---:|
| 0 | 56.79 | 56.95 | +0.15 | +0.10 | 541,207 (90.81%) |
| 1 | 56.80 | 56.96 | +0.16 | +0.12 | 540,303 (90.65%) |
| 2 | 56.83 | 57.03 | +0.20 | +0.15 | 539,890 (90.58%) |
| 3 | 56.79 | 56.97 | +0.18 | +0.13 | 541,532 (90.86%) |
| 4 | 56.82 | 57.00 | +0.17 | +0.10 | 541,089 (90.79%) |
| **mean ± std** | | | **+0.17 ± 0.02** (5/5 > 0) | +0.12 ± 0.02 | 90.74% |

**Floor** (this server) = 2 × (56.83 − 56.79) = **0.08**. G also clears the 3090 floor of 0.11.

**Mechanism counts:**
- Kept 108.5 of 344.7 non-empty queues per query (31.5%).
- Per seed, `dist_keep` fixes 6,847–7,174 of Ramen's errors and breaks 6,244–6,335 of its correct predictions. The mean is 7,009 fixed vs 6,277 broken, a net +732 images (0.12% of 596,006).

Per domain (seed means):

| domain | images | Ramen | `dist_keep` | G | seeds > 0 |
|---|---:|---:|---:|---:|---:|
| clipart | 48,833 | 69.36 | 69.61 | +0.26 ± 0.04 | 5/5 |
| infograph | 53,201 | 44.91 | 45.14 | +0.23 ± 0.03 | 5/5 |
| painting | 75,759 | 65.65 | 65.88 | +0.23 ± 0.05 | 5/5 |
| quickdraw | 172,500 | 17.65 | 17.61 | −0.03 ± 0.07 | 1/5 |
| real | 175,327 | 82.27 | 82.38 | +0.11 ± 0.03 | 5/5 |
| sketch | 70,386 | 61.01 | 61.26 | +0.25 ± 0.01 | 5/5 |

### Why it makes sense or not

- **Why it should help.** Ramen averages one gradient per non-empty class queue, so on DomainNet about 345 queues each get equal say (a_ic = 1). Most of those queues sit far from the query. Keeping the nearest third makes the update depend on the queues closest to the query, and does so without labels.
- **What happened.**
  - The gain is real but small: +0.17 against a floor of 0.08 (domain-averaged). That is about a quarter of the ImageNet-C gain (+0.71).
  - Underneath, the filter changes many predictions in both directions: about 9.3% change, and fixes exceed breaks by only 11%.
  - Five of six domains gain +0.11 to +0.26 on 5/5 seeds. Quickdraw, the domain where zero-shot is weakest (17.6%), does not gain.
  - The sample-weighted gain (+0.12) is smaller than the domain-averaged one because quickdraw and real make up 58% of the images.
- **What the prediction got wrong.** I predicted null, on the grounds that DomainNet's Ramen already uses β = 5. Queue selection evidently adds something beyond β's soft down-weighting. This fits ImageNet-C, where `dist_keep` and β = 5 disagreed on about 25% of predictions.
- **Not measured:**
  - Why quickdraw does not gain. A hypothesis: its nearest queues are as unreliable as its zero-shot labels.
  - Whether `dist_keep` stacks with T3 (+0.24 on DomainNet).
  - The entry-level reading of the rule.

### Verdict

**`dist_keep` holds out on DomainNet: +0.17 ± 0.02, 5/5 seeds, floor 0.08.** That passes the pre-registered test. The effect is about a quarter of the ImageNet-C size, and is smaller than T3's +0.24 on the same dataset.
