# 2026-12-09 — Are the β = 5 / `dist_keep` gains on ImageNet-C a same-photo artefact?

**Question.** ImageNet-C 5K holds 5,000 photos, each under all 15 corruptions (75,000 images). Its `sample_idx` is the photo: 15 copies each, one label per photo.

A query can therefore retrieve its photo's other copies ("twins"). Twins carry label-free entropy gradients, so this is not label leakage. It is a benchmark artefact, though: streams without duplicates have no twins. Those include ImageNet-R/A/Sketch, DomainNet and real deployment.

Sharper distance weighting (β = 5) and nearest-queue filtering (`dist_keep`) could gain simply by up-weighting twins. Both passed seeds 0–4 (`../2026-12-08_domain_oracle/`, "Seeds 0–4"):
- β = 5: +0.59 ± 0.03
- `dist_keep`: +0.71 ± 0.16

**Offline evidence (before any run of this folder; seed-0 logs, top-8 support entries per query).**

Logged twin weight:

| run | twin weight (mean) | queries with a twin in the top 8 |
|---|---:|---:|
| Ramen (`dom_off`) | 0.01% | 0.6% |
| β = 5 | 0.07% | 3.4% |
| `dist_keep` | 0.12% | 2.9% |
| β = 20 | — | 15.6% |

The query's **own** entry gets more weight as β rises: 0.06% → 5.8% (β = 5) → 94.5% (β = 20).

The top 8 hold only 13–29% of the support weight at β ≤ 5, so unlogged twins are bounded only loosely, at ≤ 8.5% (β = 5) and ≤ 14.3% (`dist_keep`). The offline logs cannot settle the question, which is why the causal runs below are needed.

## Pre-registered (2026-12-09, written before any run of this folder)

**Intervention** (`RamenPhotoExclusion`). Same as the domain_oracle runs, except that a query never retrieves another copy of its own photo; Ramen then takes the nearest non-twin entry of each queue. The query's own entry stays.

**Runs.** Seed 0, ImageNet-C 5K, ViT-B/16, mixed stream, this A5000 server:
- `Ramen_xp`
- `beta5_xp` (β = 5)
- `dist_keep_xp` (q = 0.31267502, frozen)

**References.** The cached twin-allowed runs of the same seed and stream: Ramen 33.11, `beta5` 33.70, `dist_keep` 33.70. **Floor:** 0.54.

**Tests**, for m ∈ {`beta5`, `dist_keep`}, with $G = m - \text{Ramen}$ (seed 0: +0.59 for both) and $G_{xp} = m_{xp} - \text{Ramen}_{xp}$:
- **Not a twin artefact** if $G_{xp} > 0.54$: the gain still clears the floor with no twins anywhere.
- **Twin artefact** if $G_{xp} < G - 0.54$ (that is, < +0.05): excluding twins removes more than a floor's worth of the gain.
- **Otherwise inconclusive:** run seeds 1–4 of the `_xp` runs and apply the same rules to the seed means.
- **Reported, not a test:** $\text{Ramen}_{xp} - \text{Ramen}$, i.e. how much Ramen itself owes to twins.

**Prediction (not a test):** not a twin artefact. The offline logs show the extra weight going to the query's own entry, not to twins.

## Math

Ramen in ImageNet-C settings (k = 1, shared notation):

$$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i} e^{-H_{j^*_c}} e^{-\beta d_{i j^*_c}} g_{j^*_c},\qquad j^*_c(i) = \arg\min_{j \in Q_c} d_{ij}.$$

The `_xp` runs replace $Q_c$ with $Q_c \setminus T_i$, where $T_i = \{j : \mathrm{photo}(j) = \mathrm{photo}(i),\ j \ne i\}$. A queue with $Q_c \subseteq T_i$ is dropped from $C_i$. `dist_keep` computes its nearest-queue threshold on the same masked distances.
- **Photo ids:** `sample_idx` from the cached run's stream order, which the benchmark defines. No class labels are used.
- **Config:** `photo_groups: sample_idx`. The setting `unique` masks nothing and is the sanity check (`xp_check` must equal Ramen on 100.00% of images).

## Files

| File | Job |
|---|---|
| `pl_methods.py` | `RamenPhotoExclusion` (subclass of `RamenDomainOracle`; `aggregate` and `_nearest_threshold` copied with the twin mask, header gives the source) |
| `pl_registry.py` | local method registry |
| `pl_configs.py` | runs, frozen q, floor |
| `pl_experiment.py` | `PhotoLeakExperiment`: domain_oracle's harness, reads its cached baselines, writes `_xp` runs here; `twin_check`, `twin_weight`, `photo_log` |
| `pl_analyse.py` | verdicts: `pl_analyse.py 0` (one seed), `pl_analyse.py --seeds` (seed means) |
| `run_photo_leak.py` | CLI (`--smoke`: `xp_check` == Ramen, no twin in any `_xp` support) |
| `results/`, `smoke/`, `logs/` | caches and logs |

## Seed 0 (run 2026-12-09)

**Sanity checks:**
- Smoke: `xp_check` == Ramen on 3,000 of 3,000.
- Full runs: no `_xp` run logs any twin weight.
- How often the mask changed Ramen's own choice: in 50.1% of queries, about 0.80 queues per query would otherwise have contributed a twin (5.60 twins sit in the cache per query).

| run | with twins | twins excluded | agreement with the twin-allowed run |
|---|---:|---:|---:|
| Ramen | 33.11 | 33.06 (−0.05) | 74,214 of 75,000 (98.95%) |
| `beta5` | 33.70 (G = +0.59) | 33.55 (G_xp = +0.49, 83% retained) | 74,233 (98.98%) |
| `dist_keep` | 33.70 (G = +0.59) | 33.52 (G_xp = +0.46, 79% retained) | 73,750 (98.33%) |

- **Verdict (seed 0): inconclusive** for both. G_xp lies between +0.05 and 0.54, so, as pre-registered, seeds 1–4 of the `_xp` runs were launched on 2026-12-09.
- **Ramen owes almost nothing to twins** (−0.05).
- **What exclusion changes:** 1–2% of predictions. It removes 17–21% of the seed-0 gain, all within one seed. Whether that drop is real or just per-run noise is what the seeds decide.

## Seeds 0–4 (run 2026-12-09; the pre-registered follow-up)

`pl_analyse.py --seeds` writes `results/seeds_gains.csv`; per-seed verdicts come from `pl_analyse.py <seed>`. The sanity checks held on every seed:
- No `_xp` run logged any twin weight.
- The mask changed Ramen's nearest entry in 50.0–50.2% of queries, about 0.80 queues per query.
- Agreement with the twin-allowed run: Ramen 98.95–99.03%, `beta5` 98.91–98.98%, `dist_keep` 98.27–98.33% (of 75,000 images).

Accuracy (%) with twins excluded. Twin-allowed numbers are in `../2026-12-08_domain_oracle/results/seed_summary.csv`.

| seed | Ramen_xp (vs Ramen) | `beta5_xp` | G_xp | G | `dist_keep_xp` | G_xp | G |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 33.06 (−0.05) | 33.55 | +0.49 | +0.59 | 33.52 | +0.46 | +0.59 |
| 1 | 33.10 (−0.06) | 33.60 | +0.50 | +0.54 | 33.52 | +0.41 | +0.50 |
| 2 | 32.96 (−0.07) | 33.54 | +0.57 | +0.63 | 33.61 | +0.65 | +0.78 |
| 3 | 32.87 (−0.07) | 33.39 | +0.51 | +0.59 | 33.65 | +0.78 | +0.87 |
| 4 | 32.85 (−0.08) | 33.40 | +0.55 | +0.58 | 33.53 | +0.68 | +0.80 |
| **mean ± std** | **−0.07 ± 0.01** | | **+0.52 ± 0.03** | +0.59 ± 0.03 | | **+0.60 ± 0.15** | +0.71 ± 0.16 |

Pre-registered rules applied to the seed means (floor 0.54; the twin-artefact threshold is G − 0.54):

| method | G_xp | seeds with G_xp > 0 | seeds with G_xp > 0.54 | share of gain kept | gain lost to exclusion (G − G_xp) | verdict |
|---|---:|---:|---:|---:|---:|---|
| `beta5` | +0.52 ± 0.03 | 5/5 | 2/5 | 89% | 0.07 ± 0.03 (5/5 > 0) | **inconclusive**: below the floor by 0.02, far above the artefact threshold (+0.05) |
| `dist_keep` | +0.60 ± 0.15 | 5/5 | 3/5 | 84% | 0.11 ± 0.02 (5/5 > 0) | **not a twin artefact** |

### Why it makes sense or not

- **Why twins could have carried the gain:** both variants concentrate weight on the nearest cache entries, and on ImageNet-C a photo's other corrupted copies are often the nearest.
- **What happened:** removing twins costs every run a small, steady amount:
  - Ramen −0.07
  - `beta5` −0.07 more than Ramen loses
  - `dist_keep` −0.11 more than Ramen loses

  So twins help a little (each loss is 5/5 seeds negative). But the loss is a fifth of the floor, and 84–89% of each gain survives with no twins anywhere. That fits the offline logs: the extra weight under β = 5 goes mostly to the query's own entry (5.8% of support weight on average), not to twins.
- **Not measured:** why the query's own entry helps. This is one benchmark; a duplicate-free stream (ImageNet-R/A/Sketch, DomainNet) would test the variants without any twin question.

### Verdicts

- **`dist_keep`: works without twins.** G_xp = +0.60 > 0.54 over seeds 0–4 (3/5 seeds clear individually).
- **β = 5: inconclusive as pre-registered.** The twin-free gain is +0.52 ± 0.03, 5/5 positive but 0.02 below the floor. It is clearly not a twin artefact (the threshold for that was +0.05). The strict reading is that β = 5 has no floor-clearing gain once twins are excluded.
- **Ramen itself owes −0.07 ± 0.01 to twins.** That is small but consistent across seeds.
