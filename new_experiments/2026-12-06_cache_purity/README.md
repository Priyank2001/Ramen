# How pure is Ramen's active set on ImageNet-C? (2026-12-06)

**Question.** When Ramen's final prediction is wrong, how many of the entries in the image's active set (the memory
entries retrieved for its update) really belong to the image's true class? How does that compare with right
predictions and with all images? Two readings:
1. **Same-label share**: entry's true label = query's true label.
2. **Correctly filed share** (classic purity): entry's filed class = its own true label.

Descriptive: `RamenPurity` gives Ramen's exact predictions (75,000 of 75,000 identical, all 5 seeds). True labels are read
only after retrieval, for the log.

## Files

| File | Job |
|---|---|
| `purity_methods.py` | `RamenPurity(RamenActive)`: Ramen (`active_set: all`) plus a per-query purity log (labels used only in the log) |
| `registry.py`, `experiment.py` | local method lookup + harness hook (no edits to `src/`, `cfg/`); `SEEDS`, `RUN`, `CFG` |
| `run_purity.py` | `smoke <dir>` (3,000 images, == Ramen) and `run <seeds...>` (full runs, prints the == Ramen check) |
| `analysis.py` | `PurityRun` (per-image frame per seed), `by_group`/`summary`, `composition_by`, `within_domain_gap`, `true_queue_fix`, `pick` |
| `plots.py` | dot plot by group, weight-composition bars, stream lines, broken/fixed gallery |
| `make_notebook.py` | writes `01_cache_purity_imagenetc.ipynb` |
| `01_cache_purity_imagenetc.ipynb` | results notebook (data, sanity, tables, figures, gallery, interpretation, glossary) |
| `logs/run.log` | the 5-seed run |

Outputs: `../results/ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s{0..4}_purity_ramen{.pkl,_stats.pkl}`.

Run:
```bash
CUDA_VISIBLE_DEVICES=2 python run_purity.py smoke /tmp/purity_smoke
CUDA_VISIBLE_DEVICES=2 setsid nohup python run_purity.py run 0 1 2 3 4 > logs/run.log 2>&1 < /dev/null &   # ~11 min/seed
python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace 01_cache_purity_imagenetc.ipynb
```

## Math

Ramen (unchanged): write $(z_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$ before retrieval. Then the active set is
$\mathcal A_i = \bigcup_{c\in C_i}\mathcal N^c_k(z_i)$, $C_i$ = the non-empty queues. The update is
$\hat g_i = \frac{1}{|C_i|}\sum_{j\in\mathcal A_i} w_{ij} g_j$ with $w_{ij} = e^{-H_j}e^{-\beta d_{ij}}$. Then one step
$\theta_i = \theta_0 - \eta\,\mathrm{sign}(\hat g_i)$, predict, reset. ImageNet-C: $K = 75$, $k = 1$, $\beta = 0$, $\eta = 0.01$.

Logged (true labels $y$, description only), with $\mathcal A_i^- = \mathcal A_i\setminus\{i\}$ (the own entry is always
retrieved when $k = 1$, $\beta = 0$):
- $f^{\text{match}}_i = |\{j\in\mathcal A_i^-: y_j = y_i\}|/|\mathcal A_i^-|$, and $s^{\text{match}}_i$ = the same as a weight share
  (`n_match_ns`, `w_match_ns`).
- $f^{\text{clean}}_i = |\{j\in\mathcal A_i^-: \hat y_j = y_j\}|/|\mathcal A_i^-|$, and $s^{\text{clean}}_i$ as a weight share
  (`n_clean_ns`, `w_clean_ns`).
- own-entry weight share $\omega_i$ (`self_w`).
- the entry from the true-class queue (`trueq_n`, `trueq_match`) and from the queue of Ramen's final prediction (`predq_id`, `predq_match`).
- the top-4 same-label entry ids (`match_ids`, for pictures and the same-photo split).

## Results (seeds 0–4, mean ± std over seeds; 75,000 images per seed)

| | Ramen wrong (50,230) | Ramen right (24,770) | all |
|---|---|---|---|
| entries in the active set | 972 | 975 | 973 |
| same-label entries (excl. own) | 2.33 (0.24%) | 2.14 (0.22%) | 2.27 (0.23%) |
| same-label share of weight | 0.26% | 0.26% | 0.26% |
| ≥ 1 other image of the true class | 85.18 ± 0.20% | 80.32 ± 0.28% | 83.57 ± 0.19% |
| correctly filed, fraction of entries | 21.46 ± 0.31% | 23.29 ± 0.30% | 22.06 ± 0.31% |
| correctly filed, share of weight | 50.94 ± 0.77% | 54.20 ± 0.68% | 52.02 ± 0.74% |
| own-entry weight share | 0.12% | 0.43% | 0.22% |

Per-image std: same-label 0.19 points (count) / 0.39 (weight), correctly filed 3.9–4.2 / 7.4–7.7.

- Gap right − wrong, correctly-filed weight: **+3.25 ± 0.20** pooled (5/5 seeds), **+1.76 ± 0.10** within corruptions (15/15).
  Same-label share: −0.020 ± 0.001 (wrong images have slightly *more*).
- By transition (same-label weight share): fixed 0.36%, broken 0.23%, both right 0.21%, both wrong 0.26%.
- 36% of same-label entries are the **same photo** under another corruption.
- Zero-shot-wrong images, entry from the true-class queue:

  | what the entry is | images | Ramen fix rate |
  |---|---|---|
  | not a real member of the class | 33,999 | 10.29 ± 0.18% |
  | a real member of the class | 20,541 | 17.95 ± 0.22% |
  | … the same photo, other corruption | 5,845 | 25.50 ± 0.72% |
  | … a different photo of the class | 10,470 | 14.43 ± 0.17% |

  The same-photo / different-photo split covers only the images with ≤ 4 same-label entries (all of them are logged), so the
  two rows do not add up to 20,541.

## Why it looks like this

- *Expectation if purity drove the outcome:* wrong predictions would sit on visibly less pure active sets.
  *What happened:* the same-label share is ~0.25% for both, and the correctly-filed share differs by 1.8 points of weight
  within corruptions against a per-image std of ~7.5. With $k = 1$ and 1,000 queues, every update averages ~973 entries,
  > 99% from other classes. The step is a memory-wide direction, not a class vote, so whether the 2 same-label entries are
  there barely matters. This matches the earlier dead ends: purity never bought accuracy (RamenClean, true-label filing).
- The one image-level association is the entry from the true-class queue (17.95 vs 10.29% fixed). A third of it is
  the same-photo leak already seen in the label-value oracle. It is correlational: an easier image is both more likely to have a real
  neighbour in its class queue and more likely to be fixed.

**Verdict.** Purity does not separate Ramen's right and wrong predictions on ImageNet-C (descriptive; no method claimed).
Lead: test causally whether the true-class-queue effect survives once same-photo copies are hidden (`exclude_groups`).
