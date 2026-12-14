"""Interpretation and glossary text for 01_loo_imagenetc.ipynb (shared with README.md)."""

INTERPRETATION = r"""## 8. Interpretation

**What the numbers say (ImageNet-C 5K, seed 0).**
- **Accuracy: null.** Leave-one-out gives 32.99% vs Ramen 33.08% (domain-averaged), **−0.09 points (−64 of 75,000
  images)**, well inside the 0.54 noise floor; 13 of 15 corruptions move by −0.16 to +0.06. Predictions differ on
  1,594 of 75,000 images (2.1%). L2 fails.
- **It trades exactly as L1 predicted, but in tiny amounts.** On zero-shot-right images Ramen alone is right on 228,
  leave-one-out alone on 69 (net −159); on zero-shot-wrong images 112 vs 207 (net +95). Median cos(update, g_ce) on
  zero-shot-right images drops +0.189 → +0.177 (L1a holds). On zero-shot-wrong images it rises +0.0384 → +0.0392
  (L1b holds formally; paired median change 0.0000, i.e. no real change).
- **Why so small: the own entry is 1 term of ~996.** With $k = 1$ the update is an equal average over ~996 non-empty
  queues, and the own entry is only one of those terms. Its share of cos(update, g_ce) in Ramen is +0.014 of +0.189 on
  zero-shot-right images (~7%) and −0.001 on zero-shot-wrong ones. The replacement entry adds back +0.002 on the
  right ones. The sign step changes on 83 of 100 images (G5) because coordinates near zero flip, but the direction
  barely moves (median change of cos step −0.0037 right / 0.0000 wrong).
- **The replacement entry.** It exists for 98–99% of the 74,465 images whose own entry was stored. It is another
  corruption of the same photo for 8,096 of 20,130 zero-shot-right images (40.2%), rising over the stream from ~12% to
  ~48%. For zero-shot-wrong images it is the same photo for 5,641 of 53,394 (10.6%) and has the query's true label for
  7,343 (13.8%). The same-photo copy then sits in the same wrong queue, so it carries the same wrong direction. L3 is
  descriptive; the paired effect on cos step is the same with or without a same-photo replacement.
- **The fix-rate-by-alignment curve is unchanged** (0.35% → 35.5% Ramen, 0.37% → 35.4% leave-one-out). Fixed images
  get their alignment from the other queues (+0.162 / +0.161 of +0.164 / +0.162) in both runs.

**What it does not say.** One seed: the −0.09 is below the floor, so its sign is not established. ImageNet-C only.
On datasets with large $k$ and $\beta > 0$ (DomainNet $k = 10$, $\beta = 5$; EuroSAT $k = 50$) the own entry has the
largest distance weight in its queue ($e^{-\beta \cdot 0} = 1$). On EuroSAT its queue is 1 of 10 (here 1 of ~996), though
it shares that queue with 49 other neighbours. Leave-one-out could matter more there; this was not tested.

**Verdict.** Null on ImageNet-C: self-retrieval is not why Ramen gains or loses there, because Ramen's equal
per-queue average dilutes the own entry to ~1/|C|. Not worth seeds 1–4. The next informative test would be EuroSAT
(|C| = 10, $\beta = 5$), where the own entry's share of the update is not diluted by ~1,000 queues."""

GLOSSARY = r"""## 9. Glossary

| Term | Meaning |
|---|---|
| active set | the entries image $i$ retrieves: top-$k$ nearest from every non-empty queue |
| own entry | image $i$'s own (feature, entropy gradient) entry, written to $\mathcal M_{\hat y_i}$ before retrieval |
| leave-one-out (j ≠ i) | the active set of image $i$ excludes its own entry; the queue's next-nearest entry takes its slot |
| replacement entry $r(i)$ | that next-nearest entry of the zero-shot queue ($k = 1$) |
| same photo | ImageNet-C holds each of 5,000 photos under 15 corruptions; same `sample_idx`, other corruption |
| $g^{CE}$ | ORACLE: gradient of the cross-entropy toward the true label at $\theta_0$ (measurement only) |
| cos step | $\cos(\operatorname{sign}\hat g_i, g^{CE}_i)$: > 0 means Ramen's step lowers the true-class loss (first order) |
| control | $\cos(\hat g_i, g^{CE}_{i'})$ with $i'$ another image of the batch: the alignment any image gets |
| fixed / broken | zero-shot wrong → adapted right / zero-shot right → adapted wrong |
| fp16 freeze | Ramen's fp16 priority counter saturates after ~65.5k inserts; full queues then stop accepting entries, so late images are not stored and cannot retrieve themselves |
| noise floor | 2 × (max − min) of Ramen's domain-averaged accuracy over seeds 0–4 (ImageNet-C: 0.54) |
| domain-averaged accuracy | mean of the 15 per-corruption accuracies |
"""
