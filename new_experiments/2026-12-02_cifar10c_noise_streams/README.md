# 2026-12-02 — CIFAR-10-C corruption groups: independent vs sequential vs mixed streams

Part 1 (below, first): the three noise corruptions (`01_noise_streams.ipynb`). Part 2: blur, weather, digital
(`02_corruption_groups.ipynb`), see [Part 2](#part-2--blur-weather-digital-groups).

**Paper check.** Ramen (Bao et al., CVPR 2026, arXiv 2604.21728) Table 1 / Table 5 report CIFAR-10-C per-corruption accuracy
"under mixture of 15 corruptions": **one shuffled stream of all 150,000 images, broken down by corruption**. These are
not independent runs and not sequential runs. The paper's "single-domain" setting (Fig. 2, App. C.3, reset per corruption) is shown only as a
15-corruption average, and no sequential/continual protocol is run. Our cached harness run reproduces Table 1 (seed 0 noise
60.84 / 63.14 / 56.27 vs paper 61.0 / 63.3 / 56.0).

**Experiment.** Ramen (paper config, ViT-B/32, B = 100) on gaussian/shot/impulse noise (30,000 images), seeds 0–4, under
four protocols, plus the paper's 15-corruption mixed stream as reference. Pre-registered in `PREREGISTRATION.md`.

## Results (accuracy %, mean ± s.d. over seeds 0–4; NoAdapt 38.66 / 42.59 / 42.75, avg 41.33)

| Protocol | Gaussian | Shot | Impulse | Noise avg | Floor (avg) |
|---|---|---|---|---|---|
| independent (reset per corruption) | 61.53 ± 0.34 | 62.10 ± 0.23 | 55.86 ± 0.32 | 59.83 ± 0.14 | 0.71 |
| seq_GSI (G → S → I, no reset) | 61.53 ± 0.34 | **64.00 ± 0.15** | 56.07 ± 0.30 | **60.53 ± 0.12** | 0.62 |
| seq_ISG (I → S → G, no reset) | 60.98 ± 0.09 | 62.32 ± 0.20 | 55.86 ± 0.32 | 59.72 ± 0.16 | 0.82 |
| mixed_noise (30,000 shuffled) | 61.46 ± 0.45 | 63.45 ± 0.26 | 56.05 ± 0.13 | 60.32 ± 0.21 | 1.03 |
| mixed_15 (paper protocol) | 60.78 ± 0.20 | 63.11 ± 0.20 | 56.03 ± 0.29 | 59.97 ± 0.13 | 0.65 |

Paired differences (floor = 2 × range of the second protocol; net = fixed − broken images per seed, of 10,000):

| Comparison | Gaussian | Shot | Impulse | Noise avg |
|---|---|---|---|---|
| seq_GSI − independent | 0.00 (identical by construction) | **+1.90 ± 0.23**, 5/5, net +190 (floor 1.14) | +0.21, 5/5 (1.70) | +0.70 ± 0.09, 5/5 (0.71) |
| seq_ISG − independent | −0.55 ± 0.35, 0/5, net −55 (1.48) | +0.22, 5/5, net +22 | 0.00 (identical) | −0.11, 1/5 |
| mixed_noise − independent | −0.07, 1/5 | **+1.34 ± 0.39**, 5/5, net +134 | +0.19, 4/5 | +0.49 ± 0.15, 5/5 |
| mixed_15 − independent | −0.75 ± 0.42, 0/5, net −75 | +1.01, 5/5 (floor 1.14) | +0.17, 3/5 | +0.14, 4/5 |
| mixed_noise − mixed_15 | +0.68, 5/5 (0.96) | +0.34, 4/5 | +0.02 | +0.35 ± 0.25, 4/5 (0.65) |

fp32 vs fp16 priorities (seed 0, independent / seq_GSI / mixed_noise): identical, +0.00.

## Math

Baseline Ramen, shared notation ($z_i$ feature, $p_i$ zero-shot softmax, $\hat y_i$ prediction, $H_i$ entropy,
$g_i=\nabla_\theta H_i|_{\theta_0}$): write $(z_i,g_i,H_i,\pi_i)$ into $\mathcal M_{\hat y_i}$ (capacity $K$, lowest-$\pi$
eviction); retrieve the $k$ nearest per non-empty queue; $\hat g_i=\frac1{|C_i|}\sum_{c}\sum_{j\in\mathcal N_k^c}e^{-H_j}e^{-\beta d_{ij}}g_j$;
$\theta_i=\theta_0-\eta\,\mathrm{sign}(\hat g_i)$; predict; reset. $K=7{,}500$, $k=50$, $\beta=5$, $\eta=0.01$ (`cfg/CIFAR10C/Ramen.yaml`).

**The method is unchanged in every run; only the stream and the memory state change.** For a batch from corruption $D_m$, with $\pi$ = seeded permutation:
- independent: stream $\pi(D_1)$, reset, $\pi(D_2)$, reset, $\pi(D_3)$; $\mathcal M$ = earlier batches of $D_m$ (`tta_mode='single'`).
- sequential: $\pi(D_{\sigma 1})\|\pi(D_{\sigma 2})\|\pi(D_{\sigma 3})$, $\sigma\in\{GSI, ISG\}$; $\mathcal M$ = all earlier corruptions + earlier batches of $D_m$ (`'sequential'`).
- mixed_noise / mixed_15: $\pi(\bigcup D)$ over 3 / 15 corruptions (`'mixed'`).

No oracle terms. With 75,000 slots and 30,000 noise images, only the bird queue fills (zero-shot predicts bird for 10,561 of 30,000, 35.2%), so in practice the sequential memory keeps every earlier image.

## Why it makes sense or not, per protocol

- **seq_GSI vs independent.** *Why it should help:* capacity > one corruption's volume, so shot images can retrieve the stored gaussian entries, and gaussian and shot (Poisson) noise look alike. *What happened:* shot +1.90 (5/5, above the floor of 1.14). The gain is largest in shot's first 2,000 images (+2.63) and shrinks to +1.02 in its last 2,000, consistent with gaussian entries being diluted by shot's own. Impulse gains only +0.21. Independent shows no warm-up dip, so this is extra support from a related corruption, not a cold-start fix. **Verdict:** works for shot; the noise average is +0.70, just under the 0.71 floor.
- **seq_ISG vs independent.** *Why it differs:* impulse (salt-and-pepper) is a different pattern from Gaussian/Poisson. *What happened:* shot +0.22 after impulse; gaussian −0.55 (0/5 seeds, within the floor) when it comes last after 20,000 impulse+shot entries. **Verdict:** null; the order of corruptions matters (seq_GSI − seq_ISG avg +0.81 vs floor 0.82).
- **mixed_noise vs mixed_15 (H1).** *Why it should help:* the memory holds only noise, so retrieved support should be closer in domain. *What happened:* +0.35 ± 0.25 (4/5), within the floor of 0.65. **Verdict:** null.
- **mixed (either) vs independent.** Mixing moves accuracy from gaussian (−0.07 / −0.75) to shot (+1.34 / +1.01). The average change is ≤ 0.5. **Verdict:** shot gains with mixed_noise (above the floor); the average change is null.
- Untested: the mechanism (share of retrieved support from each corruption, e.g. via RamenLog). The "related corruption" explanation is a hypothesis.

**Pre-registered:** H2 holds exactly; H3 holds for shot, not for impulse; H1 not supported.

## Files

| File | Job |
|---|---|
| `PREREGISTRATION.md` | Paper reading, hypotheses, runs and decision rule, written before results |
| `noise_streams.py` | `CorruptionSubsetExperiment`: harness subclass with an ordered corruption subset + cache tag |
| `run_noise_streams.py` | One run per call (`<seed> <run>`); `--smoke` = the subclass reproduces the harness (3,000 of 3,000) |
| `run_queue.sh` | Detached queue, workers on GPUs 1–2 |
| `analysis.py` | Per-protocol tables and paired differences → `results/per_seed.csv`, `results/paired.csv` |
| `build_notebook.py`, `01_noise_streams.ipynb` | Write-up (executed) |
| `PREREGISTRATION_groups.md` | Part 2 hypotheses G1–G4 and decision rule, written before any blur/weather/digital result |
| `run_group_streams.py` | Part 2: one run per call (`<seed> <group> <protocol>`); `--smoke` = first corruption of seq == independent (200 of 200) |
| `run_group_queue.sh` | Part 2 detached queue (63 jobs), workers on GPUs 1–2 |
| `group_analysis.py` | `GroupResults` (per-group tables, paired differences, fixed/broken) for all 4 groups → `results/groups_*.csv` |
| `build_groups_notebook.py`, `02_corruption_groups.ipynb` | Part 2 write-up (executed) |
| `logs/` | Per-run logs, `queue.log`, `group_queue.log` |

Cached runs: `new_experiments/results/CIFAR10C_clip_vitbase32_{single_noise,sequential_noiseGSI,sequential_noiseISG,mixed_noise}_nall_bs100_s{0..4}_*.pkl` (+ `_probs.npy`).
Runtime: about 1 minute per run once loaded; the full queue (24 jobs) took 15 minutes on 2 GPUs.

Part 2 cached runs: `new_experiments/results/CIFAR10C_clip_vitbase32_{single_G,sequential_GFWD,sequential_GREV,mixed_G}_nall_bs100_s{0..4}_G_{independent,seq_fwd,seq_rev,mixed}.pkl`, G ∈ blur/weather/digital (+ `mixed_fp32` seed 0).
Runtime: about 80 s per 40,000-image run; 63 jobs in 56 minutes on 2 GPUs.

---

# Part 2 — blur, weather, digital groups

**Experiment.** Same four protocols on the other standard CIFAR-10-C groups (4 corruptions × 10,000 images each),
seeds 0–4, against the paper's 15-mix. Orders: blur defocus → glass → motion → zoom; weather snow → frost → fog →
brightness; digital contrast → elastic → pixelate → jpeg (seq_rev = reversed). Pre-registered in
`PREREGISTRATION_groups.md`. Smoke check: first corruption of seq_fwd and seq_rev identical to independent (200 of 200).

## Results (accuracy %, mean over seeds 0–4; s.d. ≤ 0.54 everywhere)

| Group | Protocol | Per corruption (fwd order) | Group avg | Floor (avg) |
|---|---|---|---|---|
| blur | NoAdapt | 72.61 / 43.91 / 66.68 / 71.69 | 63.72 | |
| | independent | 77.98 / 61.85 / 77.63 / 78.65 | 74.03 | 0.62 |
| | seq_fwd | 77.98 / 62.68 / **76.40** / 78.75 | 73.95 | |
| | seq_rev | **77.13** / 62.72 / 77.35 / 78.65 | 73.96 | |
| | mixed | 77.25 / 63.07 / 77.07 / 78.72 | 74.03 | |
| | mixed_15 | 77.27 / **63.93** / 77.52 / 79.01 | 74.43 | |
| weather | NoAdapt | 73.78 / 75.69 / 68.85 / 83.62 | 75.48 | |
| | independent | 81.01 / 82.06 / 78.49 / 88.19 | 82.44 | 0.36 |
| | seq_fwd | 81.01 / **80.63** / 78.76 / 88.49 | 82.22 | |
| | seq_rev | 81.31 / **80.43** / 78.20 / 88.19 | **82.03** | |
| | mixed | 81.19 / **80.69** / 78.73 / 88.47 | 82.27 | |
| | mixed_15 | 80.88 / **80.25** / 78.06 / 88.01 | **81.80** | |
| digital | NoAdapt | 67.07 / 61.97 / 51.88 / 58.58 | 59.88 | |
| | independent | 80.00 / 73.02 / 67.66 / 68.78 | 72.36 | 0.50 |
| | seq_fwd | 80.00 / **72.21** / **65.67** / **68.37** | **71.56** | |
| | seq_rev | 79.83 / **72.04** / 67.33 / 68.78 | 72.00 | |
| | mixed | 79.99 / **72.23** / 66.90 / 68.77 | 71.97 | |
| | mixed_15 | 79.75 / **71.92** / **65.36** / **67.45** | **71.12** | |

Bold = paired difference from independent beyond the floor. Full paired table: `results/groups_paired.csv`.

**All 15 corruptions (the paper's headline average):** independent 72.99, mixed_15 72.62; difference
**−0.36 ± 0.10** (0/5 seeds, floor 0.25). mixed_15 − independent per column beyond the floor: glass +2.08, defocus −0.71,
frost −1.81, elastic −1.11, pixelate −2.30, jpeg −1.33.

## Math
Same as Part 1: the method is unchanged; only the stream changes. For a group $D_1..D_m$ and a batch from $D_j$:
independent $\mathcal M$ = earlier batches of $D_j$; seq_fwd $\mathcal M$ = all of $D_1..D_{j-1}$ + earlier $D_j$; seq_rev
$\mathcal M$ = all of $D_{j+1}..D_m$ + earlier $D_j$; mixed = earlier batches of $\pi(\bigcup_{j} D_j)$; mixed_15 over all 15.
No oracle terms. No queue overflows in these streams (largest zero-shot queue: bird 7,500 = K in blur), so sequential
memory keeps every earlier image.

## Why it makes sense or not, per protocol
- **Sequential vs independent.** *Why it could help:* earlier corruptions add support (as gaussian did for shot).
  *What happened:* outside noise, every per-corruption effect beyond the floor is a **loss**: motion −1.23 after
  defocus + glass, defocus −0.85 after zoom + motion + glass, frost −1.43 after snow / −1.63 after brightness + fog,
  elastic −0.81 / −0.99, pixelate −1.99 and jpeg −0.40 after the earlier digital corruptions (net −40 to −199 images of
  10,000 per seed). Group averages: digital seq_fwd −0.80 (floor 0.50) and weather seq_rev −0.41 (floor 0.36) are real;
  blur stays within. **Verdict:** hurts on weather and digital, null on blur.
- **Timing (measured).** Each effect is largest in the first 2,000 images of the segment and fades as the corruption's
  own entries accumulate (pixelate −5.9 → 0.0, frost −2.8 → −0.8, shot +2.6 → +1.0). Independent runs have no
  warm-up dip. An empty memory at the start is harmless; a memory full of another corruption's entries moves accuracy.
  *Hypothesis, not measured:* early retrieved neighbours come from the earlier corruptions and their gradients don't
  suit the current one; RamenLog support composition would test it.
- **mixed_15 (paper) vs independent.** Group averages: noise +0.14, blur +0.41 (within floor), weather −0.64, digital
  −1.25 (real). **Verdict:** the paper protocol lowers the weather and digital columns and the 15-average (−0.36)
  compared with per-corruption runs. Not explained by the fp16 freeze (fp32 − fp16 on the 15-mix, seed 0: −0.05 to
  +0.15 per group).
- **mixed (group only) vs mixed_15.** Digital +0.85 (real), weather +0.47 (= floor), blur −0.41 (real, glass prefers the
  15-mix), noise +0.35 (within). **Verdict:** depends on the group; no single best mixture.

**Pre-registered:** G1 holds exactly (50,000 of 50,000 per group and order); G2 fails for digital and weather;
G3 refuted (blur has no real sequential gain; the real effects are losses); G4 fails for weather and digital.
