# 2026-12-09 — Does the blended text-visual classifier add to Ramen on EuroSAT, and to Ramen + knn + pc?

**Question.** The ClassStats-RAMEN-PTA sweep (`../2026-12-08_classstats_pta/`, seed 0, this A5000 server) found,
post hoc, that a blended classifier $p_c = \mathrm{normalise}((1-\gamma)t_c + \gamma\mu_c)$ helps on EuroSAT only:
- **Blend alone (no adaptation, `cls_M1_g0.5`):** zero-shot 48.05 → 59.35.
- **Blend with a weak ClassStats push (`gll_b0.001_M1_g0.5`):** +4.44 over Ramen (62.46).

On CIFAR-10-C and ImageNet-C the blend hurts at every γ. Two things were never measured:

1. **The blend on Ramen's adapted features.** This is Ramen's step followed by the blend; the sweep only ever applied the blend after the ClassStats push.
2. **Whether the blend adds anything beyond the existing EuroSAT fix.** That fix is prior correction plus causal kNN smoothing: +7.02 over Ramen on the 3090 server, seeds 0–4.

All three EuroSAT gains may exploit the same weakness: zero-shot is only 48% accurate there. If so, they are substitutes, not additions.

## Pre-registered (2026-12-09, written before any run of this folder)

**Setting.** EuroSAT (27,000 images, 10 classes), ViT-B/16, mixed stream, batch 100, seeds 0–4. All runs are on this A5000 server, and Ramen is the recorder's own returned prediction for each seed. Metric: domain-averaged accuracy.

**Arms.** All are logged in one pass per seed by `RamenBlendRecorder`, which returns Ramen's exact logits.
- **Primary:** `ramen_g0.5`, the blend at γ = 0.5 on Ramen's adapted features. γ = 0.5 is frozen from the ClassStats sweep's EuroSAT seed 0. That choice is post hoc, so **EuroSAT seed 0 is not independent evidence: seeds 1–4 are.**
- **Offline transforms** (stack.py, pre-registered settings, unchanged), applied to every arm:
  - knn: K = 10, temperature 0.01, mix 0.5, keys = zero-shot features.
  - pc: λ = 2, m = 0.99.
  - The stack applies knn first, then pc.
- **Descriptive only:**
  - γ ∈ {0.1, 0.3, 1} on Ramen.
  - `zs_g*`: the blend on zero-shot features.
  - `oracle_ramen_g*`: ORACLE, means filed under the true label; a ceiling only.

**Floor.** 1.51 (2 × range of Ramen over seeds 0–4, 3090 server). This server's own floor, computed from the 5 recorder runs, is reported too, and **the larger of the two is used**.

**Tests** (gain = arm − reference, per seed; passing needs mean gain > floor **and** 5 of 5 seeds positive):
- **E1. Blend adds to Ramen:** `ramen_g0.5` − `ramen`.
- **E2. Blend adds to the existing fix:** `ramen_g0.5 +knn+pc` − `ramen +knn+pc`.
- **E3. Reported, not a test:** is the blend a substitute for the fix? Compare `ramen_g0.5` with `ramen +knn+pc`, and count how many of the images each one fixes relative to Ramen are fixed by the other.

**Decision.**
- **E2 passes:** run a held-out test with γ = 0.5 and the full stack frozen, pre-registered before it runs. The held-out dataset is not chosen yet, because weak zero-shot alone does not predict where the blend helps:
  - **ImageNet-C:** zero-shot 27.3%, about 75 images per class; the blend is −18.
  - **CIFAR-10-C:** zero-shot 61.3%, 15,000 images per class; the blend is −11 to −17.
  - **EuroSAT:** zero-shot 48.1%, 2,700 images per class; the blend helps.

  One difference is that EuroSAT is a single domain, while the two corruption streams mix 15 corruptions into each class mean. That is a hypothesis, not measured. The held-out choice and its rationale go in this README before that run. FGVC-Aircraft (33 images per class) would test the low-count case.
- **Only E1 passes:** the blend is a substitute for knn + pc on EuroSAT. Record it and stop.
- **Neither passes:** dead end.

**Predictions (not tests):**
- E1 passes. The sweep's +3.6 to +4.4 came with a weaker step than Ramen's.
- E2 is smaller than E1, because both methods reshape the same weak zero-shot classes.

## Math

Ramen, in the shared notation (`.claude/skills/ramen-experiment/references/ramen.md`), is unchanged: its step gives the adapted features $z'_i = f_{\theta_i}(x_i)$, and Ramen predicts $\arg\max_c\ 100\cos(z'_i, t_c)$.

Running class means (`eb_means.RunningClassMeans`, the same rule as ClassStats μ with M = 1; `test_eb_means.py` checks this). After batch $t$ predicts, for each image $i$ in stream order:

$$c = \hat y^{zs}_i,\quad w_i = e^{-H(p^{zs}_i)},\quad n_c \mathrel{+}= w_i,\quad \lambda = \frac{w_i}{\min(n_0 + n_c,\ N_{\max})},\quad \mu_c \leftarrow \mathrm{normalise}\big(\mu_c + \lambda(z^0_i - \mu_c)\big)$$

with $\mu_c(0) = t_c$, $n_0 = 1$ (`prior_count`), and $N_{\max} = 100$ (`max_count`). Here $z^0_i$ is the zero-shot feature.

The blended classifier: $\ \ell^{\gamma}_{ic} = 100\cos\big(z_i,\ \mathrm{normalise}((1-\gamma)t_c + \gamma\mu_c)\big)$.

| arm | $z_i$ | $\mu$ filed by | labels |
|---|---|---|---|
| `ramen` | $z'_i$ (γ = 0) | — | none |
| `ramen_g{γ}` | $z'_i$ | zero-shot label | none |
| `zs_g{γ}` | $z^0_i$ | zero-shot label | none |
| `oracle_ramen_g{γ}` | $z'_i$ | **true label (ORACLE)** | yes |

The knn and pc transforms are offline, on the arm's softmax $\mathrm{softmax}(\ell)$:
- **knn:** $\tilde p_i = \tfrac12 p_i + \tfrac12\sum_{j\in\mathcal N_{10}(i)} \mathrm{softmax}_j(\langle z^0_i, z^0_j\rangle/0.01)\, p_j$. Neighbours come from earlier batches only.
- **pc:** $\log \tilde p_{ic} - 2\log(\pi_{c}/\tfrac1C)$, where $\pi$ is an EMA (0.99) of the predicted marginal over batches.

## Files

| File | Job |
|---|---|
| `eb_means.py` | `RunningClassMeans`: μ update, blended logits |
| `eb_methods.py` | `RamenBlendRecorder(Ramen)`: Ramen unchanged plus per-image logits of every arm → `<prefix>_blend.npz` |
| `eb_registry.py` | local method registry (the repo registry is not edited) |
| `eb_configs.py` | dataset, γ grid, primary arm, stack location |
| `eb_experiment.py` | `BlendExperiment`: run, sanity checks, offline knn / pc, tables; `seed_table` |
| `run_blend.py` | CLI: `--smoke`, seeds |
| `test_eb_means.py` | CPU test against ClassStatistics |
| `queue_eurosat.sh` | waits for the ImageNet-C seed jobs to free each GPU, runs the smoke, then seeds 0–2 (GPU 0) and 3–4 (GPU 1) with `--quiet` |
| `analyse.py` | E1 / E2 verdicts, E3 overlap, descriptive gains → `tables/` |
| `results/`, `smoke/`, `logs/`, `tables/` | caches, logs, per-seed and per-arm tables |

## How to run

```bash
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
$PY test_eb_means.py
CUDA_VISIBLE_DEVICES=0 $PY run_blend.py EuroSAT 0 --smoke
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_blend.py EuroSAT 0 1 2 3 4 --quiet > logs/eurosat.log 2>&1 < /dev/null &
```

**Sanity checks** (`BlendExperiment.sanity_check`):
- The harness pickle equals the logged `ramen` arm.
- Seed 0 equals this server's cached Ramen at 100.00%.
- The `zs_g*` arms are compared with the sweep's `cls_M1_g*` arms and the agreement is reported.

## Results (EuroSAT, seeds 0–4, this A5000 server; run 2026-12-09, `analyse.py`, tables in `tables/`)

**Sanity checks:**
- **Recorder vs harness:** on every seed, the recorder's pickle equals its logged Ramen arm (27,000 of 27,000).
- **Seed 0 vs cached Ramen:** the recorder equals this server's cached Ramen on 27,000 of 27,000 (100.00%).
- **Zero-shot arms (reported only):**
  - The zero-shot arm matches cached NoAdapt on 26,898 (99.62%).
  - The `zs_g*` arms match the sweep's `cls_M1_g*` arms on 99.42–99.59%. These are fp16 differences.

**Floor:** this server's floor is 1.65 (Ramen 61.80–62.63), which is larger than 1.51, so 1.65 is used.

| seed | zero-shot | Ramen | Ramen +knn+pc | `ramen_g0.5` | `ramen_g0.5` +knn+pc |
|---|---:|---:|---:|---:|---:|
| 0 | 48.06 | 62.46 | 69.42 | 66.80 | 69.82 |
| 1 | 48.06 | 62.31 | 69.35 | 67.27 | 71.01 |
| 2 | 48.06 | 62.39 | 69.81 | 66.80 | 69.36 |
| 3 | 48.06 | 62.63 | 69.77 | 67.14 | 69.36 |
| 4 | 48.06 | 61.80 | 68.71 | 66.91 | 69.72 |

- **E1, the blend vs Ramen: PASS.** Per seed +4.34, +4.96, +4.41, +4.51, +5.11; mean +4.67 ± 0.35, 5/5 positive. The independent seeds 1–4 alone average +4.75.
- **E2, the blend vs Ramen + knn + pc: FAIL.** Per seed +0.40, +1.66, −0.45, −0.41, +1.01; mean +0.44 ± 0.91, 3/5 positive.
- **E3 (reported): the blend alone is 2.43 below Ramen + knn + pc** (−1.80 to −3.02 per seed).
  - **Overlap:** of the 10,091–10,314 images Ramen gets wrong, the blend fixes 3,056–3,193 and the stack fixes 3,502–3,626. Both fix the same 1,733–1,827, which is 56–59% of the blend's fixes.
  - **Breaks:** the blend breaks 1,799–1,945 images Ramen had right, the stack 1,586–1,716.
- **Descriptive (mean gain vs Ramen):**
  - **Other γ:** γ = 0.3 gives +4.15, γ = 0.1 +1.87 and γ = 1 −3.59. With knn + pc, γ = 0.1–0.5 give +7.01 to +7.54, against +7.09 for the stack alone.
  - **Blend on zero-shot features (no adaptation):** γ = 0.5 is −2.92 vs Ramen.
  - **ORACLE (means filed by the true label):** γ = 0.5 alone is −1.02, which is *worse* than the label-free blend's +4.67. With knn + pc it reaches +15.34. The logs do not explain why true-label filing hurts without prior correction. One guess is a class-marginal bias that pc removes, but that is a hypothesis.

**Why it makes sense / what happened.**
- **Why it should help:** EuroSAT's text prototypes are poor (zero-shot 48%), and the stream is a single domain with 2,700 images per class. Image-feature class means can therefore correct the classifier, which Ramen's normalisation-layer step cannot do.
- **What happened:** on top of Ramen the blend works, and robustly: +4.67 on 5/5 seeds, about 2.8× the floor. It is not additive with the existing fix, however.
  - The stack's prior correction and kNN smoothing already fix more of Ramen's errors (about 3,550 vs 3,120 images) while breaking fewer.
  - More than half of the blend's fixes are among them, and stacking both adds +0.44 ± 0.91, inside the floor.
- **What the measurements support:** the measured overlap is consistent with the hypothesis that the blend and the stack both correct EuroSAT's weak, biased zero-shot classes. The logs do not show the mechanism directly.

**Verdicts.**
- `ramen_g0.5`: **works vs Ramen on EuroSAT** (E1), but **is a substitute for knn + pc, not an addition** (E2 fails; 2.43 below the stack).
- Per the pre-registered decision, **stop**: no held-out run. The blend matters only where knn + pc is unavailable. On ImageNet-C and CIFAR-10-C it hurts at every γ (ClassStats sweep).
