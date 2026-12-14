# Leave-one-out active set (j ≠ i) in the gradient-alignment probe, ImageNet-C (2026-12-07)

**Question.** Ramen writes each test image into its zero-shot queue before retrieval, so the image can retrieve its
own entry. On ImageNet-C ($k = 1$, $\beta = 0$) the own entry is at distance 0 and always fills its zero-shot queue's
slot. If the active set is built from entries $j \neq i$ only, what happens to the alignment of Ramen's update with the
true-label CE gradient (oracle measurement, as in `2026-11-18_grad_alignment`), and to accuracy?

Nothing in `src/`, `cfg/`, the shared harness or `2026-11-18_grad_alignment/` is edited. `RamenGradientProbeLOO`
subclasses `RamenGradientProbe` (read-only import) and is built through a local registry from `cfg/ImageNetC5K/Ramen.yaml`.

## Files

| file | job |
|---|---|
| `loo_methods.py` | `RamenGradientProbeLOO`: Ramen + gradient probe, active set with the own entry hidden (`exclude_self`); logs the replacement entry per image in `stats['loo']` |
| `loo_registry.py` | local method lookup before the repo's, and the repo config each local method starts from |
| `loo_configs.py` | runs `ga_probe_loo` / `ga_probe_loo_off`, noise floor, pre-registered hypotheses L1–L3 |
| `loo_experiment.py` | `LOOExperiment(GradAlignmentExperiment)`: local registry, `same_predictions()`, `frame(name)` = one row per image incl. replacement fields |
| `loo_analysis.py` | `LOOComparison`: pure tables, Ramen (`ga_probe`) vs leave-one-out, paired per image |
| `loo_plots.py` | one function per figure (Ramen blue, leave-one-out violet) |
| `run_loo.py` | CLI `<dataset> <seed> [--smoke <dir>]`; smoke checks off == Ramen and no self-retrieval |
| `check_loo.py` | G3' parts rebuild the leave-one-out update; G5 update = Ramen's − own term + next-nearest entry, by hand |
| `make_notebook.py`, `notebook_text.py` | write `01_loo_imagenetc.ipynb` (interpretation + glossary text in `notebook_text.py`) |
| `01_loo_imagenetc.ipynb` | the notebook (executed) |
| `smoke/`, `logs/` | smoke results (200 images per corruption), run / smoke / check logs |

## How to run

```bash
cd new_experiments/2026-12-07_grad_alignment_loo
PY=~/miniconda3/envs/RAMEN/bin/python
CUDA_VISIBLE_DEVICES=2 $PY run_loo.py ImageNetC5K 0 --smoke smoke > logs/smoke_ImageNetC5K_s0.log 2>&1
CUDA_VISIBLE_DEVICES=2 setsid nohup $PY run_loo.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &   # ~17 min
CUDA_VISIBLE_DEVICES=2 $PY check_loo.py ImageNetC5K > logs/check_loo_ImageNetC5K.log 2>&1
$PY make_notebook.py && CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_loo_imagenetc.ipynb
```

## Checks

- Smoke (3,000 images): `ga_probe_loo_off` (same code path, empty mask) == Ramen on 3,000 of 3,000; its zero-shot-queue
  top-1 is the image itself on 3,000 of 3,000 stored images; under `exclude_self` the own entry is retrieved on 0
  images and `part_self` is 0 everywhere.
- `check_loo.py`: G3' parts rebuild the update (max relative error 4.3e-7, own part exactly 0); G5 by-hand update
  (Ramen − $e^{-H_i} g_i/|C|$ + $e^{-H_{r(i)}} g_{r(i)}/|C|$) matches on 100 of 100 stored images (min cos 1.000000).
- Full stream: same positions and zero-shot filing as the cached `ga_probe` (asserted on all 75,000 images).

## Method

Ramen (notation of `.claude/skills/ramen-experiment/references/ramen.md`): $z_i$ normalised feature,
$\hat y_i$ zero-shot prediction, $H_i$ entropy, $g_i = \nabla_\theta H_i|_{\theta_0}$ ($D = 39{,}936$). Write
$(z_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$ before retrieval;
$\hat g_i = \frac{1}{|C|}\sum_{c \in C}\sum_{j \in \mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$;
$\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$; predict; reset.

**`ga_probe_loo` (label-free variant).** Only the neighbour set changes:
$\mathcal N_k^{c,-i}(z_i)$ = the $\min(k, |\mathcal M_c|)$ nearest entries of $\mathcal M_c \setminus \{i\}$ (code: $d_{ii} \leftarrow +\infty$
before the per-queue top-$k$; hidden / missing neighbours weight 0). $|C|$ unchanged (the sign step is
scale-free per image). With $k = 1$, $\beta = 0$:
$\hat g_i^{\text{LOO}} = \hat g_i - \tfrac{1}{|C|}e^{-H_i}g_i + \tfrac{1}{|C|}e^{-H_{r(i)}}g_{r(i)}$,
$r(i) = \arg\min_{j \in \mathcal M_{\hat y_i}, j \ne i} d_{ij}$. Config `exclude_self: true` (`false` = Ramen exactly).
The memory is identical in both runs (writing does not depend on adaptation), so the comparison is paired per image.

**Measured (ORACLE, uses $y_i$, never fed back).** $g^{CE}_i = \nabla_\theta[-\log p_{iy_i}]|_{\theta_0}$; `cos_update`,
`cos_step` $=\cos(\operatorname{sign}\hat g_i, g^{CE}_i)$, `agree_step`, `cos_self`, control `cos_update_shuffled`,
additive parts (own / true-class queue / zero-shot queue / other queues), as in `2026-11-18_grad_alignment`.
For $r(i)$: stream position, distance, weight, same photo (same `sample_idx`), same true label (oracle).

## Results (ImageNet-C 5K, seed 0, 75,000 images; noise floor 0.54)

| run | correct | accuracy % (domain-avg) | vs Ramen | fixed / broken vs zero-shot | same prediction as Ramen |
|---|---|---|---|---|---|
| NoAdapt | 20,460 | 27.28 | −5.80 | — | 35,607 of 75,000 (47.5%) |
| Ramen | 24,809 | 33.08 | — | 7,209 / 2,860 | — |
| leave-one-out | 24,745 | 32.99 | **−0.09 (−64 images)** | 7,304 / 3,019 | 73,406 of 75,000 (97.9%) |

Images on which exactly one run is right: zero-shot-right 228 Ramen vs 69 LOO (net −159); zero-shot-wrong 112 vs 207
(net +95). Per corruption: −0.16 to +0.06, 13 of 15 negative.

Median cosine with $g^{CE}$ (update / sign step), Ramen → leave-one-out:

| images | own entropy grad | update | sign step | control |
|---|---|---|---|---|
| zero-shot right (20,460) | +0.959 | +0.189 → +0.177 | +0.047 → +0.041 | +0.044 |
| zero-shot wrong (54,540) | −0.108 | +0.0384 → +0.0392 | +0.0199 → +0.0202 | +0.043 |

Paired change of cos step (stored images): zero-shot right median −0.0037, positive on 2,043 of 20,452 (10.0%);
zero-shot wrong 0.0000, positive on 29,463 of 54,013 (54.5%). Own entry stored for 74,465 of 75,000 (the fp16 freeze
barely bites here: 1,000 × 75 = 75k slots).

Replacement entry $r(i)$ (stored images): exists for 20,130 of 20,452 zero-shot-right images (98.4%) and 53,394 of
54,013 zero-shot-wrong ones (98.9%). It is the same photo for 8,096 of 20,130 (40.2%; ~12% → ~48% over the stream)
and 5,641 of 53,394 (10.6%), and has the query's true label for 14,008 (69.6%) and 7,343 (13.8%).

Pre-registered: **L1a holds** (zero-shot-right +0.189 → +0.177). **L1b holds formally** (+0.0384 → +0.0392; paired
median change 0.0000, so not a meaningful rise). **L2 fails** (−0.09, |Δ| < 0.54, one seed). L3 descriptive (above).

## Why it should help / what happened

*Why it should help.* The own entry is the image's own entropy gradient: +0.96 aligned with $g^{CE}$ when zero-shot is
right, −0.11 when wrong. Removing it should cut a self-confirming pull on wrong images (more fixes) and a helpful
pull on right ones (more breaks). That is the L1 trade-off.

*What happened.* The trade-off has the predicted sign (net +95 on wrong, −159 on right), but it is tiny. On
ImageNet-C the update is an equal average over ~996 non-empty queues with $k = 1$, so the own entry is 1 term of
~996. Its share of cos(update, $g^{CE}$) in Ramen is only +0.014 of +0.189 on zero-shot-right images and −0.001 on
zero-shot-wrong ones. The replacement adds back +0.002. The fix rate by alignment decile is unchanged
(0.35 → 35.5% vs 0.37 → 35.4%), and fixed images get their alignment from the other queues in both runs (+0.162 /
+0.161). This fits the 2026-11-18 finding that the zero-shot-queue part is exactly 0 with $k = 1$: the own entry
already took that slot. A same-photo replacement does not change the paired effect (zero-shot-wrong: +0.0002 same
photo vs 0.0000 other photo).

*Untested.* Datasets where the own entry is less diluted: EuroSAT (|C| = 10, $k = 50$, $\beta = 5$, own entry has
the largest distance weight $e^{0} = 1$) and DomainNet ($k = 10$, $\beta = 5$). Seeds 1–4 were not run (screen not passed).

## Verdict

**Leave-one-out (j ≠ i) on ImageNet-C: null** (−0.09 points, below the 0.54 floor, one seed). Self-retrieval is not a
lever on ImageNet-C. Ramen's equal per-queue average dilutes the own entry to ~1/|C|, so removing it trades a few
breaks for a few fixes.
