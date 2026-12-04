# 2026-11-30 · A better update direction for Ramen (label-free)

**Question.** Ramen's step $\theta_i = \theta_0 - 0.01\,\operatorname{sign}(\hat g_i)$ has the right size but the
wrong direction on images zero-shot gets wrong (`2026-11-18_grad_alignment`: cos with the true-label gradient ≈ 0 on
DomainNet / ImageNet-C; `2026-11-29_sgd_step_sweep`: no step size or raw-gradient rule helps). Keeping SignSGD at lr
0.01, can a label-free change to *the vector whose sign is taken* give a better direction?

Two experiments, both seed 0 on the five screening datasets, both with a rule written before any full run:

| Part | What changes | Runs | Verdict |
|---|---|---|---|
| A. Entry / aggregate transforms (`dir_*`) | how each stored gradient is scaled, or removing the running-mean direction | 4 variants × 5 datasets, one run each | **all hurt** (3–5 of 5 datasets each) |
| B. Aggregate-direction sweep (`aggsweep`) | ĝ combined with a second label-free source (literature: GraTa, PCGrad, Mint) | 14 arms in one pass × 5 datasets | **no arm passes**; shared-direction boost wins on EuroSAT only |

Noise floors (2 × range of Ramen over seeds 0–4): CIFAR-10-C 0.31, CIFAR-100-C 0.21, ImageNet-C 0.54, DomainNet 0.11,
EuroSAT 1.51. **Works** = beats Ramen by more than the floor; **hurts** = more than the floor below Ramen.

## Baseline formulation (Ramen)

$\theta_0$ = LayerNorm affine weights and biases of the CLIP image encoder ($D = 39{,}936$, 52 tensors).
For image $i$ with zero-shot logits $s_i$ and prediction $\hat y_i$:
$g_i = \nabla_\theta H(\operatorname{softmax}(s_i))|_{\theta_0}$ is written with key $z_i$ (CLIP feature) into queue
$\hat y_i$. Retrieval takes the $k$ nearest entries of every non-empty queue $c \in C_i$:
$$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}\,e^{-\beta d_{ij}}\, g_j,\qquad
\theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i),\quad \eta = 0.01,$$
then predict with $\theta_i$ and reset. Configs ($K$/$k$/$\beta$): C10 7,500/50/5 · C100 750/5/5 · IN-C 75/1/0 ·
DN 300/10/5 · EuroSAT 7,500/50/5 (`cfg/<dataset>/Ramen.yaml`, unchanged).

## Part A · Entry and aggregate transforms (`RamenDirection`, `dir_methods.py`)

Each variant replaces one hook; identity reproduces Ramen (`dir_off` == Ramen on 100.00% of the smoke subsets).

| Variant | Change | Config |
|---|---|---|
| `dir_entry_l2` | store $g_j/\lVert g_j\rVert_2$ | `entry_transform: unit_l2` |
| `dir_entry_sign` | store $\operatorname{sign}(g_j)$ (ĝ = weighted per-coordinate vote) | `entry_transform: sign` |
| `dir_layer_balanced` | each of the 52 weight/bias blocks of $g_j$ divided by its RMS | `entry_transform: layer_balanced` |
| `dir_centred` | step on $\operatorname{sign}(\hat g_i - m_t)$, $m_t = \frac{1}{n_{<t}}\sum_{\text{earlier batches}}\hat g$ | `aggregate_transform: running_centred` |

**Results (vs Ramen, points; images in brackets).**

| Variant | C10C (150,000) | C100C (150,000) | IN-C (75,000) | DN (596,006) | EuroSAT (27,000) |
|---|---|---|---|---|---|
| Ramen accuracy | 72.61 | 46.10 | 33.08 | 56.80 | 62.63 |
| entry_l2 | +0.29 (+438) | **−1.44 (−2,162)** | −0.22 (−164) | **−0.12 (−979)** | **−4.77 (−1,288)** |
| entry_sign | +0.17 (+251) | **−1.67 (−2,504)** | −0.31 (−231) | **−0.28 (−1,868)** | **−4.96 (−1,338)** |
| layer_balanced | *+0.45 (+673)* | **−1.42 (−2,128)** | −0.16 (−116) | **−0.21 (−1,452)** | **−4.70 (−1,268)** |
| centred | **−4.00 (−5,995)** | **−4.37 (−6,559)** | **−1.65 (−1,239)** | **−0.31 (−845)** | **−7.63 (−2,061)** |

Bold = hurts, italic = works. Smoke (200/domain) had DomainNet entry_l2 at +0.42; the full stream gives −0.12.

**Why it should help / what happened.**
- *Entry normalisations.* Should help if a few large-gradient entries dominate ĝ with a bad direction. What happened:
  all three remove the per-entry gradient size and fix fewer images than Ramen wherever they lose (e.g. EuroSAT fixed
  vs zero-shot 3,654–3,730 vs Ramen 5,007; broken unchanged ~1,060–1,086). Hypothesis (not measured): Ramen's gradient
  size acts as an implicit weight (large entropy gradients come from images whose prediction is easy to move), and
  equalising it gives a vote to entries that carry no signal. CIFAR-10-C is the only exception (fewer breaks: 5,604–6,240
  vs 8,498).
- *Centring.* Should help if the direction every image shares is a nuisance (domain offset) and the image-specific
  residual carries the class signal. What happened: it hurts on all five datasets, most on EuroSAT (−7.63). The shared
  direction is useful, not a nuisance (consistent with `2026-11-06_cluster_shift`: a domain-level shift recovers part
  of Ramen's gain). This motivated the `shared_+α` arms of Part B.

## Part B · Aggregate-direction sweep (`RamenAggregateSweep`, `agg_methods.py`)

Every arm changes only the vector stepped on, never the memory, so one pass gives every arm's exact predictions
(as in `2026-11-29_sgd_step_sweep`). Label-free sources, all at $\theta_0$:

- $\hat g_i$: Ramen's aggregate; $g^{\text{self}}_i = g_i$: the image's own entropy gradient;
- $g^{\text{aug}}_i = \nabla_\theta \sum_{v=1}^{2} \mathrm{CE}\big(\operatorname{softmax}(s(a_v(x_i))),\ \operatorname{sg}[\operatorname{softmax}(s(x_i))]\big)$,
  $a_v$ = random resized crop (area 0.5–1, aspect 3/4–4/3) + flip, seeded (`ViewAugmenter`);
- $m_t$: running mean of $\hat g$ over earlier batches (causal).

Each arm predicts with $\theta_i = \theta_0 - \Delta_i$:

| Arm | $\Delta_i$ | Source |
|---|---|---|
| `ramen` | $\eta\,\operatorname{sign}(\hat g_i)$ | must equal Ramen |
| `shared_±α` | $\eta\,\operatorname{sign}(\hat g_i + \alpha m_t)$, $\alpha\in\{-1, 0.5, 1, 2, 4\}$ | Mint-style accumulator; $-1$ = `dir_centred` |
| `shared_only` | $\eta\,\operatorname{sign}(m_t)$ (same step for every image) | global label-free step |
| `agree_aug` / `agree_self` | $\eta\,\operatorname{sign}(\hat g_i)\odot\mathbb 1[\operatorname{sign}\hat g_i = \operatorname{sign} g^{\text{aug/self}}_i]$ | GraTa (agreement) |
| `agree_aug_rand` | as `agree_aug`, same number of coordinates per image chosen at random | matched control |
| `pcgrad_aug` | $\eta\,\operatorname{sign}\big(\hat g_i - \tfrac{\min(0,\langle\hat g_i,g^{\text{aug}}_i\rangle)}{\lVert g^{\text{aug}}_i\rVert^2} g^{\text{aug}}_i\big)$ | PCGrad |
| `sum_aug` | $\eta\,\operatorname{sign}\big(\hat g_i/\lVert\hat g_i\rVert + g^{\text{aug}}_i/\lVert g^{\text{aug}}_i\rVert\big)$ | GraTa (combination) |
| `cosgate_aug` | $\eta\,(1+\cos(\hat g_i, g^{\text{aug}}_i))\,\operatorname{sign}(\hat g_i)$ | GraTa (dynamic step) |
| `aug_only` | $\eta\,\operatorname{sign}(g^{\text{aug}}_i)$ | control: second source alone |

**ORACLE (logged only, never used to predict):** $g^{\text{ce}}_i = \nabla_\theta \mathrm{CE}(s(x_i), y_i)|_{\theta_0}$;
each arm logs $\cos(\Delta_i, g^{\text{ce}}_i)$. Checks: `ramen` and the run itself == cached Ramen, `shared_-1` ==
cached `dir_centred`, on 100.00% of images of every dataset.

**Results (vs Ramen, points; images in brackets).**

| Arm | C10C | C100C | IN-C | DN | EuroSAT |
|---|---|---|---|---|---|
| shared_+0.5 | **−0.55 (−818)** | **−0.62 (−925)** | −0.31 (−231) | DN_SH05 | +1.08 (+292) |
| shared_+1 | **−1.20 (−1,795)** | **−1.49 (−2,233)** | −0.49 (−369) | DN_SH1 | *+1.87 (+506)* |
| shared_+2 | **−2.13 (−3,193)** | **−2.55 (−3,821)** | **−0.91 (−679)** | DN_SH2 | *+2.23 (+602)* |
| shared_+4 | **−3.37 (−5,052)** | **−3.56 (−5,339)** | **−1.31 (−980)** | DN_SH4 | *+2.46 (+664)* |
| shared_only | **−6.10 (−9,146)** | **−6.05 (−9,078)** | **−2.33 (−1,745)** | DN_SHO | *+2.15 (+581)* |
| agree_aug | **−9.97 (−14,961)** | **−7.62 (−11,427)** | **−5.90 (−4,426)** | DN_AGA | **−7.13 (−1,925)** |
| agree_aug_rand | **−1.18 (−1,776)** | **−1.40 (−2,095)** | **−1.17 (−877)** | DN_AGR | −0.72 (−194) |
| agree_self | **−5.21 (−7,819)** | **−2.93 (−4,399)** | **−1.55 (−1,165)** | DN_AGS | **−11.09 (−2,994)** |
| pcgrad_aug | **−2.31 (−3,470)** | **−2.21 (−3,317)** | **−2.30 (−1,728)** | DN_PC | −0.67 (−180) |
| sum_aug | **−11.26 (−16,886)** | **−8.97 (−13,454)** | **−7.13 (−5,350)** | DN_SUM | **−8.89 (−2,400)** |
| cosgate_aug | **−0.80 (−1,192)** | **−0.34 (−510)** | −0.31 (−230) | DN_CG | −0.34 (−91) |
| aug_only | **−17.80 (−26,694)** | **−14.34 (−21,511)** | **−9.82 (−7,363)** | DN_AO | **−17.59 (−4,749)** |

`shared_-1` reproduces Part A's `dir_centred` exactly. Bold = hurts, italic = works.

**Label-free sources vs the ORACLE gradient** (median cosine on zero-shot-wrong images; zero-shot-right in brackets):

| | C10C | C100C | IN-C | DN | EuroSAT |
|---|---|---|---|---|---|
| ĝ (Ramen) | +0.091 (+0.366) | +0.080 (+0.434) | +0.038 (+0.189) | DN_CH | +0.100 (+0.491) |
| own entropy $g^{\text{self}}$ | −0.321 (+0.994) | −0.047 (+0.978) | −0.108 (+0.959) | DN_CS | −0.243 (+0.974) |
| augmentation $g^{\text{aug}}$ | −0.090 (+0.330) | −0.026 (+0.304) | −0.014 (+0.171) | DN_CA | −0.003 (+0.358) |
| shared $m$ | +0.057 (+0.201) | +0.043 (+0.237) | +0.012 (+0.148) | DN_CM | +0.104 (+0.264) |
| sign agreement ĝ vs $g^{\text{aug}}$ | 51.0% | 50.1% | 50.0% | DN_AG | 53.8% |

**Why it should help / what happened.**
- *Augmentation-consistency source (agree / pcgrad / sum / cosgate / aug_only).* GraTa's premise: two label-free
  gradients that agree are more likely to point toward the supervised gradient. What happened: $g^{\text{aug}}$ is
  itself anti-aligned with the true-label gradient on zero-shot-wrong images (−0.003 to −0.090) because its target is
  the zero-shot prediction, which is wrong on exactly those images; it is a softer copy of the own-entropy direction
  (−0.05 to −0.32). Its sign agrees with ĝ on 50–54% of coordinates (chance), so the agreement mask keeps a near-random
  half of the coordinates, and a *biased* half: `agree_aug` loses 5.9–10.0 points while the matched random mask
  `agree_aug_rand` loses only 0.7–1.4. Adding or projecting it in (`sum_aug`, `pcgrad_aug`) pulls the step toward the
  zero-shot answer. `cosgate_aug` changes only step length (0–2η) and lands within 0.3–0.8 of Ramen.
- *Agreement with the own entropy gradient (agree_self).* Keeps exactly the coordinates where Ramen agrees with the
  direction that reinforces the zero-shot answer: cos on zero-shot-right images rises (+0.25 to +0.31) but falls to
  −0.060 … +0.007 on zero-shot-wrong ones (Ramen +0.020 … +0.038); fixes collapse (EuroSAT 1,663 vs 5,007).
- *Shared direction (shared_+α, shared_only).* Part A showed removing $m$ hurts, so adding it might help. What happened:
  it helps only on EuroSAT, monotonically in α (+1.08 → +2.46), where $m$ is as aligned with the oracle on
  zero-shot-wrong images as ĝ itself (+0.104 vs +0.100). Elsewhere $m$ is weaker than ĝ (+0.012 to +0.057 vs
  +0.038 to +0.091) and every α hurts. EuroSAT is one domain with 10 classes, so one global direction can carry class
  information there; on 100–1,000 classes and 15 corruptions/6 domains it cannot. Even `shared_only` (no per-image
  retrieval) beats Ramen on EuroSAT (+2.15), consistent with earlier EuroSAT-only effects (short queue, GMM labels).
- *Is cos with the oracle a usable screen?* Only partly. Within an arm family it orders arms correctly, but
  `agree_aug` has a higher median cos on zero-shot-right images than Ramen (+0.087 to +0.198) and still loses 6–10
  points, because masking half the coordinates changes what moves, and the shared arms win on EuroSAT with a lower
  median cos. Use it to reject sources that are anti-aligned on zero-shot-wrong images, not to rank arms.

## Verdict (pre-registered rule)

| Method | Verdict |
|---|---|
| dir_entry_l2, dir_entry_sign, dir_layer_balanced | hurts (C100C, DN, EuroSAT) |
| dir_centred / shared_-1 | hurts everywhere |
| shared_+α (any α), shared_only | works on EuroSAT only, hurts on C10C/C100C (and IN-C for α ≥ 2): fails the ≥ 2-datasets rule |
| agree_aug, agree_self, sum_aug, pcgrad_aug, aug_only | hurts |
| cosgate_aug | hurts or null (step length only) |

No variant gets seeds 1–4. A label-free second gradient built from the same model's predictions inherits the zero-shot
error, so it cannot correct the direction where Ramen is wrong. The remaining route is information from outside the
test stream (a learned direction generator trained on held-out labelled data, MGTTA-style).

## Files

| File | Job |
|---|---|
| `dir_configs.py` | datasets, floors, Part A variants, pre-registered rule |
| `dir_methods.py` | `RamenDirection` + entry / aggregate transform strategies |
| `dir_registry.py` | local methods looked up before `src/methods` (both parts) |
| `dir_experiment.py` | `DirectionExperiment`: run/load, `sanity_check`, `table`, `per_domain` |
| `run_direction.py` | CLI for Part A (`--smoke dir`, `--runs a,b`) |
| `agg_configs.py` | Part B arms, augmentation settings, pre-registered rule |
| `agg_methods.py` | `RamenAggregateSweep`, `ViewAugmenter`, arm strategies |
| `agg_experiment.py` | `AggregateSweepExperiment`: run/load, checks, `table`, `source_cosines`, `per_domain` |
| `run_agg.py` | CLI for Part B |
| `logs/`, `smoke/` | run logs; 200-per-domain smoke caches |

Outputs: `new_experiments/results/<DS>_<model>_mixed_nall_bs100_s0_{dir_*,aggsweep}.pkl` and `..._aggsweep_agg.npz`.

## Reproduce

```bash
cd new_experiments/2026-11-30_update_direction
CUDA_VISIBLE_DEVICES=0 python run_direction.py ImageNetC5K 0 --smoke smoke      # dir_off == Ramen check
CUDA_VISIBLE_DEVICES=0 setsid nohup python run_direction.py ImageNetC5K,EuroSAT 0 > logs/gpu0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 python run_agg.py CIFAR10C 0 --smoke smoke               # ramen / shared_-1 checks
CUDA_VISIBLE_DEVICES=1 setsid nohup python run_agg.py ImageNetC5K,EuroSAT,CIFAR10C 0 > logs/agg_gpu1.log 2>&1 < /dev/null &
```
Run times (seed 0): Part A per variant C10C 4 min, C100C 10, IN-C 8.5, DN 37, EuroSAT 2; Part B per dataset C10C 21,
C100C 63, IN-C 35, EuroSAT 11, DN DN_TIME. A first DomainNet Part B run crashed on the stream's last 6-image batch
(`reset_parameters` clears `recent_B`; fixed by writing the first B gradient rows directly), log kept as
`logs/agg_gpu0_crash_lastbatch.log`.
