# Hubness on ImageNet: origin, sink contents, Ramen (2026-12-06)

**Question.** The 2026-11-21 check (`../2026-11-21_hubness/`) found that zero-shot CLIP on ImageNet-C piles predictions onto a few classes, and that
correcting this (CSLS, inverted softmax, centring) gives no accuracy. This folder asks why:
- Is the hubness in the ImageNet head, or does the corruption cause it?
- Which classes become hubs, and can they be predicted without labels?
- What is left in the images that fall into a sink?
- What does Ramen do to them?

It is descriptive and fully offline, from cached features and predictions. No GPU, no new method. Labels are used only to describe.

**Verdict.**
- Clean ImageNet has almost no hubness. ImageNet-C's sinks are made by the corruption: each one is the class whose text matches the corruption's look (noise → CRT monitor, contrast → website, frost → window screen).
- In 7 of 15 corruptions, the sink is the class most aligned with that corruption's mean image feature.
- Sink images have lost most of their class evidence, so removing the hub cannot fix them. The optimistic hub-masking bound is +0.50 points, against +5.81 for Ramen.
- Ramen empties the largest sinks. At equal class evidence, it fixes sink errors *more* often than other errors.

## Files

| File | Job |
|---|---|
| `data.py` | `ImageNetView`: features, cosines, labels, domains, zero-shot and Ramen predictions for clean val / ImageNet-C 5K / R-A-Sketch on one 1,000-class head; `sanity()` |
| `analysis.py` | `HubProfile` (hubness per domain), `SinkAlignment` (hub vs mean-feature alignment), `SinkErrors` (sink vs other errors, class-matched control, clean inflow), `RamenOnSinks`, `mask_hubs_gain`, `fix_by_rank` |
| `plots.py` | one function per notebook figure (repo palette) |
| `make_notebook.py` | writes `01_imagenet_hubness.ipynb` (then `jupyter nbconvert --to notebook --execute --inplace`) |
| `01_imagenet_hubness.ipynb` | results notebook: data, sanity, sections 3–7, interpretation, glossary |
| (no `tables/`) | every table is computed in the notebook in a few seconds |

Inputs (read-only):
- caches in `../results/`: `VLMB_ImageNet_*_s0_{NoAdapt,Ramen}`, `ImageNetC5K_*_s{0..4}_Ramen`, `ImageNetC5K_*_s0_NoAdapt`, `ImageNetVariants_*_s0_{NoAdapt,Ramen}`
- the text head `../2026-11-21_hubness/results/ImageNetC5K_text_features.npy`
- class names from `~/data/corruption/ImageNet-C/classnames.txt`

Run: `~/miniconda3/envs/RAMEN/bin/python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace 01_imagenet_hubness.ipynb`.

## Math

Image $i$ in domain $d$ has the normalised zero-shot feature $z_i$ and true label $y_i$. $w_c$ is the normalised text embedding of
class $c$. Let $s_{ic} = z_i^\top w_c$ and $\hat y_i = \arg\max_c s_{ic}$ (Ramen's logits are $100\,s_{ic}$).

- **Hubs.** $N_1(c) = |\{i\in d: \hat y_i = c\}|$ and $T(c) = |\{i \in d: y_i = c\}|$. $H_d$ = the 10 classes with the largest $N_1$ (top 1%).
  Hub share $= \sum_{c\in H_d} N_1(c)/|d|$, against the true share $\sum_{c \in H_d} T(c)/|d|$.
- **Error groups** (among $\hat y_i \neq y_i$):
  - sink error: $\hat y_i\in H_d,\ y_i \notin H_d$
  - other error: $\hat y_i \notin H_d$
  - hub-to-hub: both in $H_d$ (left out of both groups)
- **Evidence.** $r_i = 1 + |\{c: s_{ic} > s_{iy_i}\}|$. $r_i^{\setminus H}$ is the same rank with $H_d$ deleted. *Uses $y_i$: description only.*
- **Alignment** (label-free; needs the domain id). Let $\mu_d$ be the mean $z_i$ over domain $d$ and $\mu_0$ the clean-val mean.
  $a_c = w_c^\top\mu_d$ and $b_c = w_c^\top(\mu_d-\mu_0)$. Reported: the rank of the top hub under $a$ (and $b$). A random class has median rank 500.
- **Class-matched control.** Within each (domain, true class) with both groups: mean $\log_2 r$ (sink) − mean $\log_2 r$ (other).
- **Hub-masking bound** (domain id + whole domain: optimistic). $\hat y_i^{\setminus H} = \arg\max_{c\notin H_d} s_{ic}$.
  - fixed: zero-shot wrong, now right
  - broken: zero-shot right with $y_i\in H_d$
- **Ramen** is cached and unchanged. Write to $\mathcal M_{\hat y_i}$ and retrieve $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}}g_j$. Then take one step $\theta_i=\theta_0-\eta\,\mathrm{sign}(\hat g_i)$, predict and reset. On ImageNet-C: $K=75$, $k=1$, $\beta=0$, $\eta = 0.01$.
  "Fixed" = a zero-shot error that Ramen gets right.

| Symbol | Code | Value |
|---|---|---|
| $H_d$ | `analysis.hubs_of`, `HUB_K` | 10 |
| $r_i$, $r^{\setminus H}_i$ | `true_rank`, `SinkErrors._rank_without_hubs` | — |
| $a_c$, $b_c$ | `SinkAlignment.row` | $\mu_0$ = clean ImageNet val mean |
| masking bound | `mask_hubs_gain` | — |

## Data and sanity

| view | images | domains | zero-shot correct | Ramen s0 correct |
|---|---|---|---|---|
| clean ImageNet val | 50,000 | 1 | 34,401 (68.8%) | 34,465 (68.9%) |
| ImageNet-C 5K, sev 5 | 75,000 | 15 × 5,000 | 20,453 (27.3%) | 24,809 (33.1%) |
| ImageNet-R / A / Sketch | 88,389 | 30,000 / 7,500 / 50,889 | 17,992 / 2,300 / 24,623 | 18,726 / 2,356 / 25,320 |

Sanity check: feature argmax vs the cached NoAdapt predictions agrees on 99.81% (clean) / 99.43% (IN-C) / 99.68% (R/A/Sketch). Every differing row is an
fp16 tie (top-2 gap ≤ 0.04 logit units), as in the 2026-11-21 addendum. Zero-shot is seed-independent, so all hubness numbers are exact. Ramen is seed 0, plus seeds 1–4 on ImageNet-C.

## Results

**Hubness per domain** (share of predictions in the top-10 classes, against the true share of those classes):

| domain | acc | skew $N_1$ | hub share | true share | top hub (predicted / true) |
|---|---|---|---|---|---|
| clean val | 68.8 | 0.6 | 2.3% | 1.0% | infant bed (131 / 50) |
| gaussian / shot / impulse noise | 14.9 / 16.9 / 15.4 | 26.9 / 25.5 / 18.9 | 39.5 / 34.4 / 34.8% | ~1% | CRT monitor (1,193 / 942 / 625, true 3) |
| contrast | 19.1 | 29.0 | 31.7% | 1.0% | website (1,002 / 4) |
| elastic | 14.7 | 11.1 | 25.7% | 1.1% | velvet fabric (318 / 4) |
| frost / snow | 33.0 / 34.0 | 27.9 / 22.4 | 16.3 / 15.8% | ~1% | window screen (514 / 3), umbrella (358 / 6) |
| brightness | 57.2 | 0.9 | 3.2% | 1.5% | baby pacifier (20 / 7) |
| ImageNet-R / A | 60.0 / 30.7 | 2.6 / 3.5 | 8.6 / 9.9% | 10.6 / 12.8% | flamingo (313 / 377), fox squirrel (108 / 100) |
| ImageNet-Sketch | 48.4 | 2.9 | 4.8% | 1.0% | spiral or coil (447 / 51) |

**Alignment.** The top hub has rank 1 by $w_c^\top\mu_d$ in 7 of 15 corruptions: the three noises, snow, frost, contrast and elastic. It has rank 2–4 for pixelate, defocus and glass blur, and rank 76–100 for zoom blur, brightness and JPEG (which have no real sink). Its rank by the shift $b$ is 1 for the noises, frost and fog.

**Sink errors (ImageNet-C):**
- 12,819 of 54,547 zero-shot errors (23.5%) are sink errors: 40–46% of the errors under noise, 38% under contrast, 29% elastic, 23% frost/snow, 5% brightness.
- Median rank of the true class, sink vs other errors: 79–91 vs 19–21 (noise), 68 vs 16 (contrast), 100 vs 23 (elastic), 52 vs 8 (frost).
- With the hubs removed, the top guess is right for 3.4–5.4% of sink errors under noise, contrast and elastic.
- Class-matched control: median log2 rank difference 1.6–1.8 under noise (sink worse in 75–79% of 660–708 class pairs), 2.0 frost, 1.5 contrast, 0.0 brightness.

**Hub-masking bound:**
- ImageNet-C: 845 fixed, 472 broken, net +373 images = **+0.50 points** (+1.1 to +1.4 on noise and contrast, −0.48 brightness). Ramen gains +5.81.
- Clean val: −0.27.

**Ramen (seed 0):**
- Top-hub predictions, zero-shot → Ramen: CRT monitor (gaussian) 1,193 → 38, website (contrast) 1,002 → 25, window screen (frost) 514 → 174, umbrella 358 → 94, velvet fabric 318 → 88, feather boa 146 → 71.
- Pooled fix rate: sink 1,451 of 12,819 (11.3%) vs other 5,742 of 41,618 (13.8%). Seeds 1–4 give 11.1–11.4% vs 13.6–13.9%.
- Within zero-shot true-rank bins, sink errors are fixed more often than other errors: 36.7% vs 27.0% (rank 2–5), 16.4% vs 11.1% (6–20), 7.1% vs 5.4% (21–100), 2.5% vs 2.0% (101–1000).

## Why it does or does not make sense

- **Clean val: hubness is not a problem there.**
  - Expected: CLIP's 1,000-class head has some centrality hubs.
  - What happened:
    - The top hubs absorb 66–95 wrong images each, from 19–36 *neighbouring* classes (cradle → infant bed, wok → hot pot), with median text cosine 0.79–0.83 (random pair 0.63).
    - These are fine-grained confusions. Masking the hubs loses (−0.27).
    - Alignment with the clean mean does not predict prediction counts (Spearman −0.16).
- **ImageNet-C: the corruption creates the sink, as a concept match.**
  - Expected: hubs near the data mean (classic hubness).
  - What happened: the corruption moves the image mean toward a class concept — TV static, a web page, a frosted window, an umbrella in snow, velvet.
    - Under heavy corruption, the top hub is exactly the most aligned class.
    - Its errors come from 456–806 unrelated true classes (text cosine to the sink 0.66–0.72, below the 0.70–0.77 of other errors).
    - "Website" is the most aligned class for 7 corruption means and for R and Sketch, a generic degraded-image direction. But it becomes a real sink only under contrast.
  - This is a measured association, not a causal test. A text probe (e.g. "TV static") or a severity sweep would test it directly; neither was run.
- **Sinks hold images whose evidence is gone, so de-hubbing cannot pay.**
  - The true class is about 3–4× further down in sink errors than in other errors of the same class and corruption.
  - The next guess is right for about 5% of them.
  - This explains the 2026-11-21 result (inverted softmax: hub share 12.6 → 2.0%, accuracy +0.49) and the "de-sinking without fixing" pattern of `../2026-10-18`: freed images have no right answer near the top.
  - The domain-aware masking bound (+0.50) is about the size of the ImageNet-C floor (0.53).
- **Ramen is not hurt by sinks.**
  - Its lower raw fix rate on sink errors is entirely because they keep less evidence (rank composition). At equal rank it fixes them more often, the same over 5 seeds for the pooled rate.
  - Ramen empties the noise and contrast sinks but leaves part of frost / snow / fog / glass blur.
  - Not shown: why those survive. A hypothesis is that the concept match there is in the image content (frost really looks like a window screen) rather than in a uniform texture that the norm-layer step can remove.
- **R / A / Sketch.**
  - R and A have no sinks. Their problem is the 200-of-1,000 label space: 32% (R) and 54% (A) of predictions go to absent classes.
  - Sketch has mild line-drawing hubs (spiral or coil, knot, nematode), not aligned with the domain mean (rank 78).
  - This fits `../2026-10-26_prior_estimation/`: only a marginal or label-space fix helps there.

## Verdicts

- E1 (clean ImageNet has little hubness, hubs are semantic neighbours): **confirmed.**
- E2 (ImageNet-C sinks are corruption concepts, predicted by mean-feature alignment): **confirmed for the 7 large sinks.** Not for blur, brightness or JPEG, which have no strong sink.
- E3 (sink images keep less class evidence, so de-hubbing cannot fix them): **confirmed**, with a class-matched control. Masking bound +0.50 vs Ramen +5.81.
- Ramen vs sinks: **no Ramen weakness.** Fixes sink errors more often at matched rank.
- Direction: **drop hubness correction as an accuracy lever on ImageNet.** Open: whether sink membership is useful as a per-image difficulty signal, and whether the lost evidence is in the feature or only in the head (needs clean counterparts).
