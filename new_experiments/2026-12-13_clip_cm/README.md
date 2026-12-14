# 2026-12-13 · clip_cm: dino_cm with CLIP features only

**Question.** dino_cm beats Ramen by +2.2 to +5.3 on 6 of 7 datasets (`2026-12-12_dino_push_all`, seeds 0–4). Its
mechanism is true-class-queue selection (`2026-12-13_dino_cm_mechanism`). How much of that gain needs DINOv2? Here the
same method runs with every DINOv2 feature $u_i$ replaced by the CLIP feature $z_i$ that Ramen already computes. There
is then no second encoder and no 88 ms per batch for the DINOv2 embed.

**Prior evidence.** `2026-12-07_class_mean_push` `cm_global` is nearly the same arm. It had the same centred,
std-matched class-mean weights with $T = 3$ on CLIP $z$, but used Ramen's CLIP search with the full $\beta$ and
std-matched over all classes. It gave +0.75 ± 0.11 on ImageNet-C (seeds 0–4) and +0.56 on EuroSAT (seed 0), probably on
the other server. That run never covered ImageNet-R/A/Sketch, ImageNet-V2, Aircraft or CIFAR-100-C under dino_cm's exact
recipe.

## Pre-registration (written 2026-12-13, after the smoke gate, before any full run)

- **Data.** Mixed stream, batch 100, the 7 datasets of 12-12: ImageNet-V2 (10,000), FGVC-Aircraft (3,333), EuroSAT
  (27,000), ImageNet-C 5K (75,000), ImageNet-R/A/Sketch (88,389), CIFAR-100-C (150,000), DomainNet (596,006).
- **Seed 0 only (screen).** A seed sets the stream order, which is the same for Ramen, dino_cm and clip_cm, so the
  comparison is paired. Ramen, dino_cm and the seed-0 sweep are reused read-only from `2026-12-12_dino_push_all/results`.
- **Frozen recipe.** dino_cm's settings unchanged: $T = 3$, $\beta_{\text{search}} = 0.5\beta$, and $k$, $K$, $\eta$
  from Ramen.yaml. No tuning.
- **Quantities.**
  - $G_{\text{clip}}$ = clip_cm − Ramen and $G_{\text{dino}}$ = dino_cm − Ramen.
  - Retained share $G_{\text{clip}} / G_{\text{dino}}$.
  - Floor = the 12-12 floor: max of this server's $2(\max-\min)$ of Ramen over seeds 0–4 and the 3090 floor.
- **Expectation** (from `cm_global`): $G_{\text{clip}} \approx$ +0.5–0.8 on the 1,000-class sets, i.e. ≤ 20% of
  $G_{\text{dino}}$.
- **H1 (DINOv2 is needed).** clip_cm retains < 25% of dino_cm's gain on ≥ 5 of the 6 datasets where dino_cm works
  (all except Aircraft).
- **H2 (CLIP-only is still a method).** Reported per dataset: $G_{\text{clip}}$ > floor ("above floor"),
  < −floor, or null. Datasets above the floor at seed 0 get seeds 1–4 as a follow-up; seed 0 alone is not a result.
- **Readouts** (descriptive, not tests).
  - Offline top-1 of the CLIP class means vs DINOv2 class means vs zero-shot.
  - Mean queue weight on the true class over zero-shot-wrong images: clip_cm (true class among its logged top-5
    weights, else 0, so a lower bound) vs dino_cm and zs_prob (sweep log).
  - Median $N_{\text{eff}}$.
  - Fixed and broken counts vs Ramen.
- **Gates** (100.00% required before any number is read):
  1. `RamenClipZsProbGate`, i.e. clip_cm's code path with zs_prob weights and Ramen's $\beta$, equals the sweep's
     `zs_prob` column. Smoke runs on ImageNet-V2, Aircraft, CIFAR-100-C and DomainNet at n = 200/domain; full seed 0
     on ImageNet-V2 and EuroSAT. **Smoke passed 100.00% (2026-12-13).**
  2. In every run, the stored "second key" equals Ramen's CLIP key bitwise in every queue slot.

## Method

Ramen's notation (`references/ramen.md`). dino_cm, from 12-12:
$$\mu_c = \operatorname{norm}\Big(\sum_{m\in\mathcal M_c} e^{-H_m}u_m\Big),\quad \bar\mu = \tfrac{1}{|C_i|}\sum_{c\in C_i}\mu_c,\quad \tilde s_{ic} = \operatorname{norm}(u_i-\bar\mu)^\top\operatorname{norm}(\mu_c-\bar\mu),$$
$$s^{\text{cm}}_{ic} = \frac{\tilde s_{ic}-\operatorname{mean}_c \tilde s_{i\cdot}}{\operatorname{std}_c \tilde s_{i\cdot}}\operatorname{std}_c s_{i,C_i},\qquad w_{ic} = \operatorname{softmax}_c(s^{\text{cm}}_{i}/T),$$
$$\hat g_i = \sum_{c\in C_i} w_{ic}\sum_{j\in\mathcal N^{c}_k(i)} e^{-H_j}e^{-\beta_{\text{s}}\lVert u_i-u_j\rVert}g_j,\qquad \theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i).$$

**clip_cm** sets $u_i := z_i = f_{\theta_0}(x_i)/\lVert f_{\theta_0}(x_i)\rVert$ (fp16, the cache's own key) everywhere:
in the class means, in the score and in the within-queue search. $\mathcal N^c_k$ is the top-$k$ over the fp16 CLIP
distances, as Ramen does. Everything else is dino_cm. No term uses true labels.

| Symbol | Code | Value |
|---|---|---|
| $u_i := z_i$ | `RamenClipCM.forward` (`u = feats.detach().to(fp16)`) | — |
| $T$ | `cm_T` | 3.0 |
| $\beta_{\text{s}}$ | `beta_scale * beta` | 0.5 × Ramen.yaml $\beta$ |
| $k, K, \eta$ | Ramen.yaml | per dataset |

## Files

| File | Job |
|---|---|
| `cc_configs.py` | paths, run names, frozen cfg, dataset order, gate datasets |
| `cc_methods.py` | `RamenClipCM(RamenDinoCM)` (method, logs `_cc.npz`); `RamenClipZsProbGate` (gate only) |
| `cc_harness.py` | `ClipCMDataset`: symlinks baselines, runs, gate, seed-0 summary row with readouts |
| `run_cc.py` | CLI: `smoke`, `gate`, `seeds <ds> <seeds>`, `summary` |
| `launch.sh`, `worker.sh`, `jobs.txt` | full gate on GPU 1, then one queue worker per GPU |
| `results/`, `smoke/`, `logs/` | caches (`*_clip_cm.pkl` + `_cc.npz`, symlinked baselines), logs |

## Results

Pending.
