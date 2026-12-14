# 2026-12-11 · Priority 3: 5,000-Image Gradient Screen for Local Moment Alignment (`g^mom`) & Confident Multi-Crop Marginals (`g^views`)

**Question.** `2026-12-03_free_energy` proved that no combination of single-crop logit-based losses (`{entropy, free_energy, mean_logit, pseudo_ce}`) can align with the true-label cross-entropy gradient $g^{CE}_i$ on zero-shot-wrong images, because all of them depend only on $p_i^0$. Can two **genuinely new, non-circular information sources** produce a positive push vector at $\theta_0$ where zero-shot is wrong?
1. **Clean Source ViT Activation Moment Alignment (`mom_single`, `mom_local`, FOA-style):** Matches block-wise (`l = 0..11`) `[CLS]` and spatial patch token means/stds against unlabeled clean ImageNet reference moments — **zero classification head $W$, zero pseudo-labels, zero top-1 confirmation bias**.
2. **Confident Multi-Crop Marginal Target (`views_kl`, TPT/DPE-style):** Runs forward-only inference on $V = 16$ local crops, averages the top-4 lowest-entropy crop posteriors into $\bar p_i^{\text{views}}$, and differentiates $\mathrm{CE}(p_\theta(x_i), \operatorname{sg}[\bar p_i^{\text{views}}])$ — reversing `2026-11-30`'s circular teacher (`sg[p(x_i)]`).
3. **Combined Push Vector (`mom_plus_views`):** Unit-norm sum of `mom_local` (normalization repair) + `views_kl` (multi-crop semantic target).

Nothing in `src/`, `cfg/`, or shared `new_experiments/*.py` is edited. Follows the exact Stage-1 protocol of `2026-12-03_free_energy/screen.py` (`5,000` seeded random test images per dataset, seed 0).

## Pre-registration (written 2026-12-11, before any full run)

- **Datasets:** **EuroSAT** (`clip_vitbase16`, floor `1.51`), **ImageNet-C 5K** (`clip_vitbase16`, floor `0.54`), **DomainNet** (`clip_vitbase32`, floor `0.11`), `5,000` random test images (`50` batches of `100`, seed 0) each.
- **Stage-1 Pass Rules (per candidate arm, passes overall if it passes on ≥ 2 of 3 datasets):**
  - **G1 (First-order ORACLE gradient alignment, identical to `2026-12-03_free_energy`):**
    1. On zero-shot-wrong images: $\operatorname{median}\cos(g_L, g^{CE}) - \operatorname{median}\cos(g_{\text{entropy}}, g^{CE}) \ge +0.10$, **and** $\operatorname{median}\cos(g_L, g^{CE}) > \operatorname{median}\cos_{\text{ctrl}}$.
    2. On zero-shot-right images: $\operatorname{median}\cos(g_L, g^{CE}) \ge 0.50$.
  - **G2 (Own one-step SignSGD accuracy without memory):** Because multi-layer moment alignment acts through non-linear encoder re-encoding (`2026-12-10_same_step`) without touching $W$, we also pre-register the direct 1-step behavioral test: `own_step_acc(L) − zero_shot_acc > floor` **and** `net_fixed(L) > net_fixed(entropy)` on ≥ 2 of 3 datasets.
- **Sanity check:** `oracle_ce` own SignSGD step fixes `> 85%` of zero-shot errors on the smoke subset (verifying `BySampleLayerNorm` per-image gradient extraction and SignSGD step direction).

## Math

At frozen $\theta_0$ (all 52 LayerNorm weight/bias tensors, $D = 39{,}936$), let $c_{i,\ell} \in \mathbb R^{768}$ be the `[CLS]` output and $(m_{i,\ell}, v_{i,\ell}) \in \mathbb R^{768}$ be the spatial patch mean and std after ViT block $\ell \in \{0,\dots,11\}$. Unlabeled clean source moments $(\mu_{\ell,\text{cls}}^{\text{src}}, \sigma_{\ell,\text{cls}}^{\text{src}}, \mu_{\ell,\text{pat}}^{\text{src}}, \sigma_{\ell,\text{pat}}^{\text{src}})$ are computed once on 5,000 clean ImageNet val images.

- **`entropy` (Ramen baseline):** $g_i^{\text{ent}} = \nabla_\theta H(p_i^0)|_{\theta_0}$.
- **`mom_single`:** $g_i^{\text{mom-s}} = \nabla_\theta \sum_{\ell=0}^{11}\big(\lVert c_{i,\ell}-\mu_{\ell,\text{cls}}^{\text{src}}\rVert_2^2 + \lVert m_{i,\ell}-\mu_{\ell,\text{pat}}^{\text{src}}\rVert_2^2 + \lVert v_{i,\ell}-\sigma_{\ell,\text{pat}}^{\text{src}}\rVert_2^2\big)\big|_{\theta_0}$.
- **`mom_local`:** Retrieve $M=31$ nearest visual neighbors $\mathcal N_{31}(z_i)$ from a causal 2,000-image buffer; let $\tilde\mu_{i,\ell}, \tilde\sigma_{i,\ell}$ be the mean and std of $\{c_{i,\ell}(\theta_i)\} \cup \{\operatorname{sg}[c_{j,\ell}]\}_{j\in\mathcal N_{31}(z_i)}$:
  $$g_i^{\text{mom-l}} = \nabla_\theta \sum_{\ell=0}^{11}\Big((M+1)\lVert\tilde\mu_{i,\ell}-\mu_{\ell,\text{cls}}^{\text{src}}\rVert_2^2 + (M+1)\lVert\tilde\sigma_{i,\ell}-\sigma_{\ell,\text{cls}}^{\text{src}}\rVert_2^2 + \lVert m_{i,\ell}-\mu_{\ell,\text{pat}}^{\text{src}}\rVert_2^2 + \lVert v_{i,\ell}-\sigma_{\ell,\text{pat}}^{\text{src}}\rVert_2^2\Big)\Big|_{\theta_0}.$$
- **`ent_plus_mom`:** $g_i^{\text{ent+mom}} = g_i^{\text{ent}}/\lVert g_i^{\text{ent}}\rVert_2 + 0.5\, g_i^{\text{mom-l}}/\lVert g_i^{\text{mom-l}}\rVert_2$ (adds prediction-free local moment repair to entropy).
- **`views_kl`:** Forward-only zero-shot posteriors on $V=16$ views (original view 0 + 15 random crops of area `[0.50, 0.95]` + flip), $\bar p_i^{\text{views}} = \frac{1}{4}\sum_{v \in \text{top-4 lowest } H} p^0(a_v(x_i))$; $g_i^{\text{views}} = \nabla_\theta \mathrm{CE}(p_\theta(x_i), \operatorname{sg}[\bar p_i^{\text{views}}])\big|_{\theta_0}$.
- **`mom_plus_views`:** $g_i^{\text{comb}} = g_i^{\text{mom-l}}/\lVert g_i^{\text{mom-l}}\rVert_2 + g_i^{\text{views}}/\lVert g_i^{\text{views}}\rVert_2$.
- **`oracle_ce` (ORACLE, uses true label $y_i$):** $g_i^{CE} = \nabla_\theta \mathrm{CE}(s_i, y_i)\big|_{\theta_0}$.

## Files

| File | Job |
|---|---|
| `README.md` | Pre-registration, math, file table, results, mechanism & verdicts |
| `gs_moments.py` | `BlockActivationRecorder`, `get_or_compute_clean_moments`, `CausalActivationBuffer` |
| `gs_views.py` | `ConfidentMultiCropTarget` (forward-only 16-crop top-4 marginal target) |
| `screen_new_info.py` | `NewInfoGradientScreen`, CLI (`--smoke`, `--batches 50`, `--summary`) |
| `make_notebook.py` | Generates `01_new_info_grad_screen.ipynb` |
| `01_new_info_grad_screen.ipynb` | Executed report notebook |
| `clean_moments/`, `smoke/`, `screen/`, `logs/` | Clean reference moments, smoke/full screen `.npz` outputs, logs |

## Results (Stage 1 Screen, seed 0, 5,000 random test images per dataset)

**Pipeline sanity check (`oracle_ce` own SignSGD step):** Fixes `1,804` of `2,390` errors on DomainNet (`52.20% → 88.14%`), `2,855` of `3,667` on ImageNet-C (`26.66% → 83.42%`), and `2,423` of `2,605` on EuroSAT (`47.90% → 95.96%`).
**Forward-only 16-view top-4 marginal target accuracy (`views_target_pred` vs zero-shot):** DomainNet `52.74%` (`+0.54` pts over `52.20%`), ImageNet-C `26.32%` (`−0.34` pts vs `26.66%`), EuroSAT `45.44%` (`−2.46` pts vs `47.90%`).

### Table 1: Median Cosine Alignment with ORACLE True-Label CE Gradient $g_i^{CE}$

| Arm | DN right | DN wrong (Δent) | IN-C right | IN-C wrong (Δent) | EuroSAT right | EuroSAT wrong (Δent) | G1 Passes |
|---|---:|---:|---:|---:|---:|---:|---|
| `entropy` (Ramen value) | +0.991 | −0.365 (0.000) | +0.960 | −0.115 (0.000) | +0.973 | −0.249 (0.000) | baseline |
| `mom_single` | −0.077 | −0.041 (+0.323) | −0.023 | **+0.066 (+0.181)** | −0.119 | +0.027 (+0.276) | 0 of 3 |
| `mom_local` | +0.016 | −0.065 (+0.300) | +0.258 | **+0.054 (+0.170)** | −0.079 | −0.038 (+0.212) | 0 of 3 |
| `ent_plus_mom` | +0.884 | −0.331 (+0.034) | +0.865 | −0.068 (+0.048) | +0.861 | −0.228 (+0.021) | 0 of 3 |
| **`views_kl`** | **+0.885** | **+0.043 (+0.408)** | +0.484 | **+0.108 (+0.224)** | +0.769 | −0.077 (+0.172) | **1 of 3 (DN; IN-C 0.484 right)** |
| `mom_plus_views` | +0.543 | −0.016 (+0.349) | +0.461 | **+0.100 (+0.215)** | +0.392 | −0.080 (+0.169) | 0 of 3 |
| `oracle_ce` (**ORACLE**) | +1.000 | +1.000 (+1.365) | +1.000 | +1.000 (+1.115) | +1.000 | +1.000 (+1.249) | ORACLE |

*(Controls $\cos(g_L(i), g_{i-1}^{CE})$ on wrong images are within $[-0.014, +0.016]$ across all arms and datasets.)*

### Table 2: Own One-Step SignSGD Accuracy (No Memory, $\eta = 0.01$)

| Arm | DomainNet (ZS 52.20%, f=0.11) | ImageNet-C (ZS 26.66%, f=0.54) | EuroSAT (ZS 47.90%, f=1.51) | G2 Passes |
|---|---|---|---|---|
| `entropy` | 53.16% (+0.96; 96 fix / 48 brk) | 29.58% (+2.92; 228 fix / 82 brk) | 48.28% (+0.38; 172 fix / 153 brk) | baseline |
| `mom_single` | 40.38% (−11.82; 144 / 735) | 18.20% (−8.46; 258 / 681) | 24.60% (−23.30; 349 / 1,514) | 0 of 3 |
| `mom_local` | 46.36% (−5.84; 196 / 488) | **29.86% (+3.20; 387 / 227)** | 28.10% (−19.80; 319 / 1,309) | 1 of 3 (IN-C) |
| **`ent_plus_mom`** | **53.40% (+1.20; 112 / 52)** | **29.76% (+3.10; 235 / 80)** | 48.10% (+0.20; 168 / 158) | **2 of 3 (PASS)** |
| `views_kl` | 43.04% (−9.16; 262 / 720) | 18.52% (−8.14; 313 / 720) | 33.58% (−14.32; 416 / 1,132) | 0 of 3 |
| `mom_plus_views` | 43.76% (−8.44; 278 / 700) | 20.78% (−5.88; 378 / 672) | 33.38% (−14.52; 408 / 1,134) | 0 of 3 |
| `oracle_ce` (**ORACLE**) | 88.14% (+35.94; 1,804 / 7) | 83.42% (+56.76; 2,855 / 17) | 95.96% (+48.06; 2,423 / 20) | ORACLE |

## Why each method makes sense or not (tied to measured numbers)

- **FOA-style Activation Moment Alignment (`mom_local` vs `mom_single`, `ent_plus_mom`):**
  - *Why it should help:* Matching multi-layer ViT block `[CLS]` + patch moments to clean ImageNet moments repairs corrupted intermediate representations without passing through $W$, avoiding entropy's wrong-image self-confirmation.
  - *What happened:* **Domain-manifold dependent.** On **ImageNet-C** (whose true underlying clean manifold *is* ImageNet!), `mom_local` lifts wrong-image cosine from `−0.115` to **`+0.054`**, lifts right-image cosine from `−0.023` (`mom_single`) to **`+0.258`** (proving the 31-NN local group variance term matters!), and **beats single-image entropy on 1-step accuracy (`29.86%` vs `29.58%`, fixing `387` errors vs `228` — 1.7× as many fixes without touching $W$!)**. Conversely, on **EuroSAT** (`−19.80` pts) and **DomainNet** (`−5.84` pts), pulling aerial satellite tiles or quickdraw sketches toward *natural ImageNet photo moments* distorts valid non-photographic features. Blending `0.5 * norm(g_mom_local)` into `norm(g_ent)` (`ent_plus_mom`) **passes G2 (`2 of 3`: DomainNet `+1.20` vs `+0.96`, ImageNet-C `+3.10` vs `+2.92`)**, adding net fixes without inflating breaks.
- **Confident Multi-Crop Marginals (`views_kl`):**
  - *Why it should help:* Confident local crops could escape global sink errors and supply a de-sunk KL target.
  - *What happened:* Reversing `2026-11-30`'s teacher direction *did* flip wrong-image cosine alignment strongly positive (`−0.365 → +0.043` on DN, passing G1; `−0.115 → +0.108` on IN-C, `cos_right = 0.484`) and fixed `1.4–2.7×` more errors than `entropy` (`262` vs `96` DN; `313` vs `228` IN-C). **Yet its own SignSGD step lost `−8.14` to `−14.32` pts because it broke `9–15×` more zero-shot-right images (`720` vs `48` DN; `720` vs `82` IN-C)!** Two measured reasons: (1) 16-crop top-4 marginal accuracy (`52.74%` DN, `26.32%` IN-C, `45.44%` EuroSAT) barely improves on single-crop zero-shot (`+0.54`, `−0.34`, `−2.46`), far short of the 25% error-correction bar from `2026-11-04_pseudo_label_values`; (2) for confident right images, $\nabla H(p) \approx 0$ naturally damps updates, whereas `CE(p, p_views)` pulls toward softer crop runner-ups and SignSGD (`±0.01`) steps full distance across fine-grained boundaries.

## One-line verdicts

| Candidate | G1 (Cosine Screen) | G2 (1-Step Accuracy) | Verdict |
|---|---|---|---|
| `mom_single` | FAIL (0/3) | FAIL (0/3) | **hurts** (lacks cross-sample `[CLS]` variance term) |
| `mom_local` | FAIL (0/3, right cos < 0.5) | 1/3 (**works on IN-C +3.20**, hurts DN/ES) | **manifold-specific**: works only when clean source matches test domain |
| `ent_plus_mom` | FAIL (0/3, wrong Δ < 0.10) | **PASS (2/3: DN +1.20, IN-C +3.10 > entropy)** | **modest positive** (+0.18 to +0.24 over own-entropy step) |
| `views_kl` | 1/3 (DN pass; IN-C 0.484 right) | FAIL (0/3, −8.1 to −14.3) | **dead end for SignSGD** (16× forward cost, breaks right images) |
| `mom_plus_views` | FAIL (0/3) | FAIL (0/3) | **hurts** (inherits `views_kl` right-image breaks) |
