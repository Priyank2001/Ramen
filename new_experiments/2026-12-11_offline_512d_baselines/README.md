# 2026-12-11 · Offline 512-D VLM TTA Baselines on `NoAdapt` & `Ramen` Features

**Question.** Ramen adapts CLIP in 39,936-D LayerNorm gradient space (1 step of SignSGD per image) while recent training-free VLM TTA methods — **TDA** (CVPR 2024), **DMN-ZS** (CVPR 2024), **Online-TransCLIP** (NeurIPS 2024), and **BCA** (CVPR 2025) — adapt purely in 512-D embedding/logit space with zero backpropagation and no $1/|C|$ gradient dilution.
1. **Standalone (`NoAdapt` features):** Does leaving 39,936-D gradient space for 512-D prototype/cache/whitened-GMM space beat Ramen on our 5 mixed-domain / corruption benchmarks?
2. **Stacked (`Ramen` features):** Since Ramen resets $\theta_i \leftarrow \theta_0$ after every sample, its adapted features $\tilde z_i$ never depend on downstream post-processing. Does stacking a 512-D adapter on top of Ramen's adapted features add to Ramen?

Offline, zero backprop, strictly causal in stream order, seed 0 (October 3090 cache). Nothing in `src/`, `cfg/`, or shared `new_experiments/*.py` is edited.

## Pre-registration (written 2026-12-11, before any full run)

- **Datasets & Noise Floors** (domain-averaged accuracy, floor $= 2 \times (\max - \min)$ of Ramen over seeds 0–4):
  CIFAR-10-C (`0.31`, 150,000 img, 10 classes), CIFAR-100-C (`0.21`, 150,000 img, 100 classes), ImageNet-C 5K (`0.54`, 75,000 img, 1,000 classes), DomainNet (`0.11`, 596,006 img, 345 classes), EuroSAT (`1.51`, 27,000 img, 10 classes).
- **Hyperparameters:** Fixed to each paper's published defaults (zero tuning on these datasets).
- **Sanity gate:** `identity` on `NoAdapt` features == cached `NoAdapt` predictions on `100.00%` of images, and `identity` on `Ramen` features == cached `Ramen` predictions on `100.00%` of images, on all 5 datasets.
- **H1 (Standalone 512-D beats Ramen):** On `NoAdapt` features, `acc(method) − acc(Ramen) > floor` on at least **2 of 5** datasets (and `> −floor` on the rest).
- **H2 (Stacking 512-D on top of Ramen):** On `Ramen` features, `acc(method) − acc(Ramen) > floor` on at least **2 of 5** datasets (and `> −floor` on the rest).
- **H3 (Diagonal $\Sigma$ vs Isotropic $\Sigma$ in Online-TransCLIP):** `transclip_online − transclip_iso > floor` on at least **2 of 5** datasets (testing TransCLIP Table 6d on mixed streams).
- **Verdict per dataset/method:** `> +floor` = works; `< −floor` = hurts; within `±floor` = null.

## Math

**Baseline (Ramen, `references/ramen.md` notation).** Frozen CLIP feature $z_i = f_{\theta_0}(x_i)/\lVert f_{\theta_0}(x_i)\rVert_2$, text head $W \in \mathbb{R}^{C \times 512}$, zero-shot logits $s_i^0 = 100\,z_i^\top W^\top$, $p_i^0 = \operatorname{softmax}(s_i^0)$, $\hat y_i = \arg\max_c p_{ic}^0$, $H_i = -\sum_c p_{ic}^0 \log p_{ic}^0$. Ramen stores $(z_i, \nabla_\theta H_i|_{\theta_0}, H_i)$ in per-class FIFO queues $\mathcal M_{\hat y_i}$, aggregates $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}}g_j$, steps $\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$, outputs adapted feature $\tilde z_i = f_{\theta_i}(x_i)/\lVert\cdot\rVert_2$ and logits $s_i^1 = 100\,\tilde z_i^\top W^\top$, then resets $\theta_i \leftarrow \theta_0$.

Each 512-D adapter below takes a causal stream $(x_i^{\text{feat}}, s_i)$ — either $(z_i, s_i^0)$ (`NoAdapt`) or $(\tilde z_i, s_i^1)$ (`Ramen`) — with $p_i = \operatorname{softmax}(s_i)$ and $\hat y_i = \arg\max_c s_{ic}$:

1. **`tda` (TDA, Karmanov et al., CVPR 2024):** Per-class min-entropy positive cache $\mathcal Q_{p,c}$ (capacity $k_p = 3$) and negative cache $\mathcal Q_{n,c}$ (capacity $k_n = 2$, admitted iff $\tau_l < H_i / \ln C < \tau_h$, storing mask $m_j = \mathbb 1[p_j > p_l]$). Updated before scoring:
   $$s_i^{\text{TDA}} = s_i + \alpha_p \sum_{q \in \mathcal Q_{p,\cdot}} \exp\!\big(-\beta_p(1 - f_i^\top q)\big)\, e_{\hat y_q} + \alpha_n \sum_{q \in \mathcal Q_n} \exp\!\big(-\beta_n(1 - f_i^\top q)\big)\, m_q$$
   with $\alpha_p = 2.0, \beta_p = 5.5, \alpha_n = 0.117, \beta_n = 1.0, [\tau_l, \tau_h] = [0.2, 0.5], p_l = 0.03$.
2. **`dmn_zs` (DMN-ZS, Zhang et al., CVPR 2024):** Per-class min-entropy memory $\mathcal M_c$ (capacity $k = 3$) appended with text vector $w_c$ ($\widehat{\mathcal M}_c = \mathcal M_c \cup \{w_c\}$). Updated before readout:
   $$C_c^d(f_i) = \operatorname{norm}\!\left(\sum_{m \in \widehat{\mathcal M}_c} \exp\!\big(-\beta(1 - f_i^\top m)\big)\, m\right),\qquad P_i^{\text{DMN}} = 0.5\,p_i + 0.5\,\operatorname{softmax}\!\big(100\, f_i^\top (C^d)^\top\big)$$
   with $\beta = 5.5$.
3. **`transclip_online` & `transclip_iso` (TransCLIP, Zanella et al., NeurIPS 2024, causal sliding window):** For each batch $t$ ($B = 100$), form the causal window $\mathcal W_t$ of the latest $W_{\text{win}} = 1{,}000$ images ($\le$ end of batch $t$), build the symmetrized 3-NN affinity $w_{ij} = \max(0, f_i^\top f_j)$, and run 10 BMM iterations:
   $$\mu_c = \frac{\sum_{i\in\mathcal W_t} z_{ic} f_i + \epsilon_0 w_c}{\sum_{i\in\mathcal W_t} z_{ic} + \epsilon_0},\qquad \sigma_h^2 = \max\!\left(\epsilon,\ \frac{1}{|\mathcal W_t|}\sum_{i,c} z_{ic}(f_{ih} - \mu_{ch})^2\right),$$
   $$z_i \leftarrow \operatorname{softmax}_c\!\left(\lambda \log p_{ic} - \frac{1}{2}\sum_{h=1}^{512}\frac{(f_{ih}-\mu_{ch})^2}{\sigma_h^2} + \sum_{j \in \mathcal W_t} w_{ij} z_{jc}\right)$$
   with $\lambda = 1.0, \epsilon = 10^{-4}, \epsilon_0 = 10^{-3}$. Control `transclip_iso` replaces $\sigma_h^2$ by its mean $\bar\sigma^2$ (isotropic $\Sigma$). Predictions are read off only for the current batch $t$.
4. **`bca_pa` & `bca_full` (BCA, Zhou et al., CVPR 2025):** Running prototypes $U$ (init $W$, count $n_1 = 30{,}000$) and conditional prior matrix $V \in \mathbb R^{C\times C}$ (init $I$, count $n_2 = 10$). Causal predict-then-update:
   $$P(U \mid f_i) = \operatorname{softmax}(100\, f_i^\top U^\top),\qquad P(Y \mid f_i) = P(U \mid f_i)\, V.$$
   If $\max_m P(u_m \mid f_i) > \tau$ ($\tau = 0.30$), update row $s = \arg\max_m P(u_m \mid f_i)$: $U_s \leftarrow \operatorname{norm}((C_1[s]U_s + f_i)/(C_1[s]+1))$ (`bca_full` only) and $V_s \leftarrow (C_2[s]V_s + P(Y\mid f_i))/(C_2[s]+1)$.

## Files

| File | Job |
|---|---|
| `README.md` | Pre-registration, math, file table, results, verdicts, mechanism |
| `b512_configs.py` | Datasets, noise floors, paper-default method configs |
| `b512_data.py` | Read-only loader for cached 512-D features, text heads, exact fp16 batch-100 logits |
| `b512_methods.py` | Causal GPU/CPU adapters: `IdentityAdapter`, `TDAAdapter`, `DMNZSAdapter`, `OnlineTransCLIPAdapter`, `BCAAdapter` |
| `test_b512.py` | Unit tests: strict causality and identity degenerations |
| `run_baselines.py` | CLI runner (`--smoke` and full seed-0 runs) |
| `b512_analysis.py` | Pure tables, hypothesis verdicts (H1–H3), per-domain breakdowns |
| `b512_plots.py` | Dot plots vs noise floor, fixed/broken diverging bars, per-domain heatmaps |
| `make_notebook.py` | Generates `01_offline_512d_baselines.ipynb` |
| `01_offline_512d_baselines.ipynb` | Executed report notebook |
| `smoke/`, `results/`, `logs/` | Smoke outputs, full seed-0 predictions/summaries, run logs |

## How to run

```bash
cd new_experiments/2026-12-11_offline_512d_baselines
PY=/home/liyana/anaconda3/envs/tta/bin/python
$PY test_b512.py
CUDA_VISIBLE_DEVICES=0 $PY run_baselines.py --smoke
CUDA_VISIBLE_DEVICES=0 $PY run_baselines.py
```

## Results (seed 0, domain-averaged accuracy; October 3090 cache)

**Sanity checks:** `identity == cached NoAdapt` and `identity == cached Ramen` on **100.0000%** of images on all 5 datasets (`150,000 / 150,000` C10C, `150,000 / 150,000` C100C, `75,000 / 75,000` IN-C, `596,006 / 596,006` DN, `27,000 / 27,000` EuroSAT). All unit tests (`test_b512.py`: strict causality and identity degenerations) pass.

### Standalone (`NoAdapt` features, zero encoder adaptation) vs Ramen

| Method | C10C (f=0.31) | C100C (f=0.21) | IN-C 5K (f=0.54) | DomainNet (f=0.11) | EuroSAT (f=1.51) | Verdict (H1) |
|---|---:|---:|---:|---:|---:|---|
| NoAdapt (ZS) | 61.36 (−11.25) | 37.10 (−9.00) | 27.29 (−5.79) | 55.37 (−1.43) | 48.07 (−14.56) | reference |
| **Ramen** | **72.61** | **46.10** | **33.08** | **56.80** | **62.63** | baseline |
| `tda` | 60.78 (**−11.84**) | 36.13 (**−9.96**) | 25.86 (**−7.22**) | 54.91 (**−1.89**) | 57.91 (**−4.72**) | hurts (0/5) |
| `dmn_zs` | 54.03 (**−18.59**) | 28.69 (**−17.41**) | 21.80 (**−11.28**) | 44.53 (**−12.27**) | 57.26 (**−5.37**) | hurts (0/5) |
| `transclip_online` | 38.95 (**−33.66**) | 26.56 (**−19.53**) | 25.58 (**−7.50**) | 52.04 (**−4.76**) | 63.63 (+1.00) | hurts 4/5, null ES |
| `transclip_iso` (ctrl) | 38.06 (**−34.55**) | 24.83 (**−21.26**) | 25.18 (**−7.89**) | 50.52 (**−6.28**) | 61.13 (−1.50) | control |
| `bca_pa` | 48.84 (**−23.77**) | 35.35 (**−10.74**) | 27.60 (**−5.48**) | 55.07 (**−1.73**) | 29.16 (**−33.47**) | hurts (0/5) |
| `bca_full` | 12.24 (**−60.37**) | 12.89 (**−33.21**) | 27.53 (**−5.55**) | 3.21 (**−53.59**) | 15.34 (**−47.29**) | collapses (0/5) |

### Stacked (`Ramen` adapted features $\tilde z_i$) vs Ramen

| Method | C10C (f=0.31) | C100C (f=0.21) | IN-C 5K (f=0.54) | DomainNet (f=0.11) | EuroSAT (f=1.51) | Verdict (H2) |
|---|---:|---:|---:|---:|---:|---|
| `tda` | 72.41 (−0.20) | 45.74 (**−0.35**) | 32.83 (−0.25) | 56.53 (**−0.27**) | **68.84 (+6.21, +1,676 img)** | EuroSAT only (1/5) |
| `dmn_zs` | 69.60 (**−3.01**) | 40.48 (**−5.62**) | 30.32 (**−2.76**) | 47.86 (**−8.94**) | **71.84 (+9.21, +2,487 img)** | EuroSAT only (1/5) |
| `transclip_online` | 63.80 (**−8.81**) | 38.85 (**−7.24**) | 32.41 (**−0.67**) | 54.64 (**−2.16**) | **83.72 (+21.09, +5,694 img)** | EuroSAT only (1/5) |
| `transclip_iso` (ctrl) | 60.95 (**−11.66**) | 37.46 (**−8.63**) | 32.31 (**−0.77**) | 53.83 (**−2.96**) | **81.83 (+19.20, +5,183 img)** | control |
| `bca_pa` | 71.12 (**−1.49**) | 44.97 (**−1.13**) | 33.37 (+0.29) | 56.52 (**−0.28**) | 48.07 (**−14.56**) | hurts 4/5, null IN-C |
| `bca_full` | 20.45 (**−52.16**) | 20.48 (**−25.61**) | 33.34 (+0.26) | 7.28 (**−49.52**) | 38.41 (**−24.21**) | collapses 4/5 |

### Pre-registered Verdicts

- **H1 (Standalone 512-D beats Ramen):** **FAIL** (`0 of 5` for every method).
- **H2 (Stacked 512-D adds to Ramen):** **FAIL** (at most `1 of 5` — EuroSAT only — and hurts on mixed streams).
- **H3 (Diagonal $\Sigma$ vs Isotropic $\Sigma$ in Online-TransCLIP):** **PASS** (`4 of 5` above floor on both `NoAdapt` and `Ramen`, `5 of 5` positive: `+0.89 / +1.73 / +0.39 / +1.52 / +2.50` on `NoAdapt`; `+2.85 / +1.39 / +0.10 / +0.81 / +1.89` on `Ramen`).

## Why each method makes sense or not (tied to measured numbers)

- **TDA (`tda`):** *Why it should help:* min-entropy positive + negative caches vote directly per class in logit space without $1/|C|$ gradient dilution. *What happened:* standalone it trails Ramen on all 5 datasets (`−1.89` to `−11.84`) and even falls below zero-shot on all 4 mixed streams (`−0.46` to `−1.43`); stacked on Ramen it is null/slightly negative on mixed streams (`−0.20` to `−0.35`) and gains **`+6.21` (+1,676 img)** on single-domain EuroSAT. On mixed streams, a 3-shot min-entropy cache fills with the cleanest domain (e.g. brightness / real photos), so its entries do not match severely corrupted queries, while on single-domain EuroSAT all images share one style.
- **DMN-ZS (`dmn_zs`):** *Why it should help:* unit-normalized query-adaptive prototypes remove TDA's slot-count bias while avoiding 39,936-D gradient noise. *What happened:* hurts severely on all 4 mixed streams (`−11.28` to `−18.59` standalone, `−2.76` to `−8.94` stacked), while gaining **`+9.21` (+2,487 img)** stacked on EuroSAT. Hypothesis: because DMN writes $z_i$ before readout and multiplies $z_i^\top C^d$ by 100 (where visual-visual cosines are ~0.7 vs text-visual ~0.3), self-retrieval plus cross-domain centroid mismatch strongly confirms wrong zero-shot predictions on mixed streams.
- **Online-TransCLIP (`transclip_online` vs `transclip_iso`):** *Why it should help:* diagonal-$\Sigma$ GMM + 3-NN graph + KL anchor fixes CLIP anisotropy and exploits cluster structure. *What happened:* on single-domain EuroSAT it is extraordinary — standalone `63.63%` (`+15.57` over zero-shot) and stacked on Ramen **`83.72%` (`+21.09` over Ramen, +5,694 img; 10,284 fixed vs 658 broken over zero-shot)**. On all 4 mixed streams it hurts sharply (`−4.76` to `−33.66` standalone, `−0.67` to `−8.81` stacked) because one Gaussian per class cannot fit 6 styles or 15 corruptions (consistent with `2026-11-18_gmm_labels`). Crucially, **H3 passes (`4 of 5` above floor on both sources)**: diagonal $\Sigma$ beats isotropic $\Sigma$ on every dataset, confirming CLIP's embedding anisotropy.
- **BCA (`bca_pa`, `bca_full`):** *Why it should help:* `bca_pa`'s conditional prior matrix $V$ learns a soft confusion correction, and `bca_full` nudges text prototypes toward visual features. *What happened:* `bca_pa` is null on ImageNet-C (`+0.29` stacked) and hurts everywhere else (`−0.28` to `−14.56` stacked, `−1.73` to `−33.47` standalone), confirming circularity on miscalibrated sinks. `bca_full` collapses catastrophically on long streams (`3.21%` DN, `12.24%` C10C, `12.89%` C100C, `15.34%` EuroSAT; only IN-C with 1,000 classes and ~75 images/class avoids collapse because $n_1 = 30{,}000$ keeps $U$ near $W$). Updating a sink class's text prototype with thousands of image features bridges the modality gap for that class alone, causing it to absorb the stream.

## One-line verdicts

| Method | Standalone (`NoAdapt`) | Stacked (`Ramen`) |
|---|---|---|
| `tda` | hurts (0/5) | hurts/null on mixed (0/4); works on EuroSAT (+6.21) |
| `dmn_zs` | hurts (0/5) | hurts on mixed (0/4); works on EuroSAT (+9.21) |
| `transclip_online` | hurts 4/5; null EuroSAT (+1.00) | hurts on mixed (0/4); huge win on EuroSAT (+21.09) |
| `transclip_online − transclip_iso` | **works (4/5, H3 PASS)** | **works (4/5, H3 PASS)** |
| `bca_pa` | hurts (0/5) | null IN-C (+0.29); hurts 4/5 |
| `bca_full` | collapses (0/5) | collapses 4/5; null IN-C (+0.26) |

No seeds 1–4 run (H1 and H2 failed). Next: move to Priority 2 (DINOv2 across-queue / global retrieval weighting) and Priority 3 (5,000-image gradient screens for local moment alignment `g^mom` and confident multi-crop marginal targets `g^views`).
