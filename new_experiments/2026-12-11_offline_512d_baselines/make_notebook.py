"""Generate 01_offline_512d_baselines.ipynb following .agents/skills/ramen-experiment/references/notebook.md.

Usage:
    /home/liyana/anaconda3/envs/tta/bin/python make_notebook.py
"""
import json
import os


def md_cell(text):
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in text.strip('\n').splitlines()],
    }


def code_cell(code):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [line + '\n' for line in code.strip('\n').splitlines()],
    }


CELLS = [
    md_cell(r"""
# Offline 512-D VLM TTA Baselines on `NoAdapt` & `Ramen` Features

**Question.** Does adapting CLIP in 512-D embedding/logit space (TDA, DMN-ZS, Online-TransCLIP with diagonal $\Sigma$, BCA) beat Ramen's 39,936-D LayerNorm gradient step standalone (`NoAdapt` features), or add accuracy when stacked on top of Ramen's adapted features (`Ramen` features)?

**Hypothesis.**
- **H1 (Standalone):** A 512-D method on `NoAdapt` features beats Ramen by more than the noise floor on $\ge 2$ of 5 datasets without hurting on the rest.
- **H2 (Stacked):** A 512-D method on `Ramen` features beats Ramen by more than the noise floor on $\ge 2$ of 5 datasets without hurting on the rest.
- **H3 (Anisotropy):** Shared diagonal covariance $\Sigma$ (`transclip_online`) beats isotropic covariance (`transclip_iso`) by more than the floor on $\ge 2$ of 5 datasets.

**Why this test.** Completely offline, zero backprop, strictly causal replay on already-cached 512-D features (`NoAdapt_feats.npy` and `Ramen_feats.npy`), answering whether the headroom sits in 512-D prototype/whitened-logit space vs 39,936-D gradient space before any new GPU training.

**Variants (paper defaults, zero tuning, zero true labels).**
| Run name | What it changes | Uses true labels? |
|---|---|---|
| `identity` | Unchanged logits (`100 * feats @ W.T`, sanity check) | No |
| `tda` | Positive ($k_p=3$) + negative ($k_n=2$) min-entropy caches (Karmanov et al., CVPR 2024) | No |
| `dmn_zs` | Sample-adaptive $L_2$-normalized visual+text prototypes ($k=3$, Zhang et al., CVPR 2024) | No |
| `transclip_online` | Causal 1,000-sample sliding-window BMM GMM + 3-NN Laplacian + shared diagonal $\Sigma$ (Zanella et al., NeurIPS 2024) | No |
| `transclip_iso` | Matched isotropic-$\Sigma$ control for Online-TransCLIP | No |
| `bca_pa` | Bayesian Class Adaptation, conditional prior matrix $V$ only (Zhou et al., CVPR 2025) | No |
| `bca_full` | Bayesian Class Adaptation, LA + PA ($\tau=0.30, n_1=30{,}000, n_2=10$) | No |

**Data.** Seed-0 mixed streams (October 3090 cache): CIFAR-10-C (150,000, 10 classes, ViT-B/32), CIFAR-100-C (150,000, 100 classes, ViT-B/16), ImageNet-C 5K (75,000, 1,000 classes, ViT-B/16), DomainNet (596,006, 345 classes, ViT-B/32), EuroSAT (27,000, 10 classes, ViT-B/16).

**Seeds.** Seed 0 screen (stream order fixed by seed 0). Seeds 1–4 only for methods clearing H1 or H2.

**How the runs were produced.** `CUDA_VISIBLE_DEVICES=0 /home/liyana/anaconda3/envs/tta/bin/python run_baselines.py > logs/full_s0.log 2>&1`; outputs in `results/<ds>_s0_nall_{preds.npz,summary.json}`.

**What counts as a result.** Domain-averaged accuracy gain over Ramen $>$ noise floor ($2 \times$ range of Ramen over seeds 0–4: C10C `0.31`, C100C `0.21`, IN-C `0.54`, DN `0.11`, EuroSAT `1.51`).

**How to read this notebook.** §0b Math → §1 Setup → §2 Data overview → §3 Sanity check → §4 Results (Standalone & Stacked + H1–H3 verdicts) → §5 Mechanism & Per-domain breakdown → §6 Interpretation → §7 Glossary.
"""),
    md_cell(r"""
## 0b. Method: mathematical formulation

**Baseline (Ramen, shared notation from `references/ramen.md`).** For image $x_i$ in stream order, $z_i = f_{\theta_0}(x_i)/\lVert f_{\theta_0}(x_i)\rVert_2$, $W \in \mathbb{R}^{C \times 512}$ text head, $s_i^0 = 100\,z_i^\top W^\top$, $p_i^0 = \operatorname{softmax}(s_i^0)$, $\hat y_i = \arg\max_c p_{ic}^0$, $H_i = -\sum_c p_{ic}^0 \log p_{ic}^0$, $g_i = \nabla_\theta H_i|_{\theta_0}$. Ramen writes $(z_i, g_i, H_i)$ to $\mathcal M_{\hat y_i}$, aggregates $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$, updates $\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$, outputs adapted feature $\tilde z_i = f_{\theta_i}(x_i)/\lVert\cdot\rVert_2$ and logits $s_i^1 = 100\,\tilde z_i^\top W^\top$, then resets $\theta_i \leftarrow \theta_0$.

Each 512-D adapter runs causally on $(f_i, s_i) \in \{(z_i, s_i^0),\, (\tilde z_i, s_i^1)\}$ with $p_i = \operatorname{softmax}(s_i)$:

1. **TDA (`TDAAdapter`):** Min-entropy positive cache $\mathcal Q_{p,c}$ ($k_p=3$) and negative cache $\mathcal Q_{n,c}$ ($k_n=2$, admitted iff $\tau_l < H_i/\ln C < \tau_h$ with mask $m_j = \mathbb 1[p_j > p_l]$):
$$s_i^{\text{TDA}} = s_i + \alpha_p \sum_{q\in\mathcal Q_p} \exp\!\big(-\beta_p(1 - f_i^\top q)\big)\, e_{\hat y_q} + \alpha_n \sum_{q\in\mathcal Q_n} \exp\!\big(-\beta_n(1 - f_i^\top q)\big)\, m_q.$$
2. **DMN-ZS (`DMNZSAdapter`):** Min-entropy memory $\mathcal M_c$ ($k=3$) appended with text anchor $w_c$ ($\widehat{\mathcal M}_c = \mathcal M_c \cup \{w_c\}$):
$$C_c^d(f_i) = \operatorname{norm}\!\left(\sum_{m\in\widehat{\mathcal M}_c} \exp\!\big(-\beta(1 - f_i^\top m)\big)\, m\right),\qquad P_i^{\text{DMN}} = 0.5\,p_i + 0.5\,\operatorname{softmax}\!\big(100\, f_i^\top (C^d)^\top\big).$$
3. **Online-TransCLIP (`OnlineTransCLIPAdapter`):** Causal window $\mathcal W_t$ of the latest $W_{\text{win}}=1{,}000$ images (updated per batch of $B=100$), symmetrized 3-NN affinity $w_{ij}=\max(0, f_i^\top f_j)$, 10 BMM iterations:
$$\mu_c = \frac{\sum_{i\in\mathcal W_t} z_{ic} f_i + \epsilon_0 w_c}{\sum_{i\in\mathcal W_t} z_{ic} + \epsilon_0},\qquad \sigma_h^2 = \max\!\left(\epsilon,\ \frac{1}{|\mathcal W_t|}\sum_{i,c} z_{ic}(f_{ih}-\mu_{ch})^2\right),$$
$$z_i \leftarrow \operatorname{softmax}_c\!\left(\lambda\log p_{ic} - \frac{1}{2}\sum_{h=1}^{512}\frac{(f_{ih}-\mu_{ch})^2}{\sigma_h^2} + \sum_{j\in\mathcal W_t} w_{ij} z_{jc}\right).$$
Control `transclip_iso` sets $\sigma_h^2 \leftarrow \frac{1}{512}\sum_{h'} \sigma_{h'}^2$.
4. **BCA (`BCAAdapter`):** Running $U$ (init $W$, count $n_1=30{,}000$) and $V \in \mathbb R^{C\times C}$ (init $I$, count $n_2=10$); predict $P(U|f_i) = \operatorname{softmax}(100\,f_i^\top U^\top)$, $P(Y|f_i) = P(U|f_i)V$; update row $s = \arg\max P(U|f_i)$ iff $\max P(U|f_i) > \tau$ ($\tau=0.30$).

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $k_p, \alpha_p, \beta_p$ | TDA positive cache | `TDAAdapter` | `pos_k, pos_alpha, pos_beta` | `3, 2.0, 5.5` |
| $k_n, \alpha_n, \beta_n, p_l$ | TDA negative cache | `TDAAdapter` | `neg_k, neg_alpha, neg_beta, neg_p_l` | `2, 0.117, 1.0, 0.03` |
| $k, \beta, \alpha_t, \alpha_d$ | DMN-ZS memory & blend | `DMNZSAdapter` | `k, beta, alpha_t, alpha_d` | `3, 5.5, 0.5, 0.5` |
| $W_{\text{win}}, \lambda, \text{knn}$ | Online-TransCLIP window | `OnlineTransCLIPAdapter` | `window, lam, knn, diagonal` | `1000, 1.0, 3, True/False` |
| $\tau, n_1, n_2$ | BCA gate & pseudo-counts | `BCAAdapter` | `tau, n1, n2, update_la, update_pa` | `0.30, 30000, 10` |
"""),
    md_cell("## 1. Setup"),
    code_cell("""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '.')

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from b512_configs import DATASETS
from b512_analysis import (
    load_all, dataset_overview, summary_table, detailed_dataset_table,
    verdict_table, per_domain_deltas, mechanism_table,
)
from b512_plots import plot_gain_vs_floor, plot_fixed_broken

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 160)
loaded = load_all()
print('Loaded datasets:', list(loaded.keys()))
"""),
    md_cell("## 2. The data the code ran on"),
    code_cell("display(dataset_overview(loaded))"),
    md_cell("## 3. Sanity check"),
    code_cell("""
# Exactness verified at runtime inside run_baselines.py (assert same == N for every dataset & source).
with open('logs/full_s0.log') as f:
    for line in f:
        if '[SANITY' in line:
            print(line.strip())
"""),
    md_cell("## 4. Results: Standalone (`NoAdapt`) and Stacked (`Ramen`) vs Ramen"),
    code_cell("""
print('=== Standalone (NoAdapt features) vs Ramen (domain-averaged %) ===')
display(summary_table(loaded, 'NoAdapt'))

print('\\n=== Stacked (Ramen features) vs Ramen (domain-averaged %) ===')
display(summary_table(loaded, 'Ramen'))

print('\\n=== Pre-registered Hypothesis Verdicts (H1–H3) ===')
display(verdict_table(loaded))
"""),
    code_cell("""
fig1 = plot_gain_vs_floor(loaded, 'NoAdapt', 'Standalone 512-D adapters (NoAdapt features) vs Ramen')
plt.show()

fig2 = plot_gain_vs_floor(loaded, 'Ramen', 'Stacked 512-D adapters (Ramen features) vs Ramen')
plt.show()
"""),
    md_cell("## 5. Mechanism and per-domain breakdown"),
    code_cell("""
print('=== Mechanism diagnostics ===')
display(mechanism_table(loaded))

for ds in ['ImageNetC5K', 'DomainNet', 'EuroSAT']:
    if ds in loaded:
        print(f'\\n=== {DATASETS[ds]["label"]} detailed table ===')
        display(detailed_dataset_table(loaded, ds))
"""),
    code_cell("""
for ds in ['ImageNetC5K', 'DomainNet', 'EuroSAT']:
    if ds in loaded:
        fig = plot_fixed_broken(loaded, ds, 'Ramen')
        plt.show()
"""),
    code_cell("""
for ds in ['DomainNet', 'ImageNetC5K']:
    if ds in loaded:
        print(f'=== {DATASETS[ds]["label"]} per-domain Δ vs Ramen (Ramen features) ===')
        display(per_domain_deltas(loaded, ds, 'Ramen'))
"""),
    md_cell("""
## 6. Interpretation

- **H1 fails (0 of 5 datasets for every standalone 512-D method).** On all four mixed-domain / corruption benchmarks (CIFAR-10-C, CIFAR-100-C, ImageNet-C 5K, DomainNet), none of TDA, DMN-ZS, Online-TransCLIP, or BCA even beats zero-shot CLIP (`NoAdapt`), let alone Ramen (trailing Ramen by `−1.73` to `−60.37` pts). Only on single-domain EuroSAT does standalone `transclip_online` reach `63.63%` (`+1.00` vs Ramen, within the `1.51` floor). **Takeaway:** On severe corruptions and multi-domain streams, Ramen's 39,936-D LayerNorm step performs genuine encoder-level feature repair that frozen-encoder 512-D caches cannot replace.
- **H2 fails overall (1 of 5 datasets), revealing a sharp single-domain vs mixed-domain split.**
  - On **single-domain EuroSAT**, stacking 512-D adaptation on top of Ramen's adapted features produces massive complementary gains: `TDA` `+6.21` (`68.84%`, +1,676 img), `DMN-ZS` `+9.21` (`71.84%`, +2,487 img), and **`Online-TransCLIP` `+21.09` (`83.72%`, +5,694 img; 10,284 fixed vs 658 broken over zero-shot)**.
  - On **all four mixed-domain / mixed-corruption streams**, stacking hurts or is null (`TDA` `−0.20` to `−0.35`, `DMN-ZS` `−2.76` to `−8.94`, `Online-TransCLIP` `−0.67` to `−8.81`, `BCA-PA` `+0.29` null on IN-C and `−0.28` to `−1.49` elsewhere). Single-prototype / single-Gaussian / 3-shot caches cannot represent 6 styles or 15 corruptions simultaneously, and `BCA-full` (LA) collapses catastrophically on long streams (`3.21%` DomainNet, `12.24%` CIFAR-10-C) because updating a frequent sink class's text prototype with image features bridges the modality gap for that class alone ("rich get richer" sink collapse).
- **H3 passes (4 of 5 datasets above floor on both `NoAdapt` and `Ramen`, 5 of 5 positive).** Shared diagonal covariance $\\Sigma$ (`transclip_online`) consistently beats isotropic $\\Sigma$ (`transclip_iso`) by `+0.39` to `+2.50` (`NoAdapt`) and `+0.10` to `+2.85` (`Ramen`), confirming that CLIP's embedding space is strongly anisotropic (`median max/min variance ratio` measured in §5) and that data-scale diagonal whitening improves embedding geometry even under domain mixing.
- **Caveats & Next Step.** Single-seed (seed 0) screen; no seeds 1–4 are run because neither H1 nor H2 cleared the pre-registered `>= 2 of 5` bar. This rules out replacing Ramen with frozen-encoder 512-D VLM adapters on mixed streams. The next decisive experiments should target **genuinely new information for the encoder push vector itself**: (1) **DINOv2** across-queue / global retrieval weighting (Priority 2), and (2) **5,000-image gradient screens** for local-neighborhood activation moment alignment (`g^mom`, FOA-style) and confident multi-crop marginal targets (`g^views`) (Priority 3).
"""),
    md_cell("""
## 7. Glossary

| Term | Meaning |
|---|---|
| **Domain-averaged accuracy** | Mean of per-domain classification accuracies (headline metric; differs from pooled accuracy on imbalanced DomainNet). |
| **Noise floor** | $2 \\times (\\max - \\min)$ of Ramen's domain-averaged accuracy over seeds 0–4; a gain is real only if it clears this bar. |
| **Standalone (`NoAdapt` features)** | Running a 512-D adapter on frozen zero-shot CLIP embeddings $z_i$ (zero encoder adaptation). |
| **Stacked (`Ramen` features)** | Running a 512-D adapter on Ramen's post-step adapted embeddings $\\tilde z_i$ (exact offline because Ramen resets $\\theta_i \\leftarrow \\theta_0$ after every sample). |
| **TDA** | Training-Free Dynamic Adapter (Karmanov et al., CVPR 2024): min-entropy positive + negative key-value caches in logit space. |
| **DMN-ZS** | Dual Memory Networks Zero-Shot (Zhang et al., CVPR 2024): sample-adaptive $L_2$-normalized class prototypes blended with text. |
| **Online-TransCLIP** | Causal sliding-window adaptation of TransCLIP (Zanella et al., NeurIPS 2024): BMM Gaussian mixture with shared diagonal $\\Sigma$, 3-NN graph, and KL text anchor. |
| **BCA (LA / PA)** | Bayesian Class Adaptation (Zhou et al., CVPR 2025): Likelihood Adaptation (running visual class means $U$) + Prior Adaptation (running conditional prior matrix $V$). |
| **Fixed / broken** | Images wrong under the reference (zero-shot or Ramen) that become right, vs images right that become wrong. |
"""),
]


def main():
    nb = {
        'cells': CELLS,
        'metadata': {
            'kernelspec': {
                'display_name': 'Python (tta)',
                'language': 'python',
                'name': 'tta',
            },
            'language_info': {'name': 'python', 'version': '3.11'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '01_offline_512d_baselines.ipynb')
    with open(out, 'w') as f:
        json.dump(nb, f, indent=1)
    print('Wrote', out)


if __name__ == '__main__':
    main()
