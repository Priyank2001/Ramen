"""Generate 01_new_info_grad_screen.ipynb following .agents/skills/ramen-experiment/references/notebook.md.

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
# Priority 3: 5,000-Image Gradient Screen for Local Moment Alignment (`g^mom`) & Confident Multi-Crop Marginals (`g^views`)

**Question.** Can two non-circular information sources outside single-crop $(z_i, W)$ — (1) **FOA-style ViT block activation moment alignment** against unlabeled clean ImageNet reference moments (`mom_single`, `mom_local`, `ent_plus_mom`) and (2) **TPT/DPE-style confident multi-crop marginal targets** (`views_kl`, `mom_plus_views`) — produce a per-image LayerNorm push vector at $\theta_0$ that aligns better with the ORACLE true-label gradient $g_i^{CE}$ on zero-shot-wrong images or improves one-step SignSGD accuracy?

**Hypothesis (Pre-registered Stage-1 Screen, 5,000 random test images/dataset, seed 0).**
- **G1 (First-order alignment, `2026-12-03_free_energy` rule):** On zero-shot-wrong images, $\operatorname{median}\cos(g_L, g^{CE}) - \operatorname{median}\cos(g_{\text{ent}}, g^{CE}) \ge +0.10$ and $> \operatorname{median}\cos_{\text{ctrl}}$, while keeping zero-shot-right $\operatorname{median}\cos(g_L, g^{CE}) \ge 0.50$, on $\ge 2$ of 3 datasets.
- **G2 (Own one-step SignSGD behavioral test):** `own_step_acc(L) − zero_shot_acc > floor` and `net_fixed(L) > net_fixed(entropy)` on $\ge 2$ of 3 datasets.

**Variants.**
| Arm | What it computes at $\theta_0$ | Uses true labels? |
|---|---|---|
| `entropy` | $\nabla_\theta H(p_i^0)$ (Ramen's stored cache value, baseline) | No |
| `mom_single` | $\nabla_\theta \sum_\ell (\lVert c_{i,\ell}-\mu_{\ell,\text{cls}}^{\text{src}}\rVert^2 + \lVert m_{i,\ell}-\mu_{\ell,\text{pat}}^{\text{src}}\rVert^2 + \lVert v_{i,\ell}-\sigma_{\ell,\text{pat}}^{\text{src}}\rVert^2)$ | No |
| `mom_local` | FOA local 31-NN `[CLS]` mean + std + spatial patch moment loss across all ViT blocks + `ln_post` | No |
| `ent_plus_mom` | $\operatorname{norm}(g^{\text{ent}}) + 0.5\,\operatorname{norm}(g^{\text{mom-local}})$ | No |
| `views_kl` | $\nabla_\theta \mathrm{CE}(p_\theta(x_i), \operatorname{sg}[\bar p_i^{\text{views}}])$ from top-4 lowest-entropy of 16 multi-scale views | No |
| `mom_plus_views` | $\operatorname{norm}(g^{\text{mom-local}}) + \operatorname{norm}(g^{\text{views}})$ | No |
| `oracle_ce` | $\nabla_\theta \mathrm{CE}(s_i, y_i)$ (upper bound & pipeline sanity check) | **Yes (ORACLE)** |

**Data.** 5,000 random test images (`50` batches of `100`, seed 0) from EuroSAT (`clip_vitbase16`, floor `1.51`), ImageNet-C 5K (`clip_vitbase16`, floor `0.54`), and DomainNet (`clip_vitbase32`, floor `0.11`). Clean reference moments computed once on 5,000 unlabeled clean ImageNet val images.
"""),
    md_cell(r"""
## 0b. Method: mathematical formulation

Let $c_{i,\ell} \in \mathbb R^{768}$ be the `[CLS]` token ($\ell \in \{0,\dots,11,\text{ln\_post}\}$) and $(m_{i,\ell}, v_{i,\ell}) \in \mathbb R^{768}$ be the per-image spatial patch mean and std ($\ell \in \{0,\dots,11\}$). With unlabeled clean source moments $(\mu^{\text{src}}, \sigma^{\text{src}})$ and causal 31-NN group moments $(\tilde\mu_{i,\ell}, \tilde\sigma_{i,\ell})$ over $\{c_{i,\ell}(\theta_i)\} \cup \{\operatorname{sg}[c_{j,\ell}]\}_{j\in\mathcal N_{31}(z_i)}$ ($M_1 = 32$):
$$L_{\text{mom-local}}(x_i) = \sum_{\ell=0}^{12} M_1\big(\lVert\tilde\mu_{i,\ell}-\mu_{\ell,\text{cls}}^{\text{src}}\rVert_2^2 + \lVert\tilde\sigma_{i,\ell}-\sigma_{\ell,\text{cls}}^{\text{src}}\rVert_2^2\big) + \sum_{\ell=0}^{11}\big(\lVert m_{i,\ell}-\mu_{\ell,\text{pat}}^{\text{src}}\rVert_2^2 + \lVert v_{i,\ell}-\sigma_{\ell,\text{pat}}^{\text{src}}\rVert_2^2\big).$$
For `views_kl`, $\bar p_i^{\text{views}} = \frac{1}{4}\sum_{v \in \text{top-4 lowest } H} p^0(a_v(x_i))$ over view 0 ($x_i$) + 15 random crops (`[0.50, 0.95]`, horizontal flip), and $L_{\text{views}}(x_i) = -\sum_c \bar p_{ic}^{\text{views}} \log p_{\theta,c}(x_i)$. Own one-step prediction: $\theta_i = \theta_0 - 0.01\operatorname{sign}(g_L(i))$.
"""),
    md_cell("## 1. Setup & Data"),
    code_cell("""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '.')
sys.path.insert(0, '/home/liyana/priyank/pylibs_ramen')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from screen_new_info import ARMS, CANDIDATES, DATASETS, MIN_RIGHT_COS, MIN_WRONG_GAIN, OUT_DIR

files = sorted(f for f in os.listdir(OUT_DIR) if f.endswith('.npz'))
loaded = {f.split('_s')[0]: dict(np.load(os.path.join(OUT_DIR, f))) for f in files}

ov = []
for ds, r in loaded.items():
    y, zs, vt = r['label'], r['zs_pred'], r['views_target_pred']
    n = len(y)
    r_cnt = int((zs == y).sum())
    v_cnt = int((vt == y).sum())
    ov.append(dict(
        Dataset=DATASETS[ds]['label'],
        Sampled_Images=f'{n:,}',
        ZeroShot_Right=f'{r_cnt:,} of {n:,} ({r_cnt/n:.1%})',
        ZeroShot_Wrong=f'{n - r_cnt:,} of {n:,} ({(n-r_cnt)/n:.1%})',
        Views16_Top4_Right=f'{v_cnt:,} of {n:,} ({v_cnt/n:.1%})',
        Views_vs_ZS_pts=round(100.0 * (v_cnt - r_cnt) / n, 2),
    ))
display(pd.DataFrame(ov))
"""),
    md_cell("## 2. Sanity Check (`oracle_ce` own step) & Main Tables"),
    code_cell("""
cos_rows, step_rows = [], []
for ds, r in loaded.items():
    y, zs = r['label'], r['zs_pred']
    right = zs == y
    wrong = ~right
    zs_acc = 100.0 * right.mean()
    ent_w = float(np.median(r['entropy/cos'][wrong]))
    ent_net = int((r['entropy/own_pred'] == y).sum() - right.sum())
    for arm in ARMS:
        cr = float(np.median(r[f'{arm}/cos'][right]))
        cw = float(np.median(r[f'{arm}/cos'][wrong]))
        csw = float(np.median(r[f'{arm}/cos_sign'][wrong]))
        ctw = float(np.median(r[f'{arm}/cos_ctrl'][wrong]))
        ag = float(np.median(r[f'{arm}/agree'][wrong])) * 100.0
        pr = r[f'{arm}/own_pred']
        acc = 100.0 * (pr == y).mean()
        fix = int((wrong & (pr == y)).sum())
        brk = int((right & (pr != y)).sum())
        g1 = ((cw - ent_w >= MIN_WRONG_GAIN) and (cw > ctw) and (cr >= MIN_RIGHT_COS)) if arm in CANDIDATES else None
        g2 = ((acc - zs_acc > DATASETS[ds]['floor']) and ((fix - brk) > ent_net)) if arm in CANDIDATES else None
        cos_rows.append(dict(
            Dataset=DATASETS[ds]['label'], Arm=arm,
            cos_right=round(cr, 3), cos_wrong=round(cw, 3),
            gain_vs_ent_wrong=round(cw - ent_w, 3),
            cos_sign_wrong=round(csw, 3), cos_ctrl_wrong=round(ctw, 3),
            sign_agree_wrong=f'{ag:.1f}%',
            G1='PASS' if g1 else ('FAIL' if g1 is False else '—'),
        ))
        step_rows.append(dict(
            Dataset=DATASETS[ds]['label'], Arm=arm,
            OwnStep_Acc=round(acc, 2), vs_ZS_pts=round(acc - zs_acc, 2),
            Fixed=fix, Broken=brk, Net_imgs=fix - brk,
            G2='PASS' if g2 else ('FAIL' if g2 is False else '—'),
        ))

print('=== Table 1: ORACLE Gradient Alignment at theta_0 ===')
display(pd.DataFrame(cos_rows))
print('\\n=== Table 2: Own One-Step SignSGD Accuracy (no memory) ===')
display(pd.DataFrame(step_rows))
"""),
    md_cell("## 3. Visualisation: Wrong- vs Right-Image Alignment & One-Step Net Fixes"),
    code_cell("""
fig, axes = plt.subplots(1, len(loaded), figsize=(4.8 * len(loaded), 4.2), sharey=True)
if len(loaded) == 1:
    axes = [axes]

plot_arms = [a for a in ARMS if a != 'oracle_ce']
for ax, (ds, r) in zip(axes, loaded.items()):
    y, zs = r['label'], r['zs_pred']
    right, wrong = (zs == y), (zs != y)
    yi = np.arange(len(plot_arms))
    w_vals = [float(np.median(r[f'{a}/cos'][wrong])) for a in plot_arms]
    r_vals = [float(np.median(r[f'{a}/cos'][right])) for a in plot_arms]
    ax.axvline(0.0, color='#333333', lw=1.0, ls='--')
    ax.scatter(w_vals, yi, color='#d62728', s=65, label='ZS-wrong median cos', zorder=3)
    ax.scatter(r_vals, yi, color='#2ca02c', s=65, marker='s', label='ZS-right median cos', zorder=3)
    for k, (wv, rv) in enumerate(zip(w_vals, r_vals)):
        ax.annotate(f'{wv:+.2f}', (wv, k), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7.5, color='#b01010')
    ax.set_yticks(yi)
    ax.set_yticklabels(plot_arms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Median cos(g_L, g^CE)')
    ax.set_title(f"{DATASETS[ds]['label']}")
    ax.grid(axis='x', alpha=0.25)

axes[0].legend(loc='lower right', fontsize=8)
fig.suptitle('Per-Image Gradient Alignment with ORACLE True-Label CE Gradient (5,000 images/dataset)', fontweight='bold', y=1.02)
fig.tight_layout()
plt.show()
"""),
    code_cell("""
fig, axes = plt.subplots(1, len(loaded), figsize=(4.8 * len(loaded), 4.0), sharey=True)
if len(loaded) == 1:
    axes = [axes]

for ax, (ds, r) in zip(axes, loaded.items()):
    y, zs = r['label'], r['zs_pred']
    zs_acc = 100.0 * (zs == y).mean()
    floor = DATASETS[ds]['floor']
    yi = np.arange(len(plot_arms))
    deltas = [100.0 * (r[f'{a}/own_pred'] == y).mean() - zs_acc for a in plot_arms]
    ax.axvspan(-floor, floor, color='#e0e0e0', alpha=0.65)
    ax.axvline(0.0, color='#333333', lw=1.0, ls='--')
    for k, dv in enumerate(deltas):
        c = '#1f77b4' if plot_arms[k] == 'entropy' else '#ff7f0e'
        ax.scatter([dv], [k], color=c, s=65, zorder=3)
        ax.annotate(f'{dv:+.2f}', (dv, k), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
    ax.set_yticks(yi)
    ax.set_yticklabels(plot_arms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Own 1-step SignSGD Δ acc vs Zero-Shot (pts)')
    ax.set_title(f"{DATASETS[ds]['label']} (floor {floor:.2f})")
    ax.grid(axis='x', alpha=0.25)

fig.suptitle('Own One-Step SignSGD Accuracy vs Zero-Shot (No Memory, 5,000 images/dataset)', fontweight='bold', y=1.02)
fig.tight_layout()
plt.show()
"""),
    md_cell("""
## 4. Interpretation

- **Sanity check passes on all 3 datasets:** One SignSGD step along `oracle_ce` raises accuracy from `52.20% → 88.14%` on DomainNet (`1,804` of `2,390` errors fixed, `7` broken), `26.66% → 83.42%` on ImageNet-C (`2,855` of `3,667` fixed, `17` broken), and `47.90% → 95.96%` on EuroSAT (`2,423` of `2,605` fixed, `20` broken), matching `2026-12-03_free_energy` to `< 0.2%`.
- **Verdict on G1 (First-order ORACLE gradient alignment): FAIL overall (`1 of 3` datasets pass, threshold `>= 2 of 3`).**
  - `views_kl` **passes G1 on DomainNet** (`cos_wrong` jumps **`+0.408`** from `−0.365` to `+0.043` > control `+0.001`, while `cos_right = 0.885 >= 0.50`) and comes within `0.016` on ImageNet-C (`cos_wrong` jumps **`+0.224`** from `−0.115` to **`+0.108`** > control `−0.006`, `cos_right = 0.484`), failing on 64×64 EuroSAT (`cos_wrong = −0.077`).
  - `mom_single` and `mom_local` eliminate entropy's anti-alignment on wrong images across all 3 datasets (`gain_vs_ent_wrong = +0.170` to `+0.323`; `cos_wrong = +0.054` / `+0.066` on ImageNet-C), but because they never use the text head $W$, their right-image cosine with $g^{CE}$ is small (`0.016` to `0.258` < `0.50`), failing G1.
- **Verdict on G2 (Own one-step SignSGD behavioral test, no memory): `ent_plus_mom` PASSES (`2 of 3` datasets: DomainNet + ImageNet-C); `mom_local` passes on ImageNet-C only (`1 of 3`).**
  - **`mom_local` on ImageNet-C (`+3.20` pts vs zero-shot, `26.66% → 29.86%`, beating `entropy`'s `+2.92` pts and fixing `387` errors vs `entropy`'s `228`)** proves a key domain-alignment principle: when the clean reference moments actually match the underlying image manifold (clean ImageNet → corrupted ImageNet-C), prediction-free ViT moment alignment repairs features in one step *without touching $W$*. When the target manifold is non-photographic (`DomainNet` sketches/quickdraw `−5.84`, `EuroSAT` aerial tiles `−19.80`), pulling activations toward natural ImageNet photo moments hurts.
  - **`ent_plus_mom` (`norm(g_ent) + 0.5 * norm(g_mom_local)`) passes G2 on both multi-domain benchmarks** (`DomainNet` `+1.20` vs `+0.96` entropy; `ImageNet-C` `+3.10` vs `+2.92` entropy), showing that a modest prediction-free moment-repair term nudges entropy away from wrong-image self-confirmation without breaking right images (`52` vs `48` broken on DN; `80` vs `82` broken on IN-C).
  - **Why `views_kl` had high `cos(g, g^CE)` (`+0.108` wrong on IN-C) yet lost accuracy under own-step SignSGD (`−8.14` IN-C, `−9.16` DN):** `views_kl` fixed **1.4–2.7× more errors** than `entropy` (`262` vs `96` DN; `313` vs `228` IN-C), **but broke 9–15× more right images** (`720` vs `48` DN; `720` vs `82` IN-C). For a confident right image ($p_{\\hat y} \\approx 1$), $\\lVert\\nabla H(p)\\rVert \\approx 0$, whereas cross-entropy toward a softer 4-crop marginal $\\bar p_i^{\\text{views}}$ keeps a non-trivial gradient against runner-up classes, and `SignSGD` (`-0.01 * sign(g)`) forces a full-magnitude step that kicks correct images across fine-grained boundaries. Furthermore, 16-crop top-4 marginal accuracy alone barely moves single-crop zero-shot (`+0.54` DN, `−0.34` IN-C, `−2.46` EuroSAT) — well below the 25% error-correction threshold required by the `2026-11-04_pseudo_label_values` dose-response curve.
- **Next step.** Do not build a multi-crop `views_kl` cache method (16× forward cost, target accuracy gain ≤ `+0.54` pts) or apply ImageNet source moments to non-natural domains. If testing `ent_plus_mom` inside Ramen's memory on ImageNet-C / DomainNet, weight the moment term by `||g_ent||` (not unit-norm) so confident right images are not over-stepped.
"""),
    md_cell("""
## 5. Glossary

| Term | Meaning |
|---|---|
| **`mom_single` / `mom_local`** | LayerNorm gradients of multi-layer ViT block `[CLS]` + patch token moment distance to unlabeled clean ImageNet reference moments (single image vs 31-NN causal local group). |
| **`views_kl`** | LayerNorm gradient of cross-entropy toward the top-4 lowest-entropy posterior average across 16 multi-scale views. |
| **`ent_plus_mom` / `mom_plus_views`** | Unit-norm combinations testing whether prediction-free moment repair complements entropy or multi-crop marginals. |
| **G1 / G2** | Pre-registered Stage-1 pass gates: first-order ORACLE gradient cosine (G1) and own 1-step SignSGD accuracy gain above floor & entropy (G2). |
"""),
]


def main():
    nb = {
        'cells': CELLS,
        'metadata': {
            'kernelspec': {'display_name': 'Python (tta)', 'language': 'python', 'name': 'tta'},
            'language_info': {'name': 'python', 'version': '3.11'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '01_new_info_grad_screen.ipynb')
    with open(out, 'w') as f:
        json.dump(nb, f, indent=1)
    print('Wrote', out)


if __name__ == '__main__':
    main()
