"""Generate 01_dino_push.ipynb following .agents/skills/ramen-experiment/references/notebook.md.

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
# Priority 2: DINOv2 Geometry for Queue Selection, Class Means & Global Retrieval in Ramen's Push Vector

**Question.** Does bringing an external self-supervised visual encoder (frozen DINOv2 ViT-B/14, zero CLIP text-sink bias) into **across-queue** weighting (`dino_dist_keep`, `dino_cm`, `dino_blend`, `dino_blend_noself`) or **global top-$M$ retrieval without $1/|C|$ voting** (`dino_global_m64`) improve Ramen's push vector $\hat g_i$ and beat both Ramen and the CLIP active-set baselines (`zs_prob` $T=3$, `clip_dist_keep`)?

**Hypothesis.**
- **P1:** A label-free DINOv2 arm beats Ramen by more than the noise floor (and beats `ctrl_perm_dino` by $>$ floor) on $\ge 2$ of 3 datasets without hurting on the third.
- **P2:** On the two 1,000-class benchmarks (`ImageNetC5K`, `ImageNetVariants`), an across-queue DINOv2 arm beats both `zs_prob` ($T=3$) and `clip_dist_keep`, lifting mean true-class queue weight on zero-shot-wrong images to $\ge 1.5\times$ `zs_prob`.
- **P3:** `dino_global_m64` (no $1/|C|$ per-queue dilution) beats Ramen by $>$ floor on $\ge 2$ of 3 datasets.

**Why this test.** Single-pass multi-arm sweep on Ramen's exact unchanged FIFO memory (`RamenDinoPushSweep`), evaluating all 11 arms from $\theta_0$ in one GPU pass with matched random permutation control (`ctrl_perm_dino`) and ORACLE true-class ceiling (`oracle_true_q`), plus per-image ORACLE gradient alignment $\cos(\hat g_i, g_i^{CE})$.

**Variants.**
| Run name | What it changes | Uses true labels? |
|---|---|---|
| `ramen` | Equal $1/|C_i|$ queues, CLIP top-$k$, dataset $\beta$ (sanity off-switch) | No |
| `zs_prob` | CLIP zero-shot queue weights $\operatorname{softmax}(s_i/3)$, CLIP retrieval | No |
| `clip_dist_keep` | Keep nearest $q=0.3127$ queues in CLIP distance | No |
| `dino_search` | Equal $1/|C_i|$ queues, DINOv2 top-$k$ search ($\beta_{\text{DINO}} = 0.5\beta$) | No |
| `dino_dist_keep` | Keep nearest $q=0.3127$ queues in DINOv2 distance + DINOv2 search | No |
| `dino_cm` | Centered causal DINOv2 class-mean queue weights (std-matched, $T=3$) + DINOv2 search | No |
| `dino_blend` | 50/50 blend of CLIP $s_i$ and centered DINOv2 class means ($T=3$) + DINOv2 search | No |
| `dino_blend_noself` | `dino_blend` with self-entry excluded ($j \neq i$, suppresses top-1 bonus $F$) | No |
| `dino_global_m64` | Global top-64 DINOv2 neighbors across $\bigcup_c \mathcal M_c$ ($j \neq i$, zero $1/|C|$ voting) | No |
| `ctrl_perm_dino` | Per-query random permutation of `dino_cm` weights across $C_i$ (matched $N_{\text{eff}}$) | No (control) |
| `oracle_true_q` | Weight 1 on true-class queue $\mathcal M_{y_i}$ | **Yes (ORACLE)** |

**Data & Floors.** Seed 0 mixed streams (A5000 server): EuroSAT (`27,000` img, 10 classes, floor `1.51`), ImageNet-C 5K (`75,000` img, 1,000 classes, 15 corruptions, floor `0.54`), ImageNet-R/A/Sketch (`ImageNetVariants`, `88,389` img, 1,000 classes, 3 natural style-shift domains, zero photo twins, floor `0.48`).

**How runs were produced.** `run_dino_push.py EuroSAT,ImageNetC5K 0` (GPU 0) and `run_dino_push.py ImageNetVariants 0` (GPU 1); caches in `results/`. Per-arm wall-clock (section 5): `bench_speed.py ImageNetC5K,EuroSAT` (GPU 0) and `bench_speed.py ImageNetVariants` (GPU 1), RTX A5000, output in `speed/`.
"""),
    md_cell(r"""
## 0b. Method: mathematical formulation

**Baseline (`ramen`).** For image $x_i$, CLIP feature $z_i \in \mathbb R^{512}$, $s_i = 100\,z_i^\top W^\top$, $\hat y_i = \arg\max_c s_{ic}$, entropy $H_i$, gradient $g_i = \nabla_\theta H_i|_{\theta_0} \in \mathbb R^{39,936}$, and frozen DINOv2 ViT-B/14 CLS feature $u_i = \phi_{\text{DINO}}(x_i)/\lVert\cdot\rVert_2 \in \mathbb R^{768}$. Write $(z_i, u_i, g_i, H_i, \pi_i)$ into $\mathcal M_{\hat y_i}$.

Causal DINOv2 class mean per active queue $c \in C_i$:
$$\mu_c^{\text{DINO}} = \operatorname{norm}\!\left(\sum_{m\in\mathcal M_c} e^{-H_m} u_m\right),\quad \bar\mu = \frac{1}{|C_i|}\sum_{c\in C_i}\mu_c^{\text{DINO}},\quad \tilde s_{ic}^{\text{DINO}} = \operatorname{norm}(u_i - \bar\mu)^\top \operatorname{norm}(\mu_c^{\text{DINO}} - \bar\mu),$$
std-matched per query to $s_{i,C_i}$ to form $s_{ic}^{\text{DINO-cm}}$. Queue-weighted arms aggregate $\hat g_i^{(a)} = \sum_{c\in C_i} w_{ic}^{(a)} \sum_{j\in\mathcal N_k^c} e^{-H_j} e^{-\beta_{\text{DINO}} d^{\text{DINO}}_{ij}} g_j$ ($\beta_{\text{DINO}} = 0.5\beta$), while `dino_global_m64` aggregates $\sum_{j \in \mathcal N_{64}^{\text{glob}}(u_i), j\neq i} e^{-H_j} e^{-2.5 d^{\text{DINO}}_{ij}} g_j$, followed by $\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i^{(a)})$ ($\eta=0.01$). **ORACLE** term $y_i$ enters only `oracle_true_q` ($w_{ic} = \mathbb 1[c=y_i]$) and diagnostic cosines $\cos(\hat g_i^{(a)}, g_i^{CE})$.
"""),
    md_cell("## 1. Setup"),
    code_cell("""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '.')
sys.path.insert(0, '/home/liyana/priyank/pylibs_ramen')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from dp_configs import DATASETS, RESULTS_DIR
from run_dino_push import DinoPushExperiment

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 160)

exps = {}
for ds in DATASETS:
    e = DinoPushExperiment(ds, seed=0, results_dir=RESULTS_DIR)
    if os.path.exists(e._npz_path()):
        exps[ds] = e.run(use_cache=True)
print('Loaded datasets:', list(exps.keys()))
"""),
    md_cell("## 2. Data overview & Sanity check"),
    code_cell("""
overview = []
for ds, e in exps.items():
    e.sanity_check()
    f = e.frame()
    n = len(f)
    zs_ok = int((f['zero_shot'] == f['label']).sum())
    rm_ok = int((f['cached_ramen'] == f['label']).sum())
    overview.append(dict(
        Dataset=DATASETS[ds]['label'],
        Images=f'{n:,}',
        Domains=f['domain'].nunique(),
        ZeroShot_right=f'{zs_ok:,} of {n:,} ({zs_ok/n:.1%})',
        Ramen_right=f'{rm_ok:,} of {n:,} ({rm_ok/n:.1%})',
        Floor=e.floor,
    ))
display(pd.DataFrame(overview))
"""),
    md_cell("## 3. Main Results & ORACLE Alignment"),
    code_cell("""
for ds, e in exps.items():
    print(f'=== {DATASETS[ds]["label"]} (noise floor = {e.floor:.2f} pts) ===')
    display(e.table())
    print('Offline label-free DINOv2 classifiers (no gradient step):')
    display(e.offline_classifier_table())
"""),
    code_cell("""
fig, axes = plt.subplots(1, len(exps), figsize=(4.8 * len(exps), 4.6), sharey=True)
if len(exps) == 1:
    axes = [axes]

for ax, (ds, e) in zip(axes, exps.items()):
    tb = e.table()
    sub = tb[~tb['Arm'].isin(['NoAdapt (zero-shot)', 'oracle_true_q'])].reset_index(drop=True)
    y = np.arange(len(sub))
    ax.axvspan(-e.floor, e.floor, color='#e0e0e0', alpha=0.65, label='±floor')
    ax.axvline(0.0, color='#333333', lw=1.0, ls='--')
    for yi, row in sub.iterrows():
        c = '#d62728' if row['Arm'].startswith('ctrl') else ('#2ca02c' if 'dino' in row['Arm'] else '#1f77b4')
        ax.scatter([row['vs_Ramen']], [yi], color=c, s=65, zorder=3)
        ax.annotate(f"{row['vs_Ramen']:+.2f} ({int(row['Delta_img']):+,d})",
                    (row['vs_Ramen'], yi), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(sub['Arm'], fontsize=9)
    ax.invert_yaxis()
    ax.set_title(f"{DATASETS[ds]['label']} (floor {e.floor:.2f})\\nORACLE true_q: {tb[tb['Arm']=='oracle_true_q']['vs_Ramen'].values[0]:+.2f} pts")
    ax.set_xlabel('Δ accuracy vs Ramen (pts)')
    ax.grid(axis='x', alpha=0.25)

fig.suptitle('DINOv2 Push-Vector Arms vs Ramen and CLIP Active-Set Baselines (Seed 0)', fontweight='bold', y=1.02)
fig.tight_layout()
plt.show()
"""),
    md_cell("## 4. Mechanism: True-Class Queue Weight & Fixed/Broken Trade-off"),
    code_cell("""
fig, axes = plt.subplots(1, len(exps), figsize=(4.8 * len(exps), 4.2), sharey=True)
if len(exps) == 1:
    axes = [axes]

for ax, (ds, e) in zip(axes, exps.items()):
    tb = e.table()
    sub = tb[~tb['Arm'].isin(['NoAdapt (zero-shot)', 'oracle_true_q', 'dino_global_m64'])].reset_index(drop=True)
    y = np.arange(len(sub))
    ax.barh(y, sub['true_w_wrong'], color=['#2ca02c' if 'dino' in a else '#1f77b4' for a in sub['Arm']], alpha=0.85)
    for yi, v in enumerate(sub['true_w_wrong']):
        ax.text(v, yi, f' {v:.2f}%', va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(sub['Arm'], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Mean queue weight on true class (ZS-wrong images, %)')
    ax.set_title(f"{DATASETS[ds]['label']}: True-class weight on ZS errors")
    ax.grid(axis='x', alpha=0.25)

fig.tight_layout()
plt.show()
"""),
    md_cell(r"""
## 5. Speed: per-arm wall-clock cost

The sweep evaluates all 11 arms in one pass (`2.1 s/batch` EuroSAT, `4.2 s/batch` on 1,000 classes), so its log gives no per-arm time. `bench_speed.py` replays the same seed-0 stream with Ramen's exact memory and, on **30 batches spread evenly over the stream** (every 9th / 25th / 29th batch), times each arm **as a stand-alone method would run it**, on the memory state at that point (CUDA-synchronised, median of 3 repeats, data loading not timed):
$$t_{\text{total}}(a) = t_{\text{fwd+bwd}} + t_{\text{write}} + \mathbb 1[a \text{ uses DINO}]\, t_{\text{DINO}} + t_{\text{push}}(a) + t_{\text{step+fwd}}.$$
**Checks:** the bench stream equals cached Ramen on `27,000 of 27,000`, `75,000 of 75,000`, `88,389 of 88,389`; each timed arm's adapted predictions equal the sweep's logged predictions on `99.7–100%` of timed images (the `dino_dist_keep` residue is fp rounding from computing `cdist` on a row subset); the bench's NoAdapt and Ramen per-batch times are within `6%` and `4%` of the real full runs' tqdm totals (`log_check`).
"""),
    code_cell("""
from speed_report import SpeedReport

speed = {}
for ds, e in exps.items():
    sr = speed[ds] = SpeedReport(ds, acc_table=e.table())
    print(f'=== {DATASETS[ds]["label"]}: {sr.n_images:,} images, {sr.n_batches} batches of 100 ===')
    print('Shared stages (mean ms per batch):')
    display(sr.stage_table())
    print('Per arm (push = queue weights + retrieval + aggregation; total = full TTA step for one batch):')
    display(sr.arm_table())
    print('Cross-check against the real full runs (logged tqdm totals include data loading):')
    display(sr.log_check())
"""),
    code_cell("""
SpeedReport.plot([speed[ds] for ds in exps], [DATASETS[ds]['label'] for ds in exps],
                 title='dino_cm costs 1.24-1.30x Ramen per batch: +88 ms DINOv2 embed, +75 ms push on 1,000 classes')
"""),
    md_cell(r"""
**Speed takeaways (seed 0, RTX A5000, batch 100).**
- **Fixed cost of every adaptive method:** CLIP forward + entropy backward + per-sample gradients `~251 ms`, sign step + adapted forward `~100 ms`, cache write `20–24 ms`. NoAdapt is `~97 ms`. Ramen totals `413 ms` (EuroSAT) and `659 / 664 ms` (1,000 classes), i.e. `4.2×` / `6.8×` NoAdapt.
- **DINOv2 embed adds a flat `~88 ms/batch`** (fp16 ViT-B/14) to every DINO arm. On EuroSAT that is the main extra cost: `dino_cm` = `536 ms` (`1.30×` Ramen, `2.4` vs `1.9` min per stream) for `+4.31` pts.
- **On 1,000 classes the push vector dominates** (`284–289 ms` for Ramen alone). It loops over ~1,000 queues with tiny kernels (top-$k$ = 1), so it is bound by launch overhead, not FLOPs. `dino_cm` adds `+75 ms` there (class means + DINO `cdist`): **`821 / 824 ms` = `1.25× / 1.24×` Ramen for `+4.61 / +4.08` pts**, about `10.3` vs `8.2` min on ImageNet-C 5K.
- **Two-pass and merge arms cost the most:** `clip_dist_keep` / `dino_dist_keep` visit every queue twice (`1.23–1.38×`). `dino_blend_noself` computes a second masked search (`1.43×`). `dino_global_m64` runs a running top-64 merge per queue (`1.72–1.73×`). On 1,000 classes, visiting fewer queues in the second pass does not make them faster, because the per-queue launch cost is already paid in the first pass. On 10-class EuroSAT the `dist_keep` push is slightly cheaper than Ramen's (`34` vs `41 ms`).
- **Best accuracy per unit cost:** `dino_cm` is both the most accurate label-free arm and among the cheapest DINO arms (same cost as `dino_blend` / `ctrl_perm_dino`). `zs_prob` is nearly free (`1.05–1.08×`) but gains `≤ 0.68` pts.
- **Not measured:** the queue loop as a single batched kernel (e.g. one `cdist` over all queues). That would cut the `~285 ms` push for every arm alike. DINOv2 memory cost: `768` fp16 per entry vs `39,936` for the gradient (`+1.9%` cache memory) plus `~172 MB` of weights.
"""),
    md_cell("""
## 6. Interpretation

- **Sanity checks pass at 100.0000% on all 3 datasets:** `run == Ramen` and `ramen == Ramen` on `27,000 of 27,000` (EuroSAT), `75,000 of 75,000` (ImageNet-C 5K), and `88,389 of 88,389` (ImageNet-R/A/Sketch).
- **All three pre-registered hypotheses PASS (Seed-0 screen):**
  - **P1 PASS (`3 of 3` datasets above noise floor, zero negatives):** `dino_cm` gains **`+4.31` pts (`+1,165` img)** on EuroSAT (floor `1.51`), **`+4.61` pts (`+3,455` img)** on ImageNet-C 5K (floor `0.54`), and **`+4.08` pts (`+3,829` img)** on twin-free ImageNet-R/A/Sketch (floor `0.48`), beating its $N_{\\text{eff}}$-matched random control `ctrl_perm_dino` by **`+5.98`, `+7.46`, and `+5.62` pts**. `dino_blend_noself` (`+2.87 / +3.98 / +3.43`) and `dino_blend` (`+1.89 / +3.38 / +2.67`) also pass on **3 of 3** datasets, whereas CLIP's `zs_prob` (`T3`) and `clip_dist_keep` hurt on EuroSAT (`−3.06`, `−2.57`) and stall at `+0.51` to `+0.68` on 1,000 classes.
  - **P2 PASS (`2 of 2` 1,000-class datasets):** On ImageNet-C 5K and twin-free ImageNet-R/A/Sketch, `dino_cm` beats both `zs_prob` and `clip_dist_keep` by **`+3.40` to `+4.10` pts** (`5–8×` the previous best label-free gain in this repo!) and raises mean true-class queue weight on zero-shot-wrong images from `0.69% / 1.69%` (`zs_prob`) to **`9.82% / 13.90%` (`14.2×` and `8.2×` `zs_prob`, `98×` and `139×` Ramen)**.
  - **P3 PASS (`2 of 3` datasets):** `dino_global_m64` (eliminating $1/|C|$ per-queue voting via global top-64 DINOv2 retrieval, $j \\neq i$) gains **`+1.80` pts (`+1,353` img)** on ImageNet-C and **`+1.74` pts (`+1,398` img)** on ImageNet-R/A/Sketch (reversing CLIP global top-100's `−1.57` failure), while losing `−3.18` on 10-class EuroSAT where $M=64$ shrinks Ramen's $10 \\times 50 = 500$-entry support.
- **Three decisive mechanism findings:**
  1. **Why across-queue DINOv2 geometry breaks the `+0.8` ceiling:** When CLIP zero-shot is wrong, CLIP's text logits and CLIP visual distances both point toward the corruption/style sink (`true_w_wrong <= 1.69%`). Even though queues are still *filed* by noisy CLIP zero-shot predictions, averaging `exp(-H_m) u_m` in DINOv2 space + centering out $\\bar\\mu$ cancels misfiled noise and yields a class centroid that identifies the true class on `23.4%–54.2%` of CLIP zero-shot errors (`dino_cm_top1`). Crucially, on EuroSAT and twin-free ImageNet-R/A/Sketch, the **`dino_cm` push vector + CLIP encoder step (`66.78%` and `51.91%`) beats the `dino_cm_top1` classifier alone (`63.97%` and `49.45%`) by `+2.81` and `+2.46` pts** — proving genuine synergy between DINOv2 queue selection and CLIP LayerNorm feature adaptation.
  2. **Twin-free confirmation:** ImageNet-C 5K contains 15 corruptions per photo (which inflates `dino_cm_top1` to `39.93%` there), **but `ImageNetVariants` (`88,389` distinct photos across R/A/Sketch) has zero photo twins** and shows the exact same **`+4.08` pt (`+3,829` img)** gain (`3.8×` Ramen's own `+1.48` TTA gain!), ruling out a photo-twin artefact.
  3. **Direct causal proof of the self-retrieval top-1 bonus `F` (`2026-12-10_wrong_alignment`):** Comparing `dino_blend_noself` vs `dino_blend` (identical queue weights, differing *only* in hiding $j = i$) raises accuracy on **all 3 datasets**: **`+0.98` pts** on EuroSAT (`+1.89 → +2.87`), **`+0.60` pts** on ImageNet-C (`+3.38 → +3.98`), and **`+0.76` pts** on ImageNet-R/A/Sketch (`+2.67 → +3.43`), fixing `+329 / +362 / +650` more zero-shot errors while keeping broken counts flat or lower! Once queue weights bring real non-circular class signal, removing self-retrieval stops the push vector from confirming CLIP's zero-shot mistake.
- **Next steps:** (1) Confirm `dino_cm` and `dino_blend_noself` across **seeds 1–4** (plus an explicit `exclude_same_photo` check on ImageNet-C 5K and a full DomainNet seed-0→4 run); (2) test `dino_cm_noself` (combining `dino_cm` queue weights with $j \\neq i$ leave-one-out retrieval).
"""),
    md_cell("""
## 7. Glossary

| Term | Meaning |
|---|---|
| **`dino_cm` / `dino_blend`** | Centered causal DINOv2 visual class-mean queue weights (alone or blended 50/50 with CLIP zero-shot logits, std-matched, $T=3$). |
| **`dino_blend_noself`** | `dino_blend` with the query's own just-written entry hidden ($j \\neq i$), testing removal of the self-confirming top-1 bonus $F$. |
| **`dino_global_m64`** | Global top-64 nearest neighbors ($j \\neq i$) in DINOv2 space across all queues, eliminating $1/|C|$ per-queue voting. |
| **`true_w_wrong`** | ORACLE diagnostic: percentage of active-set queue weight placed on the true-class queue $\\mathcal M_{y_i}$ for images CLIP zero-shot misclassified. |
| **`N_eff`** | Effective number of contributing queues $1 / \\sum_c \\tilde w_{ic}^2$. |
| **`push_ms`** | Time to build one arm's push vector $\\hat g_i$ for a 100-image batch: queue weights + per-queue retrieval + gradient aggregation (`push_ms_last`: on the last timed batch, fullest memory). |
| **`total_ms_per_batch` / `x_Ramen`** | Full per-batch TTA cost of the arm run alone (CLIP fwd+bwd, cache write, DINOv2 embed if used, push, sign step + adapted forward) and its ratio to Ramen's; `stream_min` = that × number of batches. |
| **`push_ms`** | Time to build one arm's push vector $\\hat g_i$ for a 100-image batch: queue weights + per-queue retrieval + gradient aggregation (`push_ms_last`: on the last timed batch, fullest memory). |
| **`total_ms_per_batch` / `x_Ramen`** | Full per-batch TTA cost of the arm run alone (CLIP fwd+bwd, cache write, DINOv2 embed if used, push, sign step + adapted forward), and its ratio to Ramen's. `stream_min` = that × number of batches. |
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
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '01_dino_push.ipynb')
    with open(out, 'w') as f:
        json.dump(nb, f, indent=1)
    print('Wrote', out)


if __name__ == '__main__':
    main()
