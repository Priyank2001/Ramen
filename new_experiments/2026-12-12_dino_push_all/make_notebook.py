"""Generate 01_dino_push_all.ipynb (ramen-experiment notebook template).

Usage:
    /home/liyana/anaconda3/envs/tta/bin/python make_notebook.py
    PYTHONPATH=/home/liyana/priyank/pylibs_ramen jupyter nbconvert --to notebook --execute --inplace 01_dino_push_all.ipynb
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
INTERPRETATION = open(os.path.join(HERE, 'interpretation.md')).read() if os.path.exists(
    os.path.join(HERE, 'interpretation.md')) else '## 8. Interpretation\n\nPending.'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': [l + '\n' for l in text.strip('\n').splitlines()]}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [l + '\n' for l in text.strip('\n').splitlines()]}


CELLS = [
    md(r"""
# DINOv2 class-mean push vector (`dino_cm`) on all datasets: seeds 0–4, held-out sets, and speed benchmarks

**Question.** `2026-12-11_dino_push` (one seed, 3 datasets) found that centred DINOv2 class-mean queue weights (`dino_cm`) beat Ramen by `+4.31 / +4.61 / +4.08` pts on EuroSAT / ImageNet-C 5K / ImageNet-R/A/Sketch. Does that survive seeds 0–4 and four datasets it was never looked at on? And what does the deployed method cost, per stage and end to end?

**Hypotheses (pre-registered in `README.md` before any full run on the new datasets).**
- **H1:** the deployed `dino_cm` beats Ramen by more than the noise floor (mean of the paired per-seed gains, seeds 0–4) on $\ge 5$ of 7 datasets, and is below −floor on none.
- **H2:** it passes the floor on $\ge 3$ of the 4 held-out datasets (ImageNet-V2, DomainNet, FGVC-Aircraft, CIFAR-100-C).
- **H3:** end-to-end wall-clock $\le 1.5\times$ Ramen and peak GPU memory $\le 1.15\times$ Ramen on every dataset.

**Variants.** Seed 0 on every dataset: the full 11-arm sweep of 12-11 (`ramen`, `zs_prob`, `clip_dist_keep`, `dino_search`, `dino_dist_keep`, `dino_cm`, `dino_blend`, `dino_blend_noself`, `dino_global_m64`, matched random control `ctrl_perm_dino`, ORACLE `oracle_true_q`; see `../2026-12-11_dino_push/README.md`). Seeds 0–4: only the pre-registered `dino_cm`, as a stand-alone method (`RamenDinoCM`), against Ramen with the same seed. `dino_cm` is frozen ($T = 3$, $\beta_{\text{DINO}} = 0.5\beta$, DINOv2 ViT-B/14) and was not tuned on any dataset.

**Data.**
- **Already in the 12-11 sweep:** ImageNet-C 5K (75,000 images, 15 corruptions, 1,000 classes), ImageNet-R/A/Sketch (88,389 images, 3 domains), EuroSAT (27,000 images, 10 classes).
- **Held-out:**
  - ImageNet-V2 (10,000 images, 1,000 classes; new loader, ImageNet cache config, untuned)
  - DomainNet (596,006 images, 6 domains, 345 classes, CLIP ViT-B/32)
  - FGVC-Aircraft (3,333 test images, 100 variants; config copied from CIFAR-100-C, untuned)
  - CIFAR-100-C (150,000 images, 15 corruptions, severity 5, 100 classes)
- **Common settings:** CLIP ViT-B/16 unless noted, one mixed shuffled stream, batch 100.
- **What a seed changes:** the stream order, plus `ctrl_perm_dino`'s permutations.

**Floors.** $2\times(\max-\min)$ of Ramen's domain-averaged accuracy over seeds 0–4 on this server. The verdict bar is max(this server's floor, the 3090 floor) where the latter exists.

**How runs were produced.**
- **Queue:** `jobs.txt` is pulled by `worker.sh 0` / `worker.sh 1` (one worker per RTX A5000). Each job is a `run_all.py {sweep|Ramen|dino_cm} <dataset> <seeds>` call.
- **Timing pass:** `timing_after.sh` then reruns NoAdapt, Ramen and `dino_cm` at seed 0 on GPU 0, one job at a time, with the machine otherwise idle. These are the end-to-end timings.
- **Sweeps on new datasets** time every arm stand-alone, inline, on 30 batches spread evenly over the stream (`SweepWithSpeed`).
- **Reused caches:** the 12-11 sweeps and this server's earlier Ramen seeds are symlinked, not rerun.

**What counts as a result.** H1–H3 as stated, with counts and percentages in every table.
"""),
    md(r"""
## 0b. Method: mathematical formulation

**Baseline (Ramen).** For image $x_i$: CLIP feature $z_i\in\mathbb R^{512}$, zero-shot logits $s_i = 100\,z_i^\top W^\top$, prediction $\hat y_i=\arg\max_c s_{ic}$, entropy $H_i$, LayerNorm gradient $g_i=\nabla_\theta H_i|_{\theta_0}\in\mathbb R^{39,936}$. Write $(z_i,g_i,H_i,\pi_i)$ into the FIFO-priority queue $\mathcal M_{\hat y_i}$ (capacity $K$). Then
$$\hat g_i^{\text{Ramen}} = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^{c}(z_i)} e^{-H_j}e^{-\beta\lVert z_i-z_j\rVert}g_j,\qquad \theta_i=\theta_0-\eta\,\operatorname{sign}(\hat g_i),$$
where $C_i$ is the set of non-empty queues and $\mathcal N_k^c(z_i)$ the $k$ CLIP-nearest entries of $\mathcal M_c$. The prediction is $\arg\max f_{\theta_i}(x_i)$.

**Variant (`dino_cm`, `dpa_methods.RamenDinoCM`).** Also store the frozen DINOv2 ViT-B/14 CLS feature $u_i=\phi(x_i)/\lVert\phi(x_i)\rVert$ (768-d, fp16) with each entry, and keep a running entropy-weighted DINOv2 class mean per queue:
$$\mu_c=\operatorname{norm}\Big(\sum_{m\in\mathcal M_c}e^{-H_m}u_m\Big),\quad \bar\mu=\tfrac1{|C_i|}\sum_{c\in C_i}\mu_c,\quad \tilde s_{ic}=\operatorname{norm}(u_i-\bar\mu)^\top\operatorname{norm}(\mu_c-\bar\mu),$$
$$s^{\text{cm}}_{ic}=\frac{\tilde s_{ic}-\operatorname{mean}_{c'}\tilde s_{ic'}}{\operatorname{std}_{c'}\tilde s_{ic'}}\cdot\operatorname{std}_{c'\in C_i}s_{ic'},\qquad w_{ic}=\operatorname{softmax}_{c\in C_i}\big(s^{\text{cm}}_{ic}/T\big),$$
$$\hat g_i^{\text{cm}}=\sum_{c\in C_i}w_{ic}\sum_{j\in\mathcal N_k^{c}(u_i)}e^{-H_j}e^{-\beta_{\text{DINO}}\lVert u_i-u_j\rVert}g_j .$$
What changes from Ramen: the queue weights ($1/|C_i|\to w_{ic}$) and the within-queue search space and distance (CLIP $\to$ DINOv2). Filing, eviction, the step and $\eta$ are unchanged. **No term uses true labels.**

| Symbol | Code | Value in these runs |
|---|---|---|
| $T$ | `cfg['dino_T']` | 3.0 |
| $\beta_{\text{DINO}}$ | `0.5 * cfg['beta']` | 0 (ImageNet ×3), 2.5 (DomainNet, EuroSAT, Aircraft, CIFAR-100-C) |
| $k$, $K$ | `cfg['topk']`, `cfg['max_capacity']` | ImageNet 1 / 75; DomainNet 10 / 300; EuroSAT 50 / 7,500; Aircraft, CIFAR-100-C 5 / 750 |
| $\eta$ | `cfg['lr']`, `_apply_sign_step` | 0.01 |
| $u_i$ | `FrozenDinoEncoder.embed` | DINOv2 ViT-B/14, fp16, CLIP-preprocessed 224×224 re-normalised to ImageNet stats |
| $\mu_c$ | `DualKeyMeanCache.dino_mean_sum` | updated on every write and eviction |
"""),
    md("## 1. Setup"),
    code("""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '.')
sys.path.insert(0, '/home/liyana/priyank/pylibs_ramen')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from IPython.display import display
from dpa_report import Report

pd.set_option('display.max_columns', 30); pd.set_option('display.width', 220)
R = Report()
print('Datasets with a finished seed-0 sweep:', [R.label(k) for k in R.ds])
"""),
    md("## 2. Data overview and sanity checks"),
    code("""
display(R.overview())
print('Sanity gates (all must be 100.00%):')
display(R.sanity())
"""),
    md("""
## 3. Seed-0 sweep: all 11 arms on every dataset

Gain over Ramen (pts) of every arm on its own, from $\\theta_0$, on Ramen's unchanged memory (one pass per dataset). Grey band = ±floor.
"""),
    code("""
display(R.sweep_matrix('vs_Ramen').round(2))
R.plot_sweep('Seed 0: gain of each push-vector arm over Ramen (grey = ±floor)')
"""),
    code("""
for k, a in R.ds.items():
    print(f'=== {R.label(k)} (floor {a.floor:.2f}) ===')
    display(R._tables[k])
    display(a.offline_classifier_table())
"""),
    md("## 4. Seeds 0–4: the deployed `dino_cm` vs Ramen (H1, H2)"),
    code("""
display(R.seed_table())
display(R.seed_summary())
R.plot_seed_gains('dino_cm − Ramen over seeds 0–4 (paired, same stream order)')
"""),
    md("""
### 4b. Per domain: where the gain comes from (mean over seeds 0–4; range = min/max paired gain; `extra_right_s0` = images `dino_cm` gets right minus Ramen at seed 0)
"""),
    code("""
from dpa_report import domain_table
for k, a in R.ds.items():
    if a.exp.results['NoAdapt']['domain'].nunique() > 1:
        print(f'=== {R.label(k)} ===')
        display(domain_table(a))
"""),
    md("""
## 5. Speed I: what each arm costs per batch, stage by stage

Each arm is timed as a stand-alone method on Ramen's real memory, on 30 batches spread evenly over the seed-0 stream. Timings are CUDA-synchronised, the median of 3 repeats, with data loading excluded (`bench_speed.py` for the 12-11 datasets, `SweepWithSpeed` inline for the new ones).
$$t_{\\text{total}}(a)=t_{\\text{CLIP fwd+bwd}}+t_{\\text{write}}+\\mathbb 1[a\\text{ uses DINO}]\\,t_{\\text{DINO}}+t_{\\text{push}}(a)+t_{\\text{step+fwd}}.$$
`pred_match_%` = share of timed images where the stand-alone arm's prediction equals the sweep's.
"""),
    code("""
print('Shared stages, ms per 100-image batch:')
display(R.stage_speed().round(1))
print('Per arm: ms per batch and ratio to Ramen:')
display(R.arm_speed().round(2))
print('Stand-alone arm predictions == sweep (%):')
display(R.pred_match())
"""),
    code("""
R.plot_arm_speed('Stand-alone cost per 100-image batch by stage (ratio to Ramen in labels)')
"""),
    md("""
## 6. Speed II: end-to-end wall-clock and peak GPU memory (H3)

Clean pass on one RTX A5000 (GPU 0) with nothing else running on the machine. Each run is a fresh seed-0 stream of NoAdapt, Ramen and the deployed `dino_cm`, including data loading between batches. Clock: from the first batch's forward to the last batch's forward end. Peak memory is counted from the first batch on.
"""),
    code("""
T = R.timing()
display(T)
if len(T):
    piv = T.pivot(index='Dataset', columns='Run', values=['stream_min', 'img_per_s', 'peak_mem_gb'])
    piv[('x_Ramen', 'dino_cm time')] = piv[('stream_min', 'dino_cm')] / piv[('stream_min', 'Ramen')]
    piv[('x_Ramen', 'dino_cm memory')] = piv[('peak_mem_gb', 'dino_cm')] / piv[('peak_mem_gb', 'Ramen')]
    display(piv.round(2))
"""),
    code("""
R.plot_cost_vs_gain('Accuracy gain vs end-to-end cost of dino_cm (per dataset)')
"""),
    md(INTERPRETATION),
    md(r"""
## 9. Glossary

| Term | Meaning |
|---|---|
| **Ramen** | Retrieval-augmented per-sample TTA: each image's LayerNorm step is the entropy-weighted mean of cached gradients from all class queues. |
| **`dino_cm`** | Queue weights from the centred DINOv2 class means ($w_{ic}$ above) + DINOv2 within-queue search. Label-free. |
| **sweep** | One pass evaluating all 11 arms from $\theta_0$ on Ramen's memory (Ramen's own step drives the memory; every other arm is a counterfactual evaluated on it). |
| **held-out** | A dataset never inspected for this arm before registration (only a 200-image smoke run). |
| **floor** | $2\times(\max-\min)$ of Ramen's accuracy over seeds 0–4; gains below it are not distinguishable from seed noise. |
| **paired gain** | `dino_cm` − Ramen with the same seed (same stream order). |
| **domain-averaged accuracy** | Mean of per-domain accuracies (= plain accuracy on single-domain sets). |
| **`ctrl_perm_dino`** | `dino_cm` weights randomly permuted across queues per image: same weight sharpness, no DINOv2 information. |
| **ORACLE `oracle_true_q`** | Weight 1 on the true-class queue (uses true labels; upper bound, not a method). |
| **`t_push`** | Time to build one arm's push vector for a batch (queue weights + per-queue retrieval + aggregation). |
| **stream_min / img_per_s** | End-to-end wall-clock of a full seed-0 stream / images per second in the clean timing pass. |
| **peak_mem_gb** | `torch.cuda.max_memory_allocated` from the first batch on (cache + activations). |
"""),
]


def main():
    nb = {'cells': CELLS, 'metadata': {'kernelspec': {'display_name': 'Python (tta)', 'language': 'python', 'name': 'tta'},
                                       'language_info': {'name': 'python', 'version': '3.11'}},
          'nbformat': 4, 'nbformat_minor': 5}
    out = os.path.join(HERE, '01_dino_push_all.ipynb')
    with open(out, 'w') as f:
        json.dump(nb, f, indent=1)
    print('Wrote', out)


if __name__ == '__main__':
    main()
