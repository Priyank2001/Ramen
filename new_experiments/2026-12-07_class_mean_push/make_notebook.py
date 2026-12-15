"""
Generate the executed-ready Jupyter notebook for 2026-12-07_class_mean_push following
.claude/skills/ramen-experiment/references/notebook.md.

    python make_notebook.py ImageNetC5K
    python make_notebook.py CIFAR100C
    python make_notebook.py EuroSAT
    python make_notebook.py DomainNet

v2 datasets (run name cm_push_sweep_v2: hard top-m arms + per-entry log) get Sections 4b/4c/5b and the
dataset-specific interpretation from notebook_text.py; v1 datasets (EuroSAT) keep the original layout.
"""
import json
import sys

from cm_configs import DATASETS, RUN_NAME
from notebook_text import INTERPRETATION, TITLES

SPECS = {
    'ImageNetC5K': dict(nb='01_class_mean_push_imagenetc.ipynb', classes=1000, desc='75,000 images (15 corruptions x 5,000, sev 5)'),
    'CIFAR100C': dict(nb='02_class_mean_push_cifar100c.ipynb', classes=100, desc='150,000 images (15 corruptions x 10,000, sev 5)'),
    'EuroSAT': dict(nb='03_class_mean_push_eurosat.ipynb', classes=10, desc='27,000 images (1 domain)'),
    'DomainNet': dict(nb='04_class_mean_push_domainnet.ipynb', classes=345, desc='596,006 images (6 domains)'),
    'CIFAR10C': dict(nb='05_class_mean_push_cifar10c.ipynb', classes=10, desc='150,000 images (15 corruptions x 10,000, sev 5)'),
}


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': text.splitlines(keepends=True)}


def build(dataset, seed=0):
    d = DATASETS[dataset]
    sp = SPECS[dataset]
    floor = d['floor']
    run_name = d.get('run_name', RUN_NAME)
    v2 = run_name == RUN_NAME
    v2_rows = """
| `cm_top1` | Hard queue choice: weight 1 on the top centered class-mean queue (known dead-end family; diagnostic) | No |
| `cm_top5` | Uniform weight over the top-5 class-mean queues (diagnostic) | No |
| `zs_top1` | **Matched control** for `cm_top1`: weight 1 on the zero-shot argmax queue | No |""" if v2 else ''
    v2_log = """

**Per-entry log (v2, logging only).** Besides the arms, the run logs for each retrieved memory entry how much its stored
gradient pushes the query toward the query's true class (ORACLE target), together with label-free features of the entry,
so we can ask whether *any* feature identifies the helpful entries (Section 5b).

**Note on v1.** An earlier v1 run hooked `model.classify` without a guard, so the ORACLE true-label class means of
`oracle_cm_true` also absorbed adapted features. This notebook uses the fixed v2 run; label-free arms were never affected.""" if v2 else ''
    files = '{.pkl,_cm.npz,_entries.npz}' if v2 else '{.pkl,_cm.npz}'

    cells = [
        # 0. Header
        md(f"""# Can visual class means align Ramen's active-set push vector? ({dataset}, seed {seed})

**Question.** Ramen weights all non-empty class queues equally ($1/|C_i|$), drowning out the true-class queue on 100–1,000 classes ($\\cos(\\hat g_i, g^{{CE}}_i) \\approx 0$ on zero-shot-wrong images). `RamenActive` (`prob`, $T=3$) weights queues by zero-shot text probabilities $\\operatorname{{softmax}}(s_i / 3)$, which still inherit CLIP's modality gap and corruption/sink bias. Can **causal visual class means** $\\mu_c$ computed from Ramen's own memory queues—used to weight class queues or downweight misfiled ("Trojan-horse") entries—align the push vector $\\hat g_i$ closer to the true-label cross-entropy gradient $g^{{CE}}_i$ and beat Ramen (and `zs_prob`) by more than the noise floor?

**Hypothesis.** On {dataset}, at least one label-free class-mean arm raises domain-averaged accuracy above Ramen by more than the noise floor (**{floor:.2f} pts**) and beats both `zs_prob` ($T=3$) and the matched random-permutation control `ctrl_perm`, while increasing median ORACLE $\\cos(\\hat g_i, g^{{CE}}_i)$ on zero-shot-wrong images.

**Why this test.** Single-pass multi-arm evaluation on Ramen's exact (unchanged) memory: because Ramen's cache depends only on frozen zero-shot features/gradients at $\\theta_0$, one GPU pass evaluates Ramen (`ramen`), `zs_prob` ($T=3$), 5 class-mean proposals, 1 matched random control (`ctrl_perm`), and 2 ORACLE upper bounds (`oracle_cm_true`, `oracle_true_q`) while logging per-image ORACLE $\\cos(\\hat g_i, g^{{CE}}_i)$.

**Variants.**

| Arm | What it changes | Uses true labels? |
|---|---|---|
| `ramen` | Baseline: $w_{{ic}} = 1/|C_i|$ (must match cached Ramen 100.00%) | No |
| `zs_prob` | Prior best active-set selector: $w_{{ic}} = \\operatorname{{softmax}}(s_i / 3)_c$ | No |
| `cm_global` | Centered global visual class means $\\mu_c$ from $\\mathcal M_c$ ($T=3$) | No |
| `cm_local` | Centered query-local active-set class means $\\mu_c(z_i)$ ($T=3$) | No |
| `cm_blend` | 50/50 blend of zero-shot text logits + centered global class means ($T=3$) | No |
| `cm_trojan` | Equal queues; entry weight $\\times \\exp(5(z_j^\\top \\mu_c - 1))$ to suppress misfiled outliers | No |
| `cm_blend_trojan` | `cm_blend` queue weights + `cm_trojan` entry purity | No |
| `ctrl_perm` | **Matched control**: random per-image permutation of `cm_global` weights (same $N_{{\\text{{eff}}}}$) | No |
| `oracle_cm_true` | **ORACLE**: centered global class means computed from TRUE-label-filed features | **Yes (ORACLE)** |
| `oracle_true_q` | **ORACLE**: weight 1 on true-class queue $y_i$ only (if non-empty) | **Yes (ORACLE)** |{v2_rows}{v2_log}

**Data.** {dataset}: {sp['desc']}, {sp['classes']} classes, model `{d['model']}`, config `cfg/{dataset}/Ramen.yaml`.
**Seeds.** Seed {seed} screening run (seed sets shuffled mixed-stream order and `ctrl_perm` permutation RNG; NoAdapt is seed-independent). Seeds 1–4 only if a label-free arm clears the screen.
**How the runs were produced.** `python run_class_mean.py {dataset} {seed}` -> `new_experiments/results/{dataset}_{d['model']}_mixed_nall_bs100_s{seed}_{run_name}{files}` (`new_experiments/results` -> `/data/priyank1/Ramen/new_experiments/results`).
**What counts as a result.** Domain-averaged accuracy gain over Ramen > noise floor (**{floor:.2f} pts**) and above `zs_prob` and `ctrl_perm`.
**How to read this notebook.** 0b Math -> 1 Setup -> 2 Data -> 3 Sanity check -> 4 Results{' (4b fixed vs broken relative to Ramen, 4c per domain)' if v2 else ''} -> 5 Mechanism{' (5b per-entry log)' if v2 else ''} -> 6 Interpretation -> 7 Glossary.\n**Accuracy convention.** `acc` / `vs_ramen` (points) are domain-averaged; image counts (`correct`, `vs_ramen_img`, fixed / broken) are pooled over the stream, so the two can differ in sign."""),

        # 0b. Math
        md(f"""## 0b. Method: mathematical formulation

### Notation & Ramen baseline (shared `ramen.md` notation)
Batch $t$ holds $x_1, \\dots, x_B$ ($B = 100$). $\\theta_0$ = affine weights and biases of every LayerNorm in the CLIP image encoder; $w_c$ = normalised text embedding of class $c \\in \\{{1,\\dots,C\\}}$.
$$z_i = \\frac{{f_{{\\theta_0}}(x_i)}}{{\\lVert f_{{\\theta_0}}(x_i) \\rVert_2}}, \\qquad s_i = 100\\, z_i^\\top W, \\qquad p_i = \\operatorname{{softmax}}(s_i), \\qquad \\hat y_i = \\arg\\max_c p_{{ic}}, \\qquad H_i = -\\sum_c p_{{ic}}\\log p_{{ic}}, \\qquad g_i = \\nabla_\\theta H_i\\big|_{{\\theta_0}}$$
1. **Write** (before retrieval): add $(z_i, g_i, H_i, \\pi_i)$ to $\\mathcal M_{{\\hat y_i}}$ (capacity $K$, FIFO via fp16 arrival index $\\pi_i$).
2. **Retrieve**: for each non-empty queue $c \\in C_i$, $\\mathcal N_k^c(z_i)$ = $k$ nearest entries of $\\mathcal M_c$ by $d_{{ij}} = \\lVert z_i - z_j \\rVert_2$.
3. **Aggregate (Ramen baseline)**:
$$\\hat g_i^{{\\text{{Ramen}}}} = \\frac{{1}}{{|C_i|}} \\sum_{{c \\in C_i}} \\sum_{{j \\in \\mathcal N_k^c(z_i)}} e^{{-H_j}} e^{{-\\beta d_{{ij}}}} g_j$$
4. **Update & Predict**: $\\theta_i = \\theta_0 - \\eta \\operatorname{{sign}}(\\hat g_i)$ ($\\eta = 0.01$), predict with $\\theta_i$, then reset $\\theta_i \\leftarrow \\theta_0$.

### Variants (generalised active-set push)
Filing and retrieval $\\mathcal N_k^c(z_i)$ are **identical to Ramen** for every arm. Each arm replaces only the queue weight $w_{{ic}}$ and/or entry-purity factor $u_{{ij}}$:
$$\\hat g_i^{{(a)}} = \\sum_{{c \\in C_i}} w_{{ic}}^{{(a)}} \\sum_{{j \\in \\mathcal N_k^c(z_i)}} e^{{-H_j}} e^{{-\\beta d_{{ij}}}} u_{{ij}}^{{(a)}}\\, g_j$$

- **Causal global visual class mean** (maintained in $O(1)$ per queue $\\mathcal M_c$, scale-matched per query to the std of $s_i$ so image-image and image-text cosines share the same temperature $T$):
  $$\\mu_c = \\operatorname{{norm}}\\!\\left(\\sum_{{m \\in \\mathcal M_c}} e^{{-H_m}} z_m\\right), \\qquad \\bar\\mu = \\frac{{1}}{{|C_i|}} \\sum_{{c \\in C_i}} \\mu_c, \\qquad \\tilde s_{{ic}}^{{\\text{{cm}}}} = \\operatorname{{norm}}(z_i - \\bar\\mu)^\\top \\operatorname{{norm}}(\\mu_c - \\bar\\mu), \\qquad s_{{ic}}^{{\\text{{cm}}}} = \\frac{{\\tilde s_{{ic}}^{{\\text{{cm}}}} - \\operatorname{{mean}}(\\tilde s_i^{{\\text{{cm}}}})}}{{\\operatorname{{std}}(\\tilde s_i^{{\\text{{cm}}}})}} \\cdot \\operatorname{{std}}(s_i)$$
- **Query-local active-set class mean** (same per-query std-matching to $s_i$):
  $$\\mu_c^{{\\text{{loc}}}}(z_i) = \\operatorname{{norm}}\\!\\left(\\sum_{{j \\in \\mathcal N_k^c(z_i)}} e^{{-H_j}} e^{{-\\beta d_{{ij}}}} z_j\\right), \\qquad \\bar\\mu_i = \\frac{{1}}{{|C_i|}} \\sum_{{c \\in C_i}} \\mu_c^{{\\text{{loc}}}}(z_i), \\qquad \\tilde s_{{ic}}^{{\\text{{loc}}}} = \\operatorname{{norm}}(z_i - \\bar\\mu_i)^\\top \\operatorname{{norm}}(\\mu_c^{{\\text{{loc}}}}(z_i) - \\bar\\mu_i)$$
- **Queue-weight arms** ($u_{{ij}} = 1$):
  - `zs_prob`: $w_{{ic}} = \\operatorname{{softmax}}(s_i / T)_c$ ($T = 3$).
  - `cm_global`: $w_{{ic}} = \\operatorname{{softmax}}(s_i^{{\\text{{cm}}}} / T)_c$ ($T = 3$).
  - `cm_local`: $w_{{ic}} = \\operatorname{{softmax}}(s_i^{{\\text{{loc}}}} / T)_c$ ($T = 3$).
  - `cm_blend`: $w_{{ic}} = \\operatorname{{softmax}}((0.5\\, s_i + 0.5\\, s_i^{{\\text{{cm}}}}) / T)_c$ ($T = 3$).
- **Entry-purity ("Trojan-horse") factor** (`cm_trojan` with $w_{{ic}} = 1/|C_i|$; `cm_blend_trojan` with `cm_blend` weights):
  $$u_{{ij}} = \\exp\\!\\big(\\gamma\\,(z_j^\\top \\mu_c - 1)\\big), \\qquad \\gamma = 5.0$$
- **Matched random control (`ctrl_perm`)**: for each query $i$, draw a uniform random permutation $\\pi_i$ of $C_i$ and set $w_{{ic}}^{{\\text{{ctrl}}}} = w_{{i, \\pi_i(c)}}^{{\\text{{cm\\_global}}}}$, matching the exact weight concentration ($N_{{\\text{{eff}}}}$) without class information.
- **ORACLE upper bounds (use ground-truth labels $y$; never label-free methods)**:
  - `oracle_cm_true`: same as `cm_global`, except $\\mu_c^{{\\text{{true}}}} = \\operatorname{{norm}}(\\sum_{{m: y_m = c}} e^{{-H_m}} z_m)$ uses true labels $y_m$.
  - `oracle_true_q`: $w_{{ic}} = \\mathbb 1[c = y_i]$ if $y_i \\in C_i$, else $1/|C_i|$.
  - Logged **ORACLE** gradient alignment for every arm: $\\cos(\\hat g_i^{{(a)}}, g_i^{{CE}})$ where $g_i^{{CE}} = \\nabla_\\theta \\operatorname{{CE}}(s_i, y_i)|_{{\\theta_0}}$.

| Symbol | Meaning | Code | Config / Value |
|---|---|---|---|
| $\\mu_c$ | Causal global visual class mean | `MeanCache.unit_mean()` | O(1) fp32 sum |
| $\\mu_c^{{\\text{{loc}}}}(z_i)$ | Query-local active-set class mean | `RamenClassMeanSweep._arms_then_step` | retrieved `last_idx` |
| $T$ | Queue-weight softmax temperature | `ARMS` in `cm_configs.py` | `3.0` |
| $\\alpha$ | Blend weight on visual class means | `BlendClassMeanArm` | `0.5` |
| $\\gamma$ | Entry-purity exponent | `TrojanPurityArm` | `5.0` |
| $y_i, g_i^{{CE}}$ | True label & CE gradient (**ORACLE**) | `RamenClassMeanSweep._oracle_ce_grad` | logging + 2 ORACLE arms |"""),

        # 1. Setup
        md("## 1. Setup"),
        code(f"""import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cm_experiment import ClassMeanExperiment, domain_avg
import plots

DATASET = '{dataset}'
SEED = {seed}
exp = ClassMeanExperiment(DATASET, seed=SEED).run(use_cache=True)"""),

        # 2. Data
        md("## 2. The data the code ran on"),
        code("""f = exp.frame()
N = len(f)
zs_ok = (f['zero_shot'] == f['label']).to_numpy()
r_ok = (f['cached_ramen'] == f['label']).to_numpy()
print(f"Dataset: {DATASET} | total images: {N:,} | domains: {f['domain'].nunique()} | classes: {f['label'].nunique()}")
print(f"Zero-shot right: {zs_ok.sum():,} of {N:,} ({zs_ok.mean():.2%}) | wrong: {(~zs_ok).sum():,} of {N:,} ({(~zs_ok).mean():.2%})")
print(f"Ramen right:     {r_ok.sum():,} of {N:,} ({r_ok.mean():.2%}) | domain-avg: {domain_avg(r_ok, f['domain']):.2f}% (noise floor = {exp.floor:.2f} pts)")
dom_tbl = pd.DataFrame({
    'images': f.groupby('domain', observed=True).size(),
    'zs_acc_%': (f['zero_shot'] == f['label']).groupby(f['domain'], observed=True).mean() * 100,
    'ramen_acc_%': (f['cached_ramen'] == f['label']).groupby(f['domain'], observed=True).mean() * 100,
})
dom_tbl['gain'] = dom_tbl['ramen_acc_%'] - dom_tbl['zs_acc_%']
dom_tbl.round(2)"""),

        # 3. Sanity check
        md("## 3. Sanity check"),
        code("""ok = exp.sanity_check()
assert ok, 'Sanity check failed!'"""),

        # 4. Results
        md("## 4. Results (domain-averaged accuracy vs Ramen & noise floor)"),
        code("""tbl = exp.table()
display(tbl[['acc', 'vs_zs', 'vs_ramen', 'correct', 'vs_ramen_img', 'fixed_vs_zs', 'broken_vs_zs', 'same_as_ramen', 'clears_floor', 'hurts']].round(3))
fig = plots.gain_vs_floor(tbl, exp.floor, DATASET)
plt.show()
fig = plots.fixed_broken_bars(tbl, DATASET)
plt.show()"""),

        # 5. Mechanism
        md("## 5. Mechanism: push-vector alignment with ORACLE $g^{CE}_i$ and offline class-mean accuracy"),
        code("""display(tbl[['cos_u_wrong', 'cos_u_right', 'cos_s_wrong', 'true_q_w_wrong', 'n_eff_med']].round(4))
fig = plots.alignment_bars(tbl, DATASET)
plt.show()
print('Causal visual class-mean classifiers alone (no gradient step):')
display(exp.offline_proto_table().round(2))
print('Per-domain accuracy (%):')
display(exp.per_domain().round(2))"""),

        # 6. Interpretation
        md("""## 6. Interpretation

*(Filled automatically from the executed tables above; see `README.md` for the cross-dataset synthesis and verdicts.)*

- Check `oracle_true_q` and `oracle_cm_true` first: they bound how much accuracy and $\\cos(\\hat g_i, g^{CE}_i)$ alignment is attainable by reweighting Ramen's zero-shot-filed queues.
- Compare `cm_global`, `cm_local`, `cm_blend`, `cm_trojan`, and `cm_blend_trojan` against `ramen`, `zs_prob` ($T=3$), and `ctrl_perm` (matched random weight concentration).
- Caveat: seed 0 screen only; any label-free arm clearing the noise floor needs seeds 1–4 before claiming a real gain."""),

        # 7. Glossary
        md("""## 7. Glossary

| Term | Meaning |
|---|---|
| **Active set** | The set of memory entries $\\bigcup_{c \\in C_i} \\mathcal N_k^c(z_i)$ retrieved for query $i$'s gradient update. |
| **Push vector ($\\hat g_i$)** | The aggregated gradient whose sign moves LayerNorm parameters: $\\theta_i = \\theta_0 - \\eta \\operatorname{sign}(\\hat g_i)$. |
| **ORACLE ($g_i^{CE}$, `oracle_*`)** | Uses ground-truth test labels $y_i$; serves as an upper bound or diagnostic probe, never a deployable method. |
| **Noise floor** | $2 \\times (\\max - \\min)$ of Ramen's domain-averaged accuracy across seeds 0–4. |
| **Trojan-horse entry** | A misfiled entry $z_j \\in \\mathcal M_c$ (true class $\\neq c$) sitting close to query $z_i$ but far from queue $c$'s visual mean $\\mu_c$. |
| **$N_{\\text{eff}}$** | Effective number of queues contributing to $\\hat g_i$: $1 / \\sum_c \\tilde w_{ic}^2$. |
| **Fixed / Broken** | Zero-shot wrong $\\to$ right (fixed) or zero-shot right $\\to$ wrong (broken). |"""),
    ]

    if v2:
        _add_v2_cells(cells, dataset)

    nb = {
        'cells': cells,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.10.0'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    with open(sp['nb'], 'w') as fh:
        json.dump(nb, fh, indent=1)
    print(f"Wrote {sp['nb']}")


V2_MATH = r"""

### v2 additions

**Hard queue choice** (diagnostic; the "hard top-$m$ active set" family is a known dead end because support shrinks):
$$w^{\text{cm\_top}m}_{ic} = \tfrac1m\,\mathbb 1\big[c \in \operatorname{top}_m(s^{\text{cm}}_i)\big]\ (m = 1, 5), \qquad
w^{\text{zs\_top1}}_{ic} = \mathbb 1[c = \hat y_i]\ \text{(matched control)}.$$

**Per-entry helpfulness log** (`EntryLogger`; logging only, the update is unchanged). For query $i$ and retrieved entry
$j \in \mathcal N_k^c(z_i)$, with the **ORACLE** true-label gradient $g^{CE}_i = \nabla_\theta \operatorname{CE}(x_i, y_i)|_{\theta_0}$:
$$\text{proj}_{ij} = \frac{\langle g_j, g^{CE}_i \rangle}{\lVert g^{CE}_i \rVert}, \qquad
\text{contrib}_{ij} = \frac{e^{-H_j} e^{-\beta d_{ij}}\, \text{proj}_{ij}}{|C_i|}, \qquad
\sum_{c \in C_i} \sum_{j \in \mathcal N_k^c(z_i)} \text{contrib}_{ij} = \frac{\langle \hat g^{\text{Ramen}}_i, g^{CE}_i \rangle}{\lVert g^{CE}_i \rVert}.$$
Entry $j$ *helps* query $i$ if $\text{proj}_{ij} > 0$ (its stored gradient points toward $x_i$'s true class).
Per query, over **all** retrieved entries, the sum is split into: zero-shot queue $\hat y_i$, true-class queue $y_i$
(ORACLE), the query's own entry, the other queues, and the positive / negative parts.
Per entry, for a sample (uniform over all (query, queue, rank) triples; plus every rank of the zero-shot and true-class
queues for some zs-wrong / zs-right queries chosen with labels), label-free features:
$w_{ij} = e^{-H_j}e^{-\beta d_{ij}}$, $H_j$, $d_{ij}$, whitened distance $\lVert (z_i - z_j)/\sigma_W \rVert$
($\sigma_W^2$ = per-dimension within-queue variance of all stored keys), fit to own queue $z_j^\top\mu_c$, class-mean
margin $z_j^\top\mu_c - \max_{c' \ne c} z_j^\top\mu_{c'}$, class-mean label agreement (raw and centered), gradient
coherence $\cos(g_j, \bar g_c)$, $\lVert g_j \rVert$, the query's zero-shot probability and rank of $c$, entry age;
ORACLE references: entry filed correctly ($y_j = c$), entry same class as query ($y_j = y_i$), own entry.
The screen reports each feature's AUC for $\text{proj}_{ij} > 0$ on the uniform rows (0.5 = no information).

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $\text{proj}_{ij}$, $\text{contrib}_{ij}$ | entry's push along $g^{CE}_i$ (**ORACLE**) | `EntryLogger.queue` | all entries (sums), sampled entries (rows) |
| sample sizes | uniform rows / forced queries per batch | `ENTRY_LOG` in `cm_configs.py` | see config |
| $\sigma_W^2$ | within-queue key variance | `RamenClassMeanSweep._arms_then_step` | recomputed every batch |"""


def _add_v2_cells(cells, dataset):
    """Insert v2 sections (4b, 4c, 5b), v2 math, dataset interpretation and glossary rows into the v1 cell list."""
    t = TITLES[dataset]
    cells[1]['source'] = (''.join(cells[1]['source']) + V2_MATH).splitlines(keepends=True)
    setup = ''.join(cells[3]['source']).replace('import plots\n', 'import plots\nfrom entry_analysis import EntryScreen\n')
    cells[3]['source'] = setup.splitlines(keepends=True)
    results_extra = [
        md("""### 4b. Fixed vs broken relative to Ramen

Ramen already fixes some zero-shot errors and breaks some zero-shot-right images. For each arm: how many *more* zero-shot
errors it fixes than Ramen, and how many *more* zero-shot-right images it breaks (image counts, pooled), together with
the mean weight it puts on the true-class queue for zs-wrong and zs-right images."""),
        code(f"""split = exp.split_vs_ramen()
display(split.round(4))
fig = plots.split_vs_ramen(split, title={t['split']!r})
plt.show()"""),
        md("### 4c. Per-domain gain vs Ramen (points)"),
        code(f"""pdom = exp.per_domain()
arms = ['zs_prob', 'cm_global', 'cm_local', 'cm_blend', 'cm_trojan', 'ctrl_perm', 'oracle_cm_true']
fig = plots.per_domain_gain(pdom, arms, title={t['domain']!r})
plt.show()"""),
    ]
    mech_extra = [
        md("""### 5b. Per-entry log: where Ramen's push along the true-label direction comes from

First a consistency check: the per-entry decomposition must add up to the directly computed
$\\langle \\hat g_i, g^{CE}_i\\rangle / \\lVert g^{CE}_i \\rVert$."""),
        code("""scr = EntryScreen(exp)
med, p99 = scr.consistency()
print(f'Entry rows logged: {len(scr.rows):,}; queries: {len(scr.q):,}')
print(f'Decomposition vs direct value: median relative error {med:.1e}, 99th percentile {p99:.1e}')
dec = scr.decomposition()
display(dec.round(4))"""),
        code(f"""fig = plots.push_cancellation(dec, title={t['cancel']!r})
plt.show()"""),
        md("""**Feature screen.** AUC of each per-entry feature for "this entry pushes the query toward its true class"
($\\text{proj}_{ij} > 0$), on uniformly sampled entries, separately for zs-wrong and zs-right queries. 0.5 means the
feature carries no information; ORACLE features (true labels) are shown as reference ceilings for filing purity."""),
        code("""screen = scr.feature_screen()
display(screen[['description', 'auc', 'spearman_proj', 'entries', 'base_rate_helps']].round(3))"""),
        code(f"""fig = plots.feature_auc(screen, title={t['auc']!r})
plt.show()"""),
        md("""**Zero-shot queue vs true-class queue.** For the forced queries, all retrieved entries of the zero-shot queue
(flag `zs_queue`) and of the true-class queue (`true_queue`, ORACLE). For zs-right queries the two are the same queue."""),
        code("""display(scr.forced_queues().round(4))"""),
    ]
    # cells: 0 hdr, 1 math, 2-3 setup, 4-5 data, 6-7 sanity, 8-9 results, 10-11 mechanism, 12 interp, 13 glossary
    cells[12] = md(INTERPRETATION[dataset])
    gl = ''.join(cells[13]['source']) + """
| **Extra fixed / extra broken vs Ramen** | Images an arm fixes (zs wrong → right) or breaks (zs right → wrong) beyond what Ramen does. |
| **$\\text{proj}_{ij}$ / entry helps** | Projection of entry $j$'s stored gradient on query $i$'s true-label CE gradient (ORACLE); positive = pushes toward the true class. |
| **Decomposition** | Ramen's push along $g^{CE}_i$ split by source: zero-shot queue, true-class queue, own entry, other queues. |
| **AUC** | Probability that a randomly chosen helpful entry has a larger feature value than a randomly chosen unhelpful one; 0.5 = uninformative. |
| **Hard top-$m$** | Using only the $m$ highest-ranked queues (weight $1/m$ each); a known dead end because the support shrinks. |
| **Query-local class mean (`cm_local`)** | Each queue scored by the β-weighted mean of its $k$ entries nearest to the query (k = 1 on ImageNet-C, k = 10 on DomainNet). |
| **fp16 priority freeze** | Ramen's default fp16 arrival counter saturates after ~65k images; full queues then stop accepting new entries. |"""
    cells[13] = md(gl)
    cells[10:12] = cells[10:12] + mech_extra
    cells[8:10] = cells[8:10] + results_extra


if __name__ == '__main__':
    ds = sys.argv[1] if len(sys.argv) > 1 else 'ImageNetC5K'
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    build(ds, seed)
