"""Generate 01_dino_cm_mechanism.ipynb (ramen-experiment notebook template).

Usage:
    /home/liyana/anaconda3/envs/tta/bin/python make_notebook.py
    HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES= \
        /home/liyana/anaconda3/envs/tta/bin/jupyter nbconvert --to notebook --execute --inplace 01_dino_cm_mechanism.ipynb
The interpretation cell is read from interpretation.md (written once results are in).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_interp = os.path.join(HERE, 'interpretation.md')
INTERPRETATION = open(_interp).read() if os.path.exists(_interp) else '## 7. Interpretation\n\nPending.'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': [l + '\n' for l in text.strip('\n').splitlines()]}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [l + '\n' for l in text.strip('\n').splitlines()]}


CELLS = [
    md(r"""
# Why does `dino_cm` beat Ramen? Active-set purity and gradient alignment along the stream

**Question.** `dino_cm` (centred DINOv2 class-mean queue weights + DINOv2 within-queue retrieval) beats Ramen by about +4 points on seed 0 on most datasets (2026-12-12). Two possible reasons:
- it **selects better images for the active set**: more weight on the true class's queue, or on entries whose true label is the query's;
- **something else**: sharper weights (fewer effective queues), the own entry, pull toward the zero-shot class, or a domain / same-photo match.

**What is the same in both.** The memory is identical under Ramen and dino_cm. Each image is filed under its zero-shot class, the newest $K$ are kept, and nothing is written from the adapted model. So the *cache* has the same purity under both. They differ only in the **active set**, i.e. which queues get weight and which $k$ entries each queue gives, and so in the update direction.

**Hypotheses (pre-registered in `README.md` before any probe run).** With $G$ = acc(dino_cm) − acc(Ramen):
- **M1:** `oracle_cm_notrue` (dino_cm with the true-class queue removed) keeps < 25% of $G$.
- **M2:** `oracle_trueq_flat` (only dino_cm's true-queue weight, every other queue flat) recovers ≥ 75% of $G$.
- **M3:** `oracle_randq_flat` (that weight on a random wrong queue) gains < 25% of $G$.
- **Verdicts:**
  - all three hold → *true-queue selection*;
  - `oracle_cm_notrue` keeps ≥ 50% of $G$ → *something else*;
  - otherwise *mixed*.

**Variants (10 arms, one pass, identical memory).**

| arm | queue weights | within-queue retrieval | true labels? |
|---|---|---|---|
| `ramen` | uniform | CLIP | no |
| `dino_cm` | DINOv2 class-mean softmax ($T=3$) | DINOv2 | no |
| `cm_clipret` | dino_cm's | CLIP | no |
| `dino_search` | uniform | DINOv2 | no |
| `ctrl_perm` | dino_cm's, randomly permuted over queues | DINOv2 | no |
| `cm_noself` | dino_cm's | DINOv2, own entry hidden | no |
| `cm_nozsq` | dino_cm's, zero-shot queue removed | DINOv2 | no |
| `oracle_cm_notrue` | dino_cm's, true queue removed | DINOv2 | **yes** |
| `oracle_trueq_flat` | true queue = dino_cm's weight, rest flat | DINOv2 | **yes** |
| `oracle_randq_flat` | a random wrong queue = that weight, rest flat | DINOv2 | **yes** (control) |

**Data.** Seed 0, one mixed shuffled stream, batch 100:
- ImageNet-V2: 10,000 images, 1,000 classes
- EuroSAT: 27,000 images, 10 classes
- ImageNet-C 5K: 75,000 images, 15 corruptions
- ImageNet-R/A/Sketch: 88,389 images
- CIFAR-100-C: 150,000 images, 15 corruptions
- DomainNet: 596,006 images, 6 domains, 345 classes, CLIP ViT-B/32

The rest use CLIP ViT-B/16 and DINOv2 ViT-B/14. Configs come from each dataset's `Ramen.yaml`. **Seed** = stream order (+ the control permutations). This is a single-seed mechanism probe, not a method claim.

**How the runs were produced.** `after_timing.sh` waited for the 12-12 clean timing pass, then:
- `run_mech.py smoke` (200 images per domain; sanity gates);
- `run_mech.py run` on both RTX A5000s (`mech_methods.ActiveSetProbe`).

Outputs are `results/<dataset>_..._s0_cm_mech_probe{.pkl,_mech.npz}`.

**What counts as a result.** The M1–M3 verdicts, plus a descriptive breakdown of purity and alignment. True labels are used only for logs and the `oracle_*` arms.

**Sections.**
1. Setup
2. Data
3. Sanity
4. Which arms keep the gain
5. Purity: the cache and the active set
6. Gradient alignment along the stream
7. Interpretation
8. Glossary
"""),
    md(r"""
## 0b. Method

**Baseline (Ramen).** Notation of `references/ramen.md`. Image $x_i$ has:
- CLIP feature $z_i$, zero-shot prediction $\hat y_i$, entropy $H_i$, entropy gradient $g_i = \nabla_\theta H_i|_{\theta_0}$;
- DINOv2 CLS feature $u_i$.

Write $(z_i, u_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$; $C_i$ = the non-empty queues. A general active set is given by queue weights $w_{ic}$ ($\sum_c w_{ic}=1$) and a retrieval $r\in\{\text{CLIP},\text{DINO}\}$:
$$\hat g_i=\sum_{c\in C_i} w_{ic}\sum_{j\in\mathcal N^{c,r}_k(i)} a_{ij}\,g_j,\qquad a_{ij}=e^{-H_j}e^{-\beta_r d^r_{ij}},\qquad \theta_i=\theta_0-\eta\operatorname{sign}(\hat g_i).$$
- **Ramen**: $w_{ic}=1/|C_i|$, $d^{\text{CLIP}}_{ij}=\lVert z_i-z_j\rVert$, $\beta_{\text{CLIP}}=\beta$.
- **dino_cm**: $w_{ic}=\operatorname{softmax}_c(s^{\text{cm}}_{ic}/3)$, $d^{\text{DINO}}_{ij}=\lVert u_i-u_j\rVert$, $\beta_{\text{DINO}}=\beta/2$, with
$$\mu_c=\operatorname{norm}\Big(\sum_{m\in\mathcal M_c}e^{-H_m}u_m\Big),\quad \bar\mu=\tfrac1{|C_i|}\sum_c\mu_c,\quad \tilde s_{ic}=\operatorname{norm}(u_i-\bar\mu)^\top\operatorname{norm}(\mu_c-\bar\mu),\quad s^{\text{cm}}_{ic}=\frac{\tilde s_{ic}-\operatorname{mean}_c\tilde s_{i\cdot}}{\operatorname{std}_c\tilde s_{i\cdot}}\operatorname{std}_c s_{i,C_i}.$$

**Arms** (all on Ramen's memory, from $\theta_0$). Let $t_i = w^{\text{cm}}_{iy_i}$.
- `cm_clipret`: $w^{\text{cm}}$ with CLIP retrieval.
- `dino_search`: $1/|C_i|$ with DINO retrieval.
- `ctrl_perm`: $w^{\text{cm}}_{i\sigma_i(c)}$.
- `cm_noself`: DINO retrieval with $d_{ii}=\infty$.
- `cm_nozsq`: $w^{\text{cm}}_{ic}[c\neq\hat y_i]/Z$.
- **ORACLE** (true label $y_i$):
  - `oracle_cm_notrue`: $w^{\text{cm}}_{ic}[c\neq y_i]/Z$;
  - `oracle_trueq_flat`: $w_{iy_i}=t_i$, $w_{ic}=(1-t_i)/(|C_i|-1)$ otherwise;
  - `oracle_randq_flat`: the same with $t_i$ on a random $\rho_i\notin\{y_i,\hat y_i\}$.

  If $y_i\notin C_i$, these fall back to $w^{\text{cm}}$ (`notrue`) or uniform (`flat`).

**Measured (ORACLE).** Normalised entry weights $\tilde\omega_{ij}=w_{ic(j)}a_{ij}/\sum_{j'}w_{ic(j')}a_{ij'}$. Per image, the share of weight on:
- the true-class queue ($c(j)=y_i$) and the zero-shot queue ($c(j)=\hat y_i$);
- the own entry ($j=i$);
- same-label entries ($j\neq i$, $y_j=y_i$; *active-set label purity*), in the true queue or misfiled elsewhere;
- correctly filed entries ($y_j=c(j)$);
- the same photo in another corruption, and the same domain;

plus $N_{\text{eff}}=1/\sum_j\tilde\omega_{ij}^2$.

Alignment is measured against $g^{CE}_i=\nabla_\theta[-\log p_{iy_i}]|_{\theta_0}$: $\cos(\hat g_i,g^{CE}_i)$, $\cos(\operatorname{sign}\hat g_i,g^{CE}_i)$, and the additive parts of the former (`projection_share`). Also logged: $\log p_{iy_i}$ and $\log p_{i\hat y_i}$ after the step.

| symbol | code | value |
|---|---|---|
| $w_{ic}$ | `mech_methods.QueueWeights` | per arm |
| $T$ | `_queue_weights` | 3 |
| $k,\beta,\eta,K$ | `cfg/<dataset>/Ramen.yaml` | per dataset |
| $\sigma_i$, $\rho_i$ | `ctrl_seed`, `randq_seed` | 0, 1 |
"""),
    md('## 1. Setup'),
    code(r"""
import os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from mech_analysis import MechReport
from mech_plots import plot_arm_gains, plot_composition, plot_stream, plot_mediation, plot_cos_parts
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
pd.set_option('display.float_format', lambda v: f'{v:.4f}')
r = MechReport()
print('datasets with a probe log:', list(r.d))
"""),
    md('## 2. The data the code ran on\n\nAccuracies are domain-averaged; counts are pooled. $G$ = dino_cm − Ramen in this pass. The floor is from `2026-12-12_dino_push_all`.'),
    code("ov = r.overview(); display(ov)"),
    md('## 3. Sanity\n\nEvery check must read 100.00%: the probe predicts exactly what Ramen predicts, and its `dino_cm` / `dino_search` / `ctrl_perm` columns equal the 12-12 sweep.'),
    code("san = r.sanity(); display(san); assert san['ok'].all(), 'sanity failed: do not read further'"),
    md('## 4. Which arms keep the gain?\n\nEach arm vs Ramen in points (domain-averaged), net images, and the share of $G$ it reaches. Purple = ORACLE.'),
    code(r"""
arms = r.arm_table()
display(arms.pivot(index='arm', columns='Dataset', values='vs_ramen').loc[[a for a in r.d[next(iter(r.d))].arms]])
display(arms.pivot(index='arm', columns='Dataset', values='share_of_G').loc[[a for a in r.d[next(iter(r.d))].arms]])
fig = plot_arm_gains(arms, ov, 'Removing the true-class queue vs keeping only its weight: share of the dino_cm gain each arm keeps')
"""),
    md('**Pre-registered verdicts (M1–M3).**'),
    code("display(r.verdicts())"),
    md('**Where the net images come from**: zero-shot right vs wrong, fixed / broken against Ramen.'),
    code("sg = r.split_gain(); display(sg.pivot_table(index=['Dataset', 'split', 'images'], columns='arm', values='net'))"),
    md('## 5. Purity: the cache and the active set\n\n**The cache.** Stored entries filed under their true label. This is the same memory for every arm.'),
    code("display(r.memory_purity())"),
    md('**The active set.** Mean per-image weight shares for Ramen, dino_cm and the two single-change arms, split by zero-shot right / wrong. `same` is the active set\'s label purity (entries with the query\'s true label, own entry excluded). `trueq` / `zsq` = weight on the true-class / zero-shot queue. `clean` = correctly filed entries.'),
    code(r"""
sh = r.shares()
for ds in sh['Dataset'].unique():
    print(ds); display(sh[sh['Dataset'] == ds].drop(columns='Dataset').set_index(['split', 'images', 'set']))
"""),
    code("fig = plot_composition(r.composition(), 'What the active set is made of: dino_cm moves weight onto the zero-shot / true queue (and its own entry)')"),
    md('**Does the label purity gain track the fixes?** Among zero-shot-wrong images: dino_cm fixed / broken vs Ramen, by quintile of the change in same-label share and in true-queue share. Correlational only.'),
    code(r"""
med_same, med_true = r.mediation('same'), r.mediation('trueq')
display(med_same); fig = plot_mediation(med_same, 'Zero-shot-wrong images: fix rate vs Ramen by change in same-label share (dino_cm − Ramen)')
fig = plot_mediation(med_true, 'Zero-shot-wrong images: fix rate vs Ramen by change in true-queue share (dino_cm − Ramen)')
"""),
    md('## 6. Gradient alignment along the stream\n\n$\\cos(\\hat g, g^{CE})$ and $\\cos(\\operatorname{sign}\\hat g, g^{CE})$ per arm (mean over images), split by zero-shot right / wrong.'),
    code(r"""
ct = r.cos_table()
display(ct.pivot_table(index=['Dataset', 'split'], columns='arm', values='cos_s'))
"""),
    md('**Where the cosine comes from**: the additive parts of mean $\\cos(\\hat g, g^{CE})$ from the own entry, same-label entries, other-label entries of the zero-shot queue, and the rest.'),
    code("cp = r.cos_parts(); display(cp); fig = plot_cos_parts(cp, 'Parts of cos(update, g_CE): own entry vs same-label entries vs zero-shot-queue confusers')"),
    md('**Along the stream** (deciles of stream position). Solid = zero-shot wrong, dashed = zero-shot right.'),
    code(r"""
st = r.stream()
fig = plot_stream(st, 'cos_s', 'mean cos(sign ĝ, g_CE)', 'Alignment of the step with the true-label gradient over the stream')
fig = plot_stream(st, 'same', 'same-label weight share', 'Active-set label purity over the stream')
fig = plot_stream(st, 'acc', 'accuracy % (pooled)', 'Accuracy over the stream')
"""),
    md('**What the step does to the true class.** Mean change of $\\log p_{y}$ and of the margin $\\log p_y-\\log p_{\\hat y}$ from the one step (the margin is 0 by definition when zero-shot is right).'),
    code("dl = r.dlogp(); display(dl.pivot_table(index=['Dataset', 'split'], columns='arm', values='dmargin'))"),
    md("""**The mean cosine hides a concentration effect** (table added after the full runs; descriptive, not pre-registered).
On zero-shot-wrong images dino_cm's mean $\\cos(\\operatorname{sign}\\hat g, g^{CE})$ is no higher than Ramen's, yet it fixes more
images. The tables below show why. dino_cm's cosine has a much wider spread. Images whose weight is held by the true-class queue
get a well-aligned step and are fixed. Images whose weight is held by the (wrong) zero-shot queue get a step towards the wrong
class, but Ramen rarely gets those right either."""),
    code(r"""
display(r.cos_spread())
display(r.cos_by_outcome())
display(r.dominant_queue())
"""),
    md(INTERPRETATION),
    md(r"""
## 8. Glossary

| term | meaning |
|---|---|
| active set | the memory entries an image's update is built from: $k$ per non-empty queue, weighted |
| queue / true-class queue / zero-shot queue | the per-class FIFO of entries filed by zero-shot prediction; the one of the image's true class $y_i$ / of its zero-shot class $\hat y_i$ |
| own entry | the image's own entry, written before retrieval; at distance 0 it is always retrieved |
| label purity (`same`) | weight share of entries (not the own one) whose true label is the query's |
| correctly filed (`clean`) | weight share of entries filed under their own true label (classic cache purity) |
| misfiled | an entry of the query's true class sitting in another class's queue (zero-shot was wrong for it) |
| twin | the same photo under another corruption (ImageNet-C, CIFAR-100-C) |
| $N_{\text{eff}}$ | effective number of entries $1/\sum\tilde\omega^2$ |
| $g^{CE}$ | ORACLE: gradient of the true-label cross-entropy at $\theta_0$; a step along $-g^{CE}$ raises $p(y)$ |
| `cos_s` | $\cos(\operatorname{sign}\hat g, g^{CE})$: alignment of the step Ramen actually takes |
| $G$ | dino_cm's accuracy gain over Ramen in this pass (domain-averaged points) |
| fixed / broken vs Ramen | arm right where Ramen is wrong / arm wrong where Ramen is right |
| ORACLE arm | uses the true label to choose queues: a measurement, not a method |
| noise floor | $2\times(\max-\min)$ of Ramen's accuracy over seeds 0–4 |
"""),
]


def main():
    nb = {'cells': CELLS, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    with open(os.path.join(HERE, '01_dino_cm_mechanism.ipynb'), 'w') as f:
        json.dump(nb, f, indent=1)
    print('wrote 01_dino_cm_mechanism.ipynb')


if __name__ == '__main__':
    main()
