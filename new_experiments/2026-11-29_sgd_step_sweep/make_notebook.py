"""
Write 01_sgd_step_sweep.ipynb (not executed).

    python make_notebook.py
    ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_sgd_step_sweep.ipynb
"""
import nbformat as nbf

from interpretation import INTERPRETATION

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# Does Ramen work with the raw gradient instead of its sign?

**Question.** Ramen moves every adapted LayerNorm number by exactly $\eta = 0.01$ in the direction
$-\operatorname{sign}(\hat g_i)$. If the step instead follows the aggregated gradient itself,
$\theta_i = \theta_0 - \eta\,\hat g_i$, so that coordinates with strong evidence move more, is there a step size
$\eta$ that matches or beats Ramen?

**Background.** The 2026-10 run `RamenNSGD` (normalised gradient $\hat g/\lVert\hat g\rVert$, step length matched to
SignSGD's) lost −3.8 (CIFAR-10-C) and −5.8 (CIFAR-100-C). That run tied the step length to sign's and tried one
value. This notebook uses the raw gradient with no normalisation and sweeps $\eta$ over five decades, on five
datasets.

**Hypothesis and decision rule (pre-registered 2026-11-29 in `sweep_configs.py`, before the full runs).** The raw
gradient *beats Ramen* on a dataset if its best $\eta$ in the grid is more than the noise floor above Ramen. The best
$\eta$ is picked with labels, so a pass would only be an upper bound for a tuned global step. It would still need
seeds 1–4 and one $\eta$ fixed across datasets.

**Why this test.** Ramen's memory never depends on the step: entries are zero-shot features and zero-shot gradients
filed under the zero-shot prediction. So one pass over the stream computes $\hat g_i$ once per batch and predicts
once per arm. Every arm's result is exact, not an approximation, and the cost is one extra forward pass per arm.

**Arms** (all in one run, `RamenUpdateSweep`, on `cfg/<dataset>/Ramen.yaml`; no arm uses true labels).

| Arm | Update | Role |
|---|---|---|
| `sign_0.01` | $\theta_0 - 0.01\,\operatorname{sign}(\hat g_i)$ | Ramen itself, must equal the cached Ramen run exactly |
| `grad_<η>` | $\theta_0 - \eta\,\hat g_i$ | raw gradient, $\eta \in \{1, 2, 5\} \times 10^{-3 \dots 1}$ (15 values, $10^{-3}$ to 50) |

**Data.** Full streams, mixed domains, batch 100, seed 0: CIFAR-10-C (150,000 images, 10 classes, 15 corruptions at
severity 5, CLIP ViT-B/32), CIFAR-100-C (150,000, 100 classes, ViT-B/16), ImageNet-C 5K (75,000, 1,000 classes,
ViT-B/16), DomainNet (596,006, 345 classes, 6 domains, ViT-B/32), EuroSAT (27,000, 10 classes, 1 domain, ViT-B/16).

**Seeds.** Seed 0 only (a screen). The seed sets the order of the shuffled stream; NoAdapt does not depend on it.
Noise floors (2 × Ramen's max − min over seeds 0–4): CIFAR-10-C 0.31, CIFAR-100-C 0.21, ImageNet-C 0.54,
DomainNet 0.11, EuroSAT 1.51.

**How produced.** `run_sweep.py <dataset> 0 --smoke smoke` (200 images per domain; also used to choose the grid),
then `run_sweep.py <dataset> 0` detached on three RTX 3090s. Results: `new_experiments/results/<prefix>_sgdsweep.pkl`
(the run's own prediction = Ramen) and `<prefix>_sgdsweep_sweep.npz` (per-arm predictions, confidences, size of
$\hat g$).

**Sections.** 1 Setup · 2 Data · 3 Sanity check · 4 Results · 5 Mechanism: size of $\hat g$ · 6 Interpretation ·
7 Glossary
"""

MATH = r"""## Method

**Ramen (baseline).** Batch $x_1..x_B$ ($B = 100$); $\theta_0$ = affine weights and biases of every LayerNorm of the
CLIP image encoder ($D = 39{,}936$ numbers); each sample gets its own copy $\theta_i$.
$$z_i = \frac{f_{\theta_0}(x_i)}{\lVert f_{\theta_0}(x_i)\rVert_2},\quad p_i = \operatorname{softmax}(100\,z_i^\top W),\quad
\hat y_i = \arg\max_c p_{ic},\quad H_i = -\textstyle\sum_c p_{ic}\log p_{ic},\quad g_i = \nabla_\theta H_i\big|_{\theta_0}$$
1. **Write** $(z_i, g_i, H_i, \pi_i)$ into queue $\mathcal M_{\hat y_i}$ (capacity $K$, oldest evicted, fp16 priority).
2. **Retrieve** from every non-empty queue $c$ the $k$ entries $\mathcal N_k^c(z_i)$ nearest to $z_i$, $d_{ij} = \lVert z_i - z_j\rVert_2$.
3. **Aggregate**
$$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\ \sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}\,e^{-\beta d_{ij}}\, g_j,\qquad C_i = \{c : \mathcal M_c\neq\emptyset\}$$
4. **Update** (SignSGD): $\theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i)$, $\eta = 0.01$.
5. **Predict** with $\theta_i$, then reset to $\theta_0$.

**Variant (raw gradient).** Steps 1–3 and 5 unchanged; step 4 becomes
$$\theta_i(\eta) = \theta_0 - \eta\,\hat g_i, \qquad \eta \in \{10^{-3}, 2\cdot10^{-3}, 5\cdot10^{-3}, \dots, 20, 50\}.$$
Coordinate $d$ now moves by $\eta\,|\hat g_{i,d}|$ instead of $\eta$. Two reference scales from the logs:
- *same L2 length as sign*: $\eta_{L2} = 0.01\sqrt D / \lVert \hat g_i\rVert_2$
- *same mean move per coordinate*: $\eta_{\text{mean}} = 0.01 / \operatorname{mean}_d |\hat g_{i,d}|$

The update is computed in fp32 and rounded once to the parameter dtype, exactly as SignSGD's
`p.add_(sign, alpha=-lr)` does. That is why `sign_0.01` reproduces Ramen bit for bit.

| Symbol | Meaning | Code | Config | Value |
|---|---|---|---|---|
| $\eta$ | step size | `Arm.eta` | `arms` | sign: 0.01; grad: grid above |
| rule | $\operatorname{sign}(\hat g)$ or $\hat g$ | `SignRule` / `GradientRule` | `arms` | `sign`, `grad` |
| $K$ | queue capacity | `PriorityCache.max_capacity` | `max_capacity` | C10 7,500 · C100 750 · IN-C 75 · DN 300 · EuroSAT 7,500 |
| $k$ | neighbours per queue | `PriorityCache.query` | `topk` | 50 · 5 · 1 · 10 · 50 |
| $\beta$ | distance temperature | `Ramen.beta` | `beta` | 5 · 5 · 0 · 5 · 5 |
| $\hat g_i$ | aggregated gradient | `get_by_sample_grad()` inside the step hook | — | logged: $\lVert\hat g\rVert_2$, mean / max $|\hat g_d|$ |
"""

SETUP = r"""import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
HERE = os.path.abspath('')
sys.path.insert(0, HERE)
from sweep_experiment import SweepExperiment          # first: puts src/ on the path
from sweep_configs import DATASETS, RAMEN_LR
from plots import plot_accuracy_vs_eta, plot_best_gain
pd.set_option('display.width', 220)
exps = {ds: SweepExperiment(ds, seed=0).run() for ds in DATASETS}   # all cached: reads tables and the sweep npz
tables = {ds: e.table() for ds, e in exps.items()}
floors = {ds: d['floor'] for ds, d in DATASETS.items()}
def cnt(n, N): return f'{n:,} of {N:,} ({n / N:.1%})'
"""

DATA = r"""rows = []
for ds, e in exps.items():
    t, r = tables[ds], e.exp.results['NoAdapt']
    N = len(r)
    rows.append(dict(dataset=ds, images=f'{N:,}', domains=r['domain'].nunique(), classes=int(r['label'].max()) + 1,
                     zero_shot_right=cnt(int(t.loc['zero_shot', 'correct']), N),
                     ramen_right=cnt(int(t.loc[f'sign_{RAMEN_LR:g}', 'correct']), N),
                     zero_shot_acc=round(t.loc['zero_shot', 'acc'], 2), ramen_acc=round(t.loc[f'sign_{RAMEN_LR:g}', 'acc'], 2),
                     noise_floor=floors[ds]))
display(pd.DataFrame(rows).set_index('dataset'))
"""

SANITY_MD = r"""## 3. Sanity check

The sweep's run returns Ramen's own logits, and the arm `sign_0.01` re-applies Ramen's step inside the hook. Both
must agree with the cached Ramen run on every image. If they do, the hook, the stream order and the step arithmetic
are all as in Ramen, and the `grad_*` arms differ from Ramen only in the update rule.
"""

SANITY = r"""ok = all([e.sanity_check() for e in exps.values()])
assert ok, 'sanity check failed'
"""

RESULTS_MD = r"""## 4. Results

Accuracy is domain-averaged (mean of per-corruption / per-domain accuracies). `correct` is the pooled count.
`fixed_vs_zs` / `broken_vs_zs` count images that zero-shot got wrong / right and the arm gets right / wrong.
`moved_frac` is the share of the $B \times D$ adapted numbers whose value changed after rounding.
"""

TABLES = r"""for ds, t in tables.items():
    print(f'\n{ds}  (noise floor {floors[ds]})')
    show = t[['eta', 'acc', 'vs_ramen', 'correct', 'images', 'fixed_vs_zs', 'broken_vs_zs', 'same_pred_as_ramen',
              'moved_frac', 'clears_floor']].copy()
    display(show.style.format({'eta': '{:g}', 'acc': '{:.2f}', 'vs_ramen': '{:+.2f}', 'correct': '{:,}',
                               'images': '{:,}', 'fixed_vs_zs': '{:,.0f}', 'broken_vs_zs': '{:,.0f}',
                               'same_pred_as_ramen': '{:.1%}', 'moved_frac': '{:.3f}'}))
"""

SUMMARY = r"""rows = []
for ds, t in tables.items():
    g = t[t['rule'] == 'grad']; b = g['acc'].idxmax()
    ramen = t.loc[f'sign_{RAMEN_LR:g}']
    rows.append(dict(dataset=ds, zero_shot=t.loc['zero_shot', 'acc'], ramen=ramen['acc'], best_eta=g.loc[b, 'eta'],
                     best_grad_acc=g.loc[b, 'acc'], vs_ramen=g.loc[b, 'vs_ramen'],
                     vs_ramen_images=int(g.loc[b, 'correct'] - ramen['correct']),
                     share_of_ramen_gain=(g.loc[b, 'acc'] - t.loc['zero_shot', 'acc']) / (ramen['acc'] - t.loc['zero_shot', 'acc']),
                     floor=floors[ds], clears_floor=bool(g.loc[b, 'vs_ramen'] > floors[ds])))
summary = pd.DataFrame(rows).set_index('dataset')
display(summary.style.format({'zero_shot': '{:.2f}', 'ramen': '{:.2f}', 'best_eta': '{:g}', 'best_grad_acc': '{:.2f}',
                              'vs_ramen': '{:+.2f}', 'vs_ramen_images': '{:+,}', 'share_of_ramen_gain': '{:.0%}'}))
"""

PLOTS = r"""plot_accuracy_vs_eta(tables, floors); plt.show()
plot_best_gain(tables, floors); plt.show()
"""

PER_DOMAIN_MD = r"""### Per domain: best raw-gradient step for each corruption / domain (chosen with labels, diagnostic only)"""

PER_DOMAIN = r"""for ds, e in exps.items():
    pdm = e.per_domain()
    grad_cols = [c for c in pdm.columns if c.startswith('grad_')]
    out = pd.DataFrame({'zero_shot': pdm['zero_shot'], 'ramen': pdm['ramen'],
                        'best_grad_eta': pdm[grad_cols].idxmax(axis=1).str[5:],
                        'best_grad_acc': pdm[grad_cols].max(axis=1)})
    out['best_grad_vs_ramen'] = out['best_grad_acc'] - out['ramen']
    print(f'\n{ds}: per-domain best eta beats Ramen in {(out.best_grad_vs_ramen > 0).sum()} of {len(out)} domains')
    display(out.round(2))
"""

MECH_MD = r"""## 5. Mechanism: how large is $\hat g$, and where does its mass sit?

A sign step moves all $D$ numbers by 0.01. A raw step moves coordinate $d$ by $\eta|\hat g_d|$. If $\hat g$ is
heavy-tailed (max $\gg$ mean), any $\eta$ large enough to move the typical coordinate as far as sign does pushes the
largest coordinates by order 1. A LayerNorm weight near 1 would be driven toward 0 or flipped.
The table gives quantiles over all images of $\lVert\hat g\rVert_2$, mean and max $|\hat g_d|$, the two reference
step sizes, and the max/mean ratio.
"""

MECH = r"""rows = []
for ds, e in exps.items():
    s = e.sweep
    gs = e.grad_stats().loc['q50']
    t = tables[ds]; g = t[t['rule'] == 'grad']
    acc_collapse = g[g['acc'] < t.loc['zero_shot', 'acc'] - 5]
    rows.append(dict(dataset=ds, median_l2=gs['||g_hat||_2'], median_mean_abs=gs['mean |g_hat_d|'],
                     median_max_abs=gs['max |g_hat_d|'], median_max_over_mean=float(np.median(s['g_absmax'] / s['g_absmean'])),
                     eta_L2_match=gs['eta matching sign L2 step'], eta_mean_match=gs['eta matching sign mean |step|'],
                     best_eta=g['acc'].idxmax()[5:],
                     first_eta_5pts_below_zero_shot=(acc_collapse['eta'].min() if len(acc_collapse) else np.nan),
                     max_move_at_best=float(g.loc[g['acc'].idxmax(), 'eta']) * gs['max |g_hat_d|']))
display(pd.DataFrame(rows).set_index('dataset').round(4))
for ds, e in exps.items():
    print(ds); display(e.grad_stats().round(5))
"""

GLOSSARY = r"""## 7. Glossary

| Term | Meaning |
|---|---|
| Ramen | CLIP zero-shot + a per-class memory of past images' entropy gradients; each test image takes one SignSGD step along its neighbours' aggregated gradient, predicts, and resets |
| $\hat g_i$ | the aggregated gradient for image $i$ (step 3 of the method) |
| SignSGD | update $\theta - \eta\,\operatorname{sign}(g)$: every coordinate moves by exactly $\eta$ |
| raw gradient / SGD | update $\theta - \eta\, g$: coordinates move in proportion to their gradient |
| NSGD | normalised SGD, $\theta - \eta\, g/\lVert g\rVert$ (the earlier dead end, `RamenNSGD`) |
| arm | one (rule, $\eta$) setting predicted in the same pass |
| domain-averaged accuracy | mean over corruptions / domains of per-domain accuracy (the headline metric) |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4; a gain counts only above it |
| fixed / broken vs zero-shot | images zero-shot got wrong and the arm gets right / zero-shot got right and the arm gets wrong |
| moved_frac | share of adapted numbers whose stored value changed after the step (tiny steps can round to no change) |
| $\eta_{L2}$, $\eta_{\text{mean}}$ | the raw-gradient step size whose L2 length / mean per-coordinate move equals sign's at 0.01 |
"""


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [md(HEADER), md(MATH), md('## 1. Setup'), code(SETUP), md('## 2. The data'), code(DATA),
                md(SANITY_MD), code(SANITY), md(RESULTS_MD), code(SUMMARY), code(PLOTS), code(TABLES),
                md(PER_DOMAIN_MD), code(PER_DOMAIN), md(MECH_MD), code(MECH), md(INTERPRETATION), md(GLOSSARY)]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nbf.write(nb, '01_sgd_step_sweep.ipynb')


if __name__ == '__main__':
    build()
