"""
Write 01_loo_imagenetc.ipynb (not executed). Interpretation text lives in notebook_text.py.

    python make_notebook.py
    CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_loo_imagenetc.ipynb
"""
import nbformat as nbf

from notebook_text import GLOSSARY, INTERPRETATION

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# Leave-one-out active set (j ≠ i): Ramen's update and the true-label gradient on ImageNet-C

**Question.** Ramen writes each test image into its zero-shot class queue *before* retrieval, so the image can
retrieve its own entry. On ImageNet-C ($k = 1$ neighbour per queue, $\beta = 0$) the own entry sits at distance 0 and
always fills its zero-shot queue's slot. What happens to the update direction, and to accuracy, if the active set is
built from the other entries only ($j \neq i$)?

**Hypotheses (pre-registered in `loo_configs.py` before the full run).**
- **L1** Removing the own entry lowers the median $\cos(\hat g_i, g^{CE}_i)$ on zero-shot-**right** images (the own
  entropy gradient is $+0.99$ aligned there) and raises it on zero-shot-**wrong** images (own: $-0.11$).
- **L2** Accuracy differs from Ramen by more than the ImageNet-C noise floor (0.54, domain-averaged); sign not predicted.
- **L3** The entry that replaces the own entry is often another corruption of the same photo (count, no threshold).

**Why this test.** The memory is identical in both runs (writing does not depend on adaptation), so the per-image
comparison with the cached Ramen probe run (`ga_probe`, 2026-11-18_grad_alignment) isolates the own entry exactly.
One GPU run (~17 min).

**Runs.**

| Run | What it does | Uses true labels? |
|---|---|---|
| `NoAdapt` | zero-shot CLIP (cached) | no |
| `Ramen` | Ramen (cached) | no |
| `ga_probe` | Ramen + gradient probe (cached, 2026-11-18); predictions = Ramen's on 75,000 of 75,000 | **only to measure** |
| `ga_probe_loo` | leave-one-out active set (`RamenGradientProbeLOO`, `exclude_self: true`) + the same probe | **only to measure**; the variant itself is label-free |
| `ga_probe_loo_off` | same code, `exclude_self: false` (smoke subset only) | — |

**Data.** ImageNet-C 5K: 75,000 images (the same 5,000 photos under 15 corruptions, severity 5), 1,000 classes; CLIP
ViT-B/16; `cfg/ImageNetC5K/Ramen.yaml`: queue capacity $K = 75$, $k = 1$, $\beta = 0$, SignSGD $\eta = 0.01$, fp16
priorities (as Ramen). Mixed stream, batch size 100.

**Seeds.** Seed 0 only (a seed sets the stream order; NoAdapt does not depend on it). Screening run: the accuracy
change is judged against the floor, seeds 1–4 only if it clears it.

**How the runs were produced.** `CUDA_VISIBLE_DEVICES=2 python run_loo.py ImageNetC5K 0 --smoke smoke` (200 images
per corruption; checks below), `check_loo.py ImageNetC5K`, then `run_loo.py ImageNetC5K 0`. Cached in
`new_experiments/results/ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s0_ga_probe_loo{.pkl,_stats.pkl}`.

**What counts as a result.** L1 from medians; L2 = |accuracy change| > 0.54 (domain-averaged); everything else is
descriptive.

**Sections.** 1 setup · 2 data · 3 sanity checks · 4 accuracy · 5 directions · 6 the replacement entry · 7 hypotheses
· 8 interpretation · 9 glossary."""

MATH = r"""## Method

**Baseline (Ramen).** Batch $x_1,\dots,x_B$; $\theta_0$ = LayerNorm affine parameters of the CLIP image encoder
($D = 39{,}936$); $z_i$ normalised feature, $p_i = \operatorname{softmax}(100\, z_i^\top W)$,
$\hat y_i = \arg\max_c p_{ic}$, $H_i$ entropy, $g_i = \nabla_\theta H_i|_{\theta_0}$.
1. Write $(z_i, g_i, H_i, \pi_i)$ to queue $\mathcal M_{\hat y_i}$ (before retrieval; full queue keeps the $K$ newest,
   fp16 priorities).
2. Retrieve $\mathcal N_k^c(z_i)$ = the $k$ entries of $\mathcal M_c$ nearest to $z_i$, $d_{ij} = \lVert z_i - z_j\rVert_2$.
3. $\hat g_i = \frac{1}{|C|}\sum_{c \in C}\sum_{j \in \mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$, $C$ = non-empty queues.
4. $\theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i)$; predict with $\theta_i$; reset.

**Variant `ga_probe_loo` (j ≠ i, label-free).** Only step 2 changes:
$$\mathcal N_k^{c,-i}(z_i) = \operatorname*{arg\,min}_{S \subseteq \mathcal M_c \setminus \{i\},\ |S| = \min(k, |\mathcal M_c|)} \sum_{j \in S} d_{ij}
\qquad\text{(baseline: } S \subseteq \mathcal M_c\text{)}$$
implemented by setting $d_{ii} = +\infty$ before the per-queue top-$k$ (`RamenGradientProbeLOO.neighbours`). Hidden
or missing neighbours get weight 0. $|C|$ stays the batch-wide count of non-empty queues; since the step is
$\operatorname{sign}(\hat g_i)$, a per-image rescaling would not change anything. With $k = 1$, $\beta = 0$:
$$\hat g_i^{\text{LOO}} = \hat g_i - \tfrac{1}{|C|} e^{-H_i} g_i + \tfrac{1}{|C|} e^{-H_{r(i)}} g_{r(i)},
\qquad r(i) = \arg\min_{j \in \mathcal M_{\hat y_i},\, j \neq i} d_{ij}$$
for every image whose entry was stored (if the queue holds only $i$, the last term is 0). Images not stored (full
queue after the fp16 priority counter saturates, ~65.5k) are unaffected: their own entry was never in memory.

**Measured (ORACLE, uses the true label $y_i$; never fed back).** $g^{CE}_i = \nabla_\theta[-\log p_{i y_i}]|_{\theta_0}$;
`cos_update` $= \cos(\hat g_i, g^{CE}_i)$, `cos_step` $= \cos(\operatorname{sign}\hat g_i, g^{CE}_i)$ (sets the
first-order change of the true-class loss), `agree_step` ($|g^{CE}|$-weighted sign agreement, 0.5 = chance),
`cos_self` $= \cos(g_i, g^{CE}_i)$, control `cos_update_shuffled` $= \cos(\hat g_i, g^{CE}_{i'})$ ($i'$ another image of
the batch). Parts $\hat g_i = s_i + t_i + u_i + o_i$ (own entry / rest of true-class queue / rest of zero-shot queue
if $\hat y_i \ne y_i$ / other queues), computed on the same active set, so $s_i = 0$ under leave-one-out. For the
replacement $r(i)$: its stream position, distance $d_{i r(i)}$, weight $e^{-H_{r(i)}}$, whether it is the same photo
(same `sample_idx`, another corruption) and whether its true label equals $y_i$ (oracle).

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $K$ | queue capacity | `PriorityCache.max_capacity` | `max_capacity` | 75 |
| $k$ | neighbours per queue | `RamenGradientProbeLOO.neighbours` | `topk` | 1 |
| $\beta$ | distance temperature | `Ramen.beta` | `beta` | 0 |
| $\eta$ | step size | `SignSGD` | `lr` | 0.01 |
| $\{i\}$ excluded | leave-one-out switch | `RamenGradientProbeLOO.exclude_self` | `exclude_self` | true (`ga_probe_loo`) / false (`_off`) |
| $r(i)$ | replacement entry | `stats['loo']['nn_pos']` | — | — |"""

CELLS = [
    md(HEADER), md(MATH),
    md('## 1. Setup'),
    code("""import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
from loo_experiment import LOOExperiment
from loo_analysis import LOOComparison
from loo_plots import plot_per_domain, plot_flips, plot_dumbbell, plot_stream, plot_fix_rate
c = LOOComparison(LOOExperiment('ImageNetC5K', seed=0))"""),
    md('## 2. The data the code ran on\n\nImages and zero-shot errors per corruption (the denominators for '
       'everything below).'),
    code('c.data()'),
    md('## 3. Sanity checks\n\nSmoke subset (200 images per corruption, 3,000 images): `ga_probe_loo_off` (same code '
       'path, empty mask) must equal Ramen on 100.00% of images, its zero-shot-queue top-1 must be the image itself '
       'whenever stored, and under leave-one-out the own entry must never be retrieved. `check_loo.py`: the parts '
       'rebuild the leave-one-out update (G3\'), and the update equals Ramen\'s minus the own term plus the '
       'next-nearest entry, rebuilt by hand (G5). Then the full stream: same stream and same zero-shot filing as '
       '`ga_probe`.'),
    code("""for f in ('logs/smoke_ImageNetC5K_s0.log', 'logs/check_loo_ImageNetC5K.log'):
    print(''.join(l for l in open(f) if any(k in l for k in ('==', 'top-1', 'G3', 'G5', 'PASS', 'FAIL'))))
print('full stream: same positions and zero-shot filing as ga_probe on', f'{len(c.base):,}', 'images (asserted)')"""),
    md('## 4. Accuracy\n\nDomain-averaged = mean of the 15 per-corruption accuracies (headline); pooled = over all '
       '75,000 images. Fixed / broken are counted against zero-shot.'),
    code('c.accuracy()'),
    code("c.transitions()"),
    code("plot_flips(c.transitions()); plt.show()"),
    code("t = c.per_domain(); display(t); plot_per_domain(t, c.floor); plt.show()"),
    md('## 5. Directions\n\nMedian cosines with the true-label CE gradient $g^{CE}$, per run, split by zero-shot '
       'right / wrong (pre-registered L1 uses `update`).'),
    code('c.directions()'),
    md('Per image, the change of $\\cos(\\operatorname{sign}\\hat g, g^{CE})$ (leave-one-out − Ramen). Images whose '
       'own entry was not stored (fp16 freeze) cannot change.'),
    code("p = c.paired(); display(p); plot_dumbbell(p); plt.show()"),
    md('By outcome against zero-shot, each run with its own outcome labels.'),
    code("display(c.by_outcome('Ramen')); display(c.by_outcome('leave-one-out'))"),
    md('Where the alignment of fixed images comes from (mean additive parts of `cos_update`).'),
    code("c.decomposition('fixed by Ramen')"),
    code("plot_fix_rate(c.fix_rate_deciles('Ramen'), c.fix_rate_deciles('leave-one-out')); plt.show()"),
    md('## 6. The replacement entry\n\nWith $k = 1$, leaving out $i$ lets the zero-shot queue\'s next-nearest '
       'entry $r(i)$ in. Is it another corruption of the same photo, and does it share the true label (oracle '
       'measure)? For zero-shot-right images, a same-label replacement is filed correctly; for zero-shot-wrong '
       'ones it sits in the wrong-class queue, like $i$.'),
    code('c.replacement()'),
    code('c.same_photo_effect()'),
    code("plot_stream(c.stream(window=2000)); plt.show()"),
    md('## 7. Pre-registered hypotheses'),
    code('c.hypotheses()'),
    md(INTERPRETATION),
    md(GLOSSARY),
]

if __name__ == '__main__':
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nbf.write(nb, '01_loo_imagenetc.ipynb')
    print('wrote 01_loo_imagenetc.ipynb')
