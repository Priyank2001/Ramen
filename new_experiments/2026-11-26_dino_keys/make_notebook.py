"""
Write 01_dino_keys_domainnet.ipynb (not executed).

    python make_notebook.py
    ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_dino_keys_domainnet.ipynb
"""
import json

import nbformat as nbf

from interpretation import INTERPRETATION

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
with open('beta_matched.json') as f:
    BM = json.load(f)

HEADER = rf"""# Does measuring Ramen's retrieval distance in DINOv2 space instead of CLIP space help on DomainNet?

**Question.** Ramen decides how close a stored test image is to the current one by the Euclidean distance between
their CLIP image features. That one distance does two jobs: it picks the $k = 10$ nearest stored images of each
class queue (**search**), and it scales each retrieved gradient by $e^{{-\beta d}}$ with $\beta = 5$ (**weight**).
CLIP's image space is shaped by language; DINOv2 is a self-supervised vision model whose features group images by
visual similarity. If DINOv2 neighbours are better neighbours, retrieval should build a better update.

**Hypothesis (pre-registered 2026-11-26, `dk_configs.py`, before any full run).** Replacing both uses of the CLIP
distance by DINOv2 distance (`dk_dino`) raises domain-averaged accuracy above Ramen by more than the noise floor,
0.11 points. A variant whose gain is below −0.11 hurts; between ±0.11 it is null.

**Why this test.** A 2 × 2 split (search space × weight space) tells which of the two uses carries any effect; a
β-matched DINO run and two sharper CLIP-only runs tell whether a change at β = 5 is only a temperature effect: DINOv2 distances are larger
(median retrieved distance {BM['dino_median_dist']:.3f} vs {BM['clip_median_dist']:.3f} in CLIP on the smoke run), so the
same β down-weights neighbours more.

**Variants** (all `RamenDinoKeys`, built on `cfg/DomainNet/Ramen.yaml`: K = 300, k = 10, η = 0.01, SignSGD).

| Run | Search (top-k) by | Weight distance by | β | Uses true labels? |
|---|---|---|---|---|
| `Ramen` (cached) | CLIP | CLIP | 5 | no |
| `dk_off` | CLIP | CLIP | 5 | no (must equal Ramen exactly; logs the diagnostics below) |
| `dk_dino` (**the requested run**) | DINOv2 | DINOv2 | 5 | no |
| `dk_dino_search` | DINOv2 | CLIP | 5 | no |
| `dk_dino_weight` | CLIP | DINOv2 | 5 | no |
| `dk_dino_bmatch` | DINOv2 | DINOv2 | {BM['beta_matched']:.3f} | no |
| `dk_clip_bsharp` (control) | CLIP | CLIP | {5 * BM['dino_median_dist'] / BM['clip_median_dist']:.3f} | no |
| `dk_clip_b10` (control) | CLIP | CLIP | 10 | no |

The two controls were added after the first five runs, with their reading fixed before they ran: CLIP-only Ramen
with the same weight sharpness as DINO at β = 5 (β = 5 × median DINO / median CLIP distance) and with β = 10. If
either comes within the floor of `dk_dino_weight`, the DINO gain is just a sharper weight; if both stay below
+0.47, DINO space adds something.

True labels enter **only the logs** (`true_share`, the share of retrieval weight on stored images with the query's
true label), never a prediction.

**Data.** DomainNet, all 596,006 test images of 6 domains (clipart 48,833, infograph 53,201, painting 75,759,
quickdraw 172,500, real 175,327, sketch 70,386), 345 classes, one shuffled mixed-domain stream, batch 100.
CLIP ViT-B/32 (prompt ensemble) for zero-shot, gradients and filing; DINOv2 ViT-B/14 (torch.hub
`facebookresearch/dinov2`, frozen) for the distances.

**Seeds.** Seed 0 only (screening run). A seed sets the stream order; NoAdapt does not depend on it. Seeds 1–4 only
for a variant that clears the floor.

**How the runs were produced.** `run_dino_keys.py DomainNet 0 --smoke smoke` (200 images per domain; dk_off == Ramen,
writes `beta_matched.json`), then `run_dino_keys.py DomainNet 0 --runs <name>` detached on three RTX 3090s (~75 min
per run). Results: `new_experiments/results/DomainNet_clip_vitbase32_mixed_nall_bs100_s0_dk_*.pkl` (+ `_stats.pkl`).

**What counts as a result.** Domain-averaged accuracy (mean of the 6 per-domain accuracies) minus Ramen's, against
the noise floor 0.11 (2 × Ramen's max − min over seeds 0–4).

**Sections.** 1 Setup · 2 Data · 3 Sanity check · 4 Results · 5 Mechanism · 6 Interpretation · 7 Glossary
"""

MATH = rf"""## Method

**Notation.** Batch $t$ holds $x_1,\dots,x_B$ ($B = 100$). $\theta_0$ = the affine weights and biases of every
LayerNorm of the CLIP image encoder (the only adapted parameters; each sample gets its own copy $\theta_i$). $w_c$ =
normalised text embedding of class $c \in \{{1,\dots,C\}}$, $C = 345$.

$$z_i = \frac{{f_{{\theta_0}}(x_i)}}{{\lVert f_{{\theta_0}}(x_i) \rVert_2}}, \qquad
p_i = \operatorname{{softmax}}\big(100\, z_i^\top W\big), \qquad
\hat y_i = \arg\max_c p_{{ic}}, \qquad
H_i = -\sum_c p_{{ic}} \log p_{{ic}}, \qquad
g_i = \nabla_{{\theta}} H_i \big|_{{\theta_0}}$$

**Ramen (baseline).**
1. *Write* (before retrieval, so each image also retrieves itself): add $(z_i, g_i, H_i, \pi_i)$ to queue
   $\mathcal M_{{\hat y_i}}$; a full queue (capacity $K$) replaces its lowest-priority (oldest) entry.
2. *Retrieve*: $\mathcal N_k^c(z_i)$ = the $k$ entries of $\mathcal M_c$ nearest to $z_i$, with $d_{{ij}} = \lVert z_i - z_j\rVert_2$.
3. *Aggregate*: $\displaystyle \hat g_i = \frac{{1}}{{|C_i|}} \sum_{{c \in C_i}} \sum_{{j \in \mathcal N_k^c(z_i)}} e^{{-H_j}}\, e^{{-\beta d_{{ij}}}}\, g_j$,
   $C_i$ = non-empty queues.
4. *Update and predict*: $\theta_i = \theta_0 - \eta \operatorname{{sign}}(\hat g_i)$, predict with $\theta_i$, reset to $\theta_0$.

**The variant.** Let $\phi$ be the frozen DINOv2 ViT-B/14 and $u_i = \phi(x_i) / \lVert\phi(x_i)\rVert_2$ (CLS token;
the same 224 × 224 crop CLIP sees, re-normalised with ImageNet mean/std). Each entry stores $z_j$ and $u_j$. Two
switches choose the space of each distance:

$$\text{{search: }} \mathcal N_k^c(i) = \operatorname*{{arg\,min}}_{{S \subseteq \mathcal M_c,\ |S| = k}} \sum_{{j \in S}} \lVert s_i - s_j \rVert_2,
\qquad s = \begin{{cases}} z & \texttt{{search\_space = clip}} \\ u & \texttt{{search\_space = dino}} \end{{cases}}$$

$$\text{{weight: }} d_{{ij}} = \lVert r_i - r_j \rVert_2, \qquad
r = \begin{{cases}} z & \texttt{{weight\_space = clip}} \\ u & \texttt{{weight\_space = dino}} \end{{cases}}$$

Everything else (values $g_j$, entropies $H_j$, filing by $\hat y_i$, the $1/|C_i|$ average, the step, prediction
and reset) is Ramen's. Because the step uses $\operatorname{{sign}}(\hat g_i)$, only the **relative** weights matter:
multiplying every weight by the same constant changes nothing. A larger β concentrates weight on the nearest entries,
and on the image's own entry (distance 0).

**β matching (pre-registered rule).** $\beta_{{\text{{dino}}}} = 5 \cdot \tilde d_{{\text{{clip}}}} / \tilde d_{{\text{{dino}}}}
= 5 \cdot {BM['clip_median_dist']:.4f} / {BM['dino_median_dist']:.4f} = {BM['beta_matched']:.3f}$, with $\tilde d$ the
median over smoke-run queries of the mean retrieved distance, so the typical exponent $\beta \tilde d$ is the same in
both spaces.

**Diagnostic (uses true labels $y$; never used to predict).**
$$\text{{true\_share}}_i = \frac{{\sum_{{c,j}} a_{{ij}}\, \mathbb 1[y_j = y_i]}}{{\sum_{{c,j}} a_{{ij}}}}, \qquad
a_{{ij}} = e^{{-H_j}} e^{{-\beta d_{{ij}}}},$$
and $\text{{self\_share}}_i$ = the share of $a_{{ij}}$ on the image's own entry $j = i$, so
$\text{{true\_share\_others}} = (\text{{true}} - \text{{self}})/(1 - \text{{self}})$ asks whether the *other* retrieved
images carry the right label.

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $K$ | queue capacity | `TwoSpaceCache.max_capacity` | `max_capacity` | 300 |
| $k$ | neighbours per queue | `TwoSpaceCache.query2` | `topk` | 10 |
| $\beta$ | distance temperature | `Ramen.beta` | `beta` | 5 (3.644 in `dk_dino_bmatch`) |
| $s$ | search space | `RamenDinoKeys.search_space` | `search_space` | clip / dino |
| $r$ | weight space | `RamenDinoKeys.weight_space` | `weight_space` | clip / dino |
| $\phi$ | DINOv2 encoder | `dk_spaces.DinoV2KeySpace` | `DINO_ARCH` | `dinov2_vitb14` |
| $\eta$ | step size | `SignSGD` | `lr` | 0.01 |
| $y_i$ | true label (logs only) | `TwoSpaceCache.tags` | — | — |
"""

SETUP = """import os, sys, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # analysis only: every run below loads from cache
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from dk_experiment import DinoKeysExperiment
from analysis import (RUNS, LABELS, fmt, available, data_table, per_domain, per_domain_images, true_share_table,
                      share_by_outcome, share_over_stream, distance_table, flips_vs_ramen, self_table,
                      self_decomposition, gain_by_written, written_over_stream)
from plots import plot_gain_vs_floor, plot_domain_delta, plot_true_share, plot_share_over_stream
pd.set_option('display.width', 200)

e = DinoKeysExperiment('DomainNet', seed=0)
for name in ['NoAdapt', 'Ramen', *RUNS]:
    if e.is_cached(name):
        e.run(name)
runs = available(e, RUNS)
missing = [r for r in RUNS if r not in runs]
print('loaded:', ['NoAdapt', 'Ramen', *runs], '| not finished:', missing or 'none')"""

DATA_MD = """## 2. The data the code ran on

Images per domain and the two cached reference runs (seed 0). Every count below is out of these images."""

DATA = """display(data_table(e))"""

SANITY_MD = """## 3. Sanity check

`dk_off` runs the new code with both distances in CLIP space; it must give Ramen's prediction on every image.
Checked on the smoke run (200 images per domain) before launching, and on the full stream here."""

SANITY = """smoke = DinoKeysExperiment('DomainNet', seed=0, n_per_domain=200, results_dir='smoke')
for n in ('Ramen', 'dk_off'):
    smoke.run(n)
smoke.sanity_check('dk_off', 'Ramen')
if 'dk_off' in runs:
    assert e.sanity_check('dk_off', 'Ramen'), 'dk_off differs from Ramen: the comparison would measure a bug'
else:
    print('full dk_off not finished: only the smoke check is available')"""

RESULTS_MD = """## 4. Results

Domain-averaged accuracy (%), seed 0. `vs_ramen` in points and in images (pooled count difference), images fixed /
broken relative to Ramen. `true_share` is the mean share of retrieval weight on stored images of the query's true
label (section 5)."""

RESULTS = """t = e.table(['NoAdapt', 'Ramen', *runs])
display(t.round({'acc': 2, 'vs_ramen': 2, 'beta': 3, 'true_share': 3}))
for r in runs:
    row = t.loc[r]
    verdict = 'HELPS' if row.vs_ramen > e.floor else 'HURTS' if row.vs_ramen < -e.floor else 'null'
    print(f'{r:16s} {row.acc:6.2f}  {row.vs_ramen:+.2f} pts ({int(row.vs_ramen_images):+,} images)  '
          f'fixed {int(row.fixed_vs_ramen):,} / broken {int(row.broken_vs_ramen):,}  -> {verdict}')"""

GAIN = """best = t.loc[[r for r in runs if r != 'dk_off'], 'vs_ramen']
title = (f'DINOv2 distances vs Ramen on DomainNet (seed 0): best {best.idxmax()} {best.max():+.2f} pts, '
         f'floor ±{e.floor}')
plot_gain_vs_floor(t.loc[['NoAdapt', 'Ramen', *runs]], e.floor, title); plt.show()"""

DOMAIN_MD = """### Per domain

Accuracy minus Ramen per domain (points, and images below). The domain average is the headline number; domains
differ in size, so a pooled image count can move differently from the average."""

DOMAIN = """acc, delta = per_domain(e, runs)
display(acc.round(2))
dimg = per_domain_images(e, runs)
worst = delta.drop(index='domain average').stack().idxmin()
plot_domain_delta(delta, dimg, f'Accuracy minus Ramen per domain (pts / images); largest drop: {worst[1]} on {worst[0]}')
plt.show()"""

MECH_MD = """## 5. Mechanism

**Who gets the retrieval weight?** For each query, the share of total weight $a_{ij} = e^{-H_j}e^{-\\beta d_{ij}}$
that lands on (i) the query's own entry and (ii) stored images of its true label. **Uses true labels: a diagnostic,
not part of any method.**

An image can only retrieve itself if it was written to memory. With Ramen's fp16 priorities, full queues stop
accepting images after 65,520 inserts, so most images late in the stream are never written. Writing depends only on
the CLIP zero-shot class and arrival order, which are the same in every run, so the written / not-written mask from
`dk_off`'s log holds for all runs. Self weight is logged exactly for `dk_off` and `dk_dino_search` and reconstructed as
$e^{-H_i}\\cdot\\mathbb 1[\\text{written}_i]$ for the other three (exact up to fp16 rounding, since their self-distance
in DINO space is exactly 0)."""

MECH = """display(written_over_stream(e))
st = self_table(e, runs)
display(st.round(3))
share = true_share_table(e, runs)
plot_true_share(share, 'Share of retrieval weight on the query\\'s true label, by domain'); plt.show()"""

MECH2_MD = """### Does the shift come from other images or from the image itself?

`true_share_others` removes the query's own entry. If DINO only raised `self_share`, the update would move toward
the image's own entropy gradient (plain per-image entropy minimisation), not toward better neighbours, and the gain
would sit on images that were written. The first table splits the net gain vs Ramen by written / not written."""

MECH2 = """g = gain_by_written(e, [r for r in runs if r != 'dk_off'])
display(g.pivot(index='run', columns='group', values='net_vs_ramen'))
dec = self_decomposition(e, runs)
by_dom = pd.DataFrame({(r, k): d.groupby('domain', observed=True)[k].mean()
                       for r, d in dec.items() for k in ('self_share', 'true_share_others')})
display((by_dom * 100).round(1))
groups, counts = share_by_outcome(e, runs)
print('true_share by zero-shot outcome (images: ' +
      ', '.join(f'{g} {n:,}' for g, n in counts.items()) + ')')
display((groups * 100).round(1))"""

STREAM_MD = """### Over the stream

Rolling mean (20,000 images) of `true_share`. Queues fill in the first ~100k images (345 × 300 = 103,500 slots), and
fp16 priorities freeze full queues after 65,520 inserts (a known Ramen behaviour kept here so that `dk_off` == Ramen)."""

STREAM = """plot_share_over_stream(share_over_stream(e, runs), 'Weight on the true label over the stream'); plt.show()
display(distance_table(e, runs).round(3))"""

FLIPS_MD = """### Fixed and broken images vs Ramen, by domain"""

FLIPS = """f = flips_vs_ramen(e, [r for r in runs if r != 'dk_off'])
f['net'] = f['fixed'] - f['broken']
display(f.pivot(index='domain', columns='run', values=['fixed', 'broken', 'net']))"""

GLOSSARY = """## 7. Glossary

| Term | Meaning |
|---|---|
| Ramen | The baseline TTA method: per-class queues of past test images (key, entropy gradient); each image is adapted with a SignSGD step along a weighted sum of retrieved gradients, then the model is reset. |
| search space | The embedding in which the k nearest entries of each queue are chosen. |
| weight space | The embedding in which the distance d of the weight $e^{-\\beta d}$ is measured. |
| DINOv2 | Self-supervised ViT (Meta, 2023) trained without text; here ViT-B/14, frozen, CLS token as the image embedding. |
| β (beta) | Distance temperature: larger β puts more of the weight on the nearest entries (and on the image's own entry). |
| β matched | β rescaled so that β × typical retrieved distance is the same in DINO space as in CLIP space (3.644). |
| filing | Which queue an image is written to: its CLIP zero-shot prediction, unchanged here. |
| self entry | The image's own (key, gradient), written before retrieval, so it is always retrieved at distance 0. |
| true_share | Share of a query's retrieval weight on entries with its true label (uses labels; diagnostic only). |
| self_share / true_share_others | The part of the weight on the image's own entry / the true-label share among the other entries. |
| domain-averaged accuracy | Mean of the six per-domain accuracies (the headline metric); pooled = over all images. |
| noise floor | 2 × (max − min) of Ramen's domain-averaged accuracy over seeds 0–4 = 0.11 on DomainNet. |
| fixed / broken | Images the variant gets right where Ramen is wrong / wrong where Ramen is right. |
| fp16 priority freeze | Ramen stores arrival counters in fp16; after 65,520 inserts they saturate and full queues stop updating. |
"""

nb = nbf.v4.new_notebook()
nb.cells = [md(HEADER), md(MATH), md('## 1. Setup'), code(SETUP), md(DATA_MD), code(DATA), md(SANITY_MD),
            code(SANITY), md(RESULTS_MD), code(RESULTS), code(GAIN), md(DOMAIN_MD), code(DOMAIN), md(MECH_MD),
            code(MECH), md(MECH2_MD), code(MECH2), md(STREAM_MD), code(STREAM), md(FLIPS_MD), code(FLIPS),
            md(INTERPRETATION), md(GLOSSARY)]
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '01_dino_keys_domainnet.ipynb')
print('wrote 01_dino_keys_domainnet.ipynb')
