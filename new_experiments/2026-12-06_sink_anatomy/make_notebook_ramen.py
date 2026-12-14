"""
Writes 02_ramen_fixed_broken_heatmaps.ipynb: heatmaps of the images Ramen fixes and breaks on ImageNet-C (seed 0). Then:

    python make_notebook_ramen.py && jupyter nbconvert --to notebook --execute --inplace 02_ramen_fixed_broken_heatmaps.ipynb

Needs OUT/ramen_capture.npz (ramen_capture.py) and OUT/ramen_maps.npz (ramen_maps.py).
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# Heatmaps of the images Ramen fixes and breaks (ImageNet-C, seed 0)

**Question.** Where in the image does the encoder look before and after Ramen's update, for images Ramen *fixes* (zero-shot wrong → Ramen right)
and *breaks* (zero-shot right → Ramen wrong)? Companion to `01_sink_anatomy.ipynb`.

**What Ramen changes.** Ramen does not re-weight the output: for each test image it retrieves stored gradients from its memory and takes one
signSGD step on the image encoder's 26 LayerNorm scale/shift vectors, then classifies with that per-image encoder and resets it. So a "Ramen
heatmap" has to come from that image's *adapted encoder*. Those parameters are not stored in the cached run, so `ramen_capture.py` re-runs Ramen
exactly and reads them out for 600 images:
- 200 fixed, 200 broken: random (seed 0) out of the stream's 7,205 fixed and 2,864 broken images
- 200 unchanged (Ramen predicts the zero-shot class) as the reference

`ramen_maps.py` then computes the relevance maps with the zero-shot and with the adapted encoder.

**Data.** CLIP ViT-B/16, ImageNet-C 5K severity 5: 15 corruptions × 5,000 = 75,000 images in one mixed stream, batch 100, seed 0.
Ramen config `cfg/ImageNetC5K/Ramen.yaml`: 75 entries per class, top-1 retrieval per class, $\beta = 0$, signSGD, lr 0.01.

**Read with care.** Notebook 01 found that these relevance maps (Chefer et al. 2021) are largely *class-agnostic* on CLIP: for one image, the maps
for two different classes correlate at about 0.9, and much of the relevance sits on high-norm background "artifact" tokens. The maps show where
the encoder looks, not where a class's evidence is. Splitting each change into "encoder changed" and "class changed" below is there to keep
that in view.

**How it was produced.**
```
CUDA_VISIBLE_DEVICES=2 python ramen_capture.py   # re-run Ramen, capture per-image LayerNorm parameters (~10 min)
CUDA_VISIBLE_DEVICES=2 python ramen_maps.py      # four maps per captured image (~2 min)
python make_notebook_ramen.py && jupyter nbconvert --to notebook --execute --inplace 02_ramen_fixed_broken_heatmaps.ipynb
```"""

FORMULATION = r"""## Formulation

**Ramen** (as in `src/methods/Ramen.py`). Image $x_i$, encoder parameters $\theta_0$ (pretrained), LayerNorm parameters $\phi \subset \theta$ (26 pairs
$(\gamma, \beta) \in \mathbb R^{768}$), feature $z(x;\phi)$, zero-shot class $\hat y_i = \arg\max_c 100\,z(x_i;\phi_0)^\top w_c$.
1. $x_i$ is filed in queue $Q_{\hat y_i}$ with key $z_i$, value $g_i = \nabla_\phi H(p(x_i;\phi_0))$ (gradient of its own prediction entropy) and weight $e^{-H_i}$.
2. Retrieval: from each non-empty queue $Q_c$, the entry nearest to $z_i$; $\;\hat g_i = \frac{1}{|\{c: Q_c \neq \emptyset\}|}\sum_c e^{-H_{j_c}}\, g_{j_c}$.
3. Update and predict: $\phi_i = \phi_0 - \eta\,\mathrm{sign}(\hat g_i)$ with $\eta = 0.01$; $\;\hat y^{R}_i = \arg\max_c z(x_i;\phi_i)^\top w_c$.

**Categories** ($y_i$ true label): fixed $\hat y_i \ne y_i,\ \hat y^R_i = y_i$; broken $\hat y_i = y_i,\ \hat y^R_i \ne y_i$; unchanged $\hat y^R_i = \hat y_i$.

**Maps** (relevance $m$ as in notebook 01, for class $c$ under parameters $\phi$):
- $m_0^{zs} = m(\hat y_i;\phi_0)$: what the zero-shot model looks at
- $m_1^{R} = m(\hat y^R_i;\phi_i)$: what Ramen's model looks at
- $m_1^{zs} = m(\hat y_i;\phi_i)$, $m_0^{R} = m(\hat y^R_i;\phi_0)$: one factor changed at a time

**Measures.** $p = m^+/\sum m^+$ (map as a distribution over the 196 patches).
- correlation of two maps (Pearson over patches): total $\rho(m_0^{zs}, m_1^R)$, encoder only $\rho(m_0^{zs}, m_1^{zs})$, class only $\rho(m_0^{zs}, m_0^{R})$
- mass moved $= \tfrac12 \lVert p_1^R - p_0^{zs} \rVert_1$ (0 = same map, 1 = disjoint)
- object overlap: share of the map in the top 20% patches of the clean image's true-class map (uniform 0.20)
- feature change $\cos(z(x_i;\phi_0), z(x_i;\phi_i))$

| Symbol | Code | Value |
|---|---|---|
| $\phi_i$ | `RamenCapture` reads `weight_by_sample`, `bias_by_sample` after `step_and_zero_grad` | 26 × 2 × 768 |
| $\eta$, sign | `cfg/ImageNetC5K/Ramen.yaml` `lr`, `optimizer: signsgd` | 0.01 |
| maps | `ramen_maps.py` → `ramen_maps.npz` (`m0_zs`, `m1_r`, `m1_zs`, `m0_r`) | fp32 |"""


def interpretation():
    path = os.path.join(HERE, 'interpretation_ramen.md')
    return open(path).read() if os.path.exists(path) else '## Interpretation\n\n(to be written after the results)'


cells = [md(HEADER), md(FORMULATION), code("""import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from IPython.display import display
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.precision', 2)
from analysis import Anatomy, RamenMaps, class_similarity
from figure_titles import T_RAMEN as T
import plots
a = Anatomy(); rm = RamenMaps(a)""")]

cells += [md("""## 1. Data and sanity

Fixed and broken images over the whole stream, per corruption (Ramen seed-0 cached run vs zero-shot)."""),
          code("""t = rm.counts(); display(t)"""),
          code("""for l in open('logs/ramen_capture.log').read().replace('\\r', '\\n').splitlines():
    if l.startswith(('re-run', 'wrote')): print(l)
for l in open('logs/ramen_maps.log'):
    if not l.startswith('Warn'): print(l.strip())""")]

cells += [md("""## 2. Images Ramen fixes

Eight random fixed images: four that were zero-shot *sink* errors (predicted into one of the corruption's 10 most-predicted classes) and four
other errors. Columns 3–4 use the same colour scale per map (each map scaled to its own maximum); column 5 is the difference of the two maps
as distributions."""),
          code("""plots.ramen_gallery(rm, rm.pick('fixed', 8, n_sink=4), T['fixed']);""")]

cells += [md("""## 3. Images Ramen breaks"""),
          code("""plots.ramen_gallery(rm, rm.pick('broken', 8), T['broken']);""")]

cells += [md("""## 4. How much does the map change? (all 600 captured images)

Medians per category. `corr_encoder_only` keeps the class fixed and swaps in Ramen's encoder; `corr_class_only` keeps the zero-shot encoder and
swaps the class (for unchanged images the class is the same, so it is 1)."""),
          code("""ch = rm.change(); display(ch)"""),
          code("""plots.category_dots(ch, ['corr_class_only', 'corr_encoder_only', 'corr_total'],
                    ['class changed only', 'encoder changed only', 'both (zero-shot map vs Ramen map)'],
                    T['corr'], 'median correlation with the zero-shot map (1 = identical)');"""),
          code("""plots.category_dots(ch, ['overlap_zero_shot', 'overlap_ramen'], ['zero-shot map', 'Ramen map'], T['overlap'],
                    "median share of the map on the object (top 20% of the clean image's true-class map)", ref=(0.20, 'uniform'));""")]

cells += [md("""## 5. Which classes does Ramen switch between? (whole stream)

Text-head cosine $w_c^\\top w_{c'}$ between the classes involved, medians. A proxy for semantic closeness."""),
          code("""display(class_similarity(rm))""")]

cells += [md(interpretation())]

cells += [md(r"""## Glossary

| term | meaning |
|---|---|
| fixed / broken / unchanged | zero-shot wrong → Ramen right / zero-shot right → Ramen wrong / Ramen predicts the zero-shot class |
| adapted encoder | CLIP's image encoder with one image's LayerNorm parameters moved by Ramen's step $\phi_i = \phi_0 - 0.01\,\mathrm{sign}(\hat g_i)$ |
| relevance map | Chefer et al. 2021 gradient-weighted attention, propagated through the 12 blocks: how much each 16×16 patch supports a class score |
| class-agnostic map | maps for two different classes of the same image look alike (correlation ≈ 0.9 here), so the map mostly shows where the encoder looks |
| artifact tokens | a few background patch tokens with very large norm that ViTs use to store global information (Darcet et al. 2023) |
| mass moved | half the L1 distance between two maps normalised to sum 1: the share of relevance that changed place |
| sink error | zero-shot error predicted into one of its corruption's 10 most-predicted classes, true class not among them |""")]

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, os.path.join(HERE, '02_ramen_fixed_broken_heatmaps.ipynb'))
print('wrote 02_ramen_fixed_broken_heatmaps.ipynb')
