"""
Write 01_masked_nss.ipynb from the finished screen outputs (tables/, results/, logs/); nothing is re-run.

    ~/miniconda3/envs/RAMEN/bin/python make_notebook.py
    CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_masked_nss.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# Does computing the NIQE vector over part of the image make it a cleaner corruption descriptor?

**Question.** The whitened NIQE vector (natural-scene statistics, 36 numbers per image) used as an extra selection
distance in Ramen adds +0.26 ± 0.04 alone and +0.25 ± 0.05 on top of T3 on ImageNet-C, but nothing on ImageNet-R/A/Sketch:
it identifies the *corruption*, not quality. Part of its remaining error is plausibly image content (a textured object looks
like noise, a smooth one like blur). Does computing its statistics over only the object, or only the background, give a
cleaner corruption descriptor?

**Hypothesis (pre-registered, `PREREGISTRATION.md`, before any extraction).** Some masked variant $X$ beats the full-image
vector on the replayed top-8 same-corruption share by more than 1.0 point **and** beats its matched random-position control
by more than 1.0 point, both larger than 2 × the 3-group replay range, **and** has less content leakage (S1) than the full
vector. Any pass → stage 2 (GPU runs, seeds 0–4). No pass → stop.

**Why this test.** A no-model offline screen of the descriptor itself, before any GPU run. The controls keep exactly the
same number of pixels at a random position, so "less content" cannot be confused with "fewer pixels, noisier fits".

**Variants** (keep-masks on CLIP's 224 × 224 view; kept share of NIQE's 192 × 192 crop).

| Variant | Mask | Kept | Role | Uses true labels? |
|---|---|---|---|---|
| `full` | everything | 100% | baseline (= cached NIQE vector) | no |
| `centre96` / `centre136` | central box | 25% / 50% | object (ImageNet centring prior) | no |
| `ring96` / `ring136` | complement of that box | 75% / 50% | background | no |
| `randbox96` / `randbox136` | same-size box, random position per image | 25% / 50% | control for centre | no |
| `randring96` / `randring136` | complement of a random box | 75% / 50% | control for ring | no |

**Data.** ImageNet-C 5K (15 corruptions × 5,000 = 75,000 images, severity 5), seed-0 stream. No model is run;
S3 replays Ramen's exact queues from the cached zero-shot predictions.

**Seeds.** Seed 0 only (the stream order fixes S3's queue snapshots). Stage 2 (seeds 0–4) was not run.

**How the results were produced.** `python test_masked_iqa.py` (all-ones mask == `iqa.NIQE.features`, max |diff| 0;
controls keep equal pixel counts), `python extract.py` → `results/ImageNetC5K_masked_niqe.npz` (9 × 75,000 × 36),
`python screen.py` → `tables/screen_*.csv`. **This notebook reads only those files.**

**What counts as a result.** The screen rule above. S3's share is a *correlate* of accuracy (NIQE adds +3.5 share points on
top of T3 and keeps its full accuracy gain), so it only gates stage 2.

**How to read this notebook.** 1 Setup · 2 Data and masks · 3 Sanity · 4 S1/S2 nearest neighbours · 5 S3 replay and the
screen · 6 Is a masked vector the same signal? · 7 Interpretation · 8 Glossary.
"""

METHOD = r"""## Method

**Baseline vector** (`src/models/iqa.py`). Gray image, MSCN coefficients $s_p = (I_p - \mu_p)/(\sigma_p + 1)$ with $7 \times 7$
Gaussian-weighted local mean $\mu$ and std $\sigma$. For each of the 4 blocks $b$ of 96 px ($2 \times 2$ on the top-left
$192 \times 192$ of the view) and each of 2 scales, $\phi_b \in \mathbb{R}^{18}$: GGD shape and variance of $s$ (2), and AGGD
shape, mean, left and right variance of the 4 shifted products $s_p s_{p-\delta}$ (16). Then
$$v = \tfrac{1}{4} \sum_b \big[\phi_b^{(1)};\ \phi_b^{(2)}\big] \in \mathbb{R}^{36}.$$

**How the vector is used in Ramen (RamenNSS, unchanged here).** Within each class queue, the retrieved entry is the one that
minimises
$$s_{ij} = d_{ij} + \lambda\, \frac{\lVert A_t (v_i - v_j) \rVert_2}{\sqrt{36}},$$
$d_{ij}$ = CLIP feature distance, $A_t$ = PCA whitening (causal in Ramen; whole-stream in this screen), $\lambda = 0.1$ in
the cached runs.

**Masked variant.** Keep-mask $m \in \{0,1\}^{224 \times 224}$. MSCN $s$ is still computed on the whole image (no fill, no blur).
Every sample moment in the fits runs over kept pixels only; for block $b$ with kept set $\Omega_b = \{p \in b : m_p = 1\}$, e.g.
$$\hat\rho_b = \frac{\big(\tfrac{1}{|\Omega_b|}\sum_{p\in\Omega_b}|s_p|\big)^2}{\tfrac{1}{|\Omega_b|}\sum_{p\in\Omega_b}s_p^2},$$
and for a shifted product the kept set is $\{p : m_p = m_{p-\delta} = 1\}$. A block with fewer than 10% of its pixels kept
(at either scale) is dropped from the block mean. $m \equiv 1$ is the baseline exactly.

**Controls.** $m$ = a box of the same side (or its complement) at a uniformly random even position inside the crop, drawn
independently per image, so $\sum_p m_p$ matches the real mask exactly.

**Screen quantities.**
- S1 (content leakage): among the 10 nearest neighbours of each image in the whitened vector (all 75,000 images, self excluded),
  the share that are the same photo under a different corruption. Lower = cleaner.
- S2: share of those neighbours with the same corruption (chance 1/15 = 6.7%). Higher = better.
- S3: replay Ramen's queues (topk 1, β 0) at 180 snapshot batches, select each queue's entry by $s_{ij}$ above, and measure the
  weight share of the top-8 retrieved entries that share the query's corruption. 3 interleaved groups of 60 batches give the noise.

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $m$ | keep-mask | `masked_iqa.PixelMask` subclasses | see variants |
| $\Omega_b$ | kept pixels of block $b$ | `block_features_masked` | min 10% kept (`MIN_KEPT_FRAC`) |
| $v$ | NIQE vector (36) | `MaskedNIQEFeatures` | — |
| $A_t$ | whitening | `nss_active_set.normalise(..., 'white')` (read-only) | whole stream |
| $\lambda$ | descriptor weight | `simulate_selection` | {0.03, 0.1, 0.3}; full also 0 |
"""

CELLS = [
    md(HEADER),
    md(METHOD),
    md('## 1. Setup'),
    code("""import os, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # analysis only: reads tables/ and results/
warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from report import MaskedNSSReport

pd.set_option('display.width', 220)
r = MaskedNSSReport()"""),
    md('## 2. The data the code ran on, and the masks'),
    code("""t, env = r.data_table()
display(t)
print('corruptions:', ', '.join(map(str, env)))
display(r.variants())"""),
    md('A vector is NaN when every block falls below 10% kept pixels; NaN dimensions are filled with the column median '
       'before whitening (`normalise`). At most 16 of 75,000 images (0.02%) are affected.'),
    code('r.plot_masks(); plt.show()'),
    md("""## 3. Sanity check

`test_masked_iqa.py` (run before extraction): the all-ones mask reproduces `iqa.NIQE.features` exactly and each control keeps
exactly its real mask's pixel count. `extract.py` then checked the saved `full` vectors against the shared cache of the NIQE
vector that the earlier experiments used (parsed from `logs/extract.log` below), so every `full` row is the cached baseline."""),
    code("""import re
log = open('logs/extract.log', errors='ignore').read().replace('\\r', '\\n')
line = [l for l in log.splitlines() if 'max |diff|' in l]
print(line[-1] if line else 'check line not found in logs/extract.log')
assert line and float(re.search(r'max \\|diff\\| ([\\d.e+-]+)', line[-1])[1]) == 0
print('S3 at lambda = 0 (CLIP distance only):', r.replay().loc[('full', 0.0), 'share %'],
      '% (Ramen reference 43.6 in the pre-registration)')"""),
    md("""## 4. S1 / S2: 10 nearest neighbours in the whitened vector

Content leakage (S1) is already tiny for the full image: 0.44% of neighbours, 3,321 of 750,000, are the same photo under
another corruption. That is the ceiling on what removing content can gain."""),
    code("""display(r.knn())
r.plot_knn(); plt.show()"""),
    md("""## 5. S3 replay and the screen

Mean over the 3 groups of the top-8 same-corruption share; "group range" = max − min over the groups."""),
    code("""display(r.replay())
r.plot_replay(); plt.show()"""),
    md('The pre-registered screen at each variant\'s best λ (pass = all four conditions):'),
    code("""v = r.verdict()
display(v)
print(f"{int(v['PASSES'].sum())} of {len(v)} variants pass -> stage 2 {'runs' if v['PASSES'].any() else 'is not run'}")"""),
    md("""## 6. Is a masked vector the same signal with more noise? (descriptive, added in this notebook)

Not part of the pre-registration; computed here from the saved vectors (no labels, no model). Per dimension, the Pearson
correlation between a variant's vector and the full-image vector over all 75,000 images. If masking only adds fitting noise,
the correlation should depend on how many pixels are kept and be the same for a real mask and its random-position control."""),
    code('display(r.agreement_with_full())'),
    md("""## 7. Interpretation

- **Verdict: null. The screen failed (0 of 4 variants pass), so stage 2 was not run.** The best variant, `centre136` at λ = 0.3,
  is +0.48 points over the full image on the replay share, against a 1.57-point noise bar and the 1.0-point margin.
- **The leakage the idea targets is not there to remove.** With the full image only 0.44% of nearest neighbours (3,321 of 750,000)
  are the same photo under another corruption, about 1 in 230.
- **Removing pixels removes signal, whichever pixels they are.** Same-corruption neighbours fall from 80.65% to 79.2 / 77.9 / 76.0 /
  73.5% as the kept share drops to 75 / 50 / 50 / 25%, and the random-position controls fall the same way (78.9 / 77.5 / 76.4 /
  71.9%). In the replay, background-only is 0.83 and 2.05 points *below* the full image; object-only is within noise of it.
  Section 6 says the same from the vectors: a masked vector correlates with the full one by the kept pixel count (median r 0.95 at
  25%, 0.98–0.99 at 50%, 0.996 at 75%), with real masks and controls equal to within 0.003.
- **One caveat on S1.** The controls show *lower* leakage than the real masks (e.g. 0.16% vs 0.39% at 25%). A likely reason, not
  tested: a control mask is drawn per image, so the same photo under two corruptions is measured on different pixels, while a
  fixed centre box sees the same pixels every time. This makes the S1 condition easy for the real masks to fail against controls
  and does not change the verdict, which fails on S3.
- **Not shown.** A real object mask (e.g. CLIP patch–text similarity) was planned only if the geometric masks showed something;
  they did not, and the leakage ceiling argues against it. No accuracy effect was measured (no GPU run); the NIQE vector's failure
  to generalise to R/A/Sketch is untouched.
- **Next step.** None on this line: the NIQE vector on ImageNet-C stays as it was (+0.25 over T3, corruption-specific).
"""),
    md("""## 8. Glossary

| Term | Meaning |
|---|---|
| NIQE vector | 36 natural-scene statistics (GGD/AGGD fits to MSCN coefficients) averaged over 4 blocks, 2 scales |
| MSCN | mean-subtracted, contrast-normalised luminance: each pixel minus its local mean, divided by its local std |
| (A)GGD | (asymmetric) generalised Gaussian distribution, fitted by moment matching |
| keep-mask | which pixels the fits may use; MSCN itself is computed on the whole image |
| object / background | central box / its complement, by ImageNet's centring prior (no detector, no labels) |
| random-position control | same pixel count, box at a random position per image |
| content leakage (S1) | nearest neighbours that are the same photo under a different corruption |
| whitening | PCA rotation and per-axis scaling so every direction of the vector has unit variance |
| S3 replay | re-running Ramen's queue contents offline and measuring what a selection rule would retrieve |
| top-8 same-corruption share | weight share of the 8 highest-weight retrieved entries that share the query's corruption |
| group range | max − min over the 3 interleaved groups of replayed batches; the screen's noise estimate |
| T3 | RamenActive's zero-shot-probability active set with temperature 3 (`active_set: prob, temperature: 3.0`), which the NIQE vector was stacked on |
| stage 2 | the GPU runs (seeds 0–4) that would have followed a passing screen |
"""),
]

nb = nbf.v4.new_notebook(cells=CELLS)
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.write(nb, '01_masked_nss.ipynb')
print('wrote 01_masked_nss.ipynb')
