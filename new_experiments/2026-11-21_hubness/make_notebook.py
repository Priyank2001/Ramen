"""
Write 01_hubness.ipynb from the finished outputs (tables/, logs/sanity.log); nothing is re-run.

    ~/miniconda3/envs/RAMEN/bin/python make_notebook.py
    ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_hubness.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# Can a label-free hubness correction fix CLIP's sink classes where prior correction fails?

**Question.** CLIP zero-shot piles predictions onto a few "hub" classes (the sinks: pillow, envelope, tractor, crab).
Prior correction (pc) toward a uniform marginal fails on skewed label marginals (ImageNet-R/A/Sketch), and estimating the
marginal without labels is a dead end. Hubness corrections from retrieval (CSLS, inverted softmax, centring) measure a
class's hubness from the similarity *geometry* (how close the class vector sits to its nearest queries), not from how often
it wins. Does that give a label-free output correction that works?

**Hypothesis (pre-registered, `PREREGISTRATION.md`, 2026-11-21).** Frozen CSLS gains over zero-shot by more than the noise
floor on at least 4 of 6 datasets (mean of seeds 0–4) **and** beats its permuted-hub control by more than the floor on each
dataset it passes. Secondary: the same rule for inverted softmax and centring.

**Why this test.** Fully offline: argmax of cached CLIP features against the class text embeddings, no GPU run. One tuning
set, five held-out datasets, five seeds. The permuted control asks whether *which* classes get shifted matters.

**Methods** (all causal and label-free; reference set = every image of the stream so far, current batch included).

| Method | What it changes | Frozen setting | Uses true labels? |
|---|---|---|---|
| zero-shot | nothing (baseline) | — | no |
| CSLS | subtract β × the class's mean similarity to its κ nearest queries | κ = 100, β = 0.5 | no |
| permuted CSLS (control) | CSLS with the hub scores shuffled across classes | κ = 100, β = 0.5 | no |
| inverted softmax | normalise each class column by its log-sum-exp over the reference queries | τ = 50 | no |
| centring | subtract the running image mean and the mean text vector, renormalise | none | no |
| pc λ = 1, 2 (POST-HOC reference) | divide by the running predicted marginal (uniform target) | m = 0.99 | no |

**Data.** Six datasets (sizes below), CLIP ViT-B/16, the NoAdapt features saved by the cached runs. **Ramen level**: the
same frozen settings on Ramen's adapted features $\tilde z_i$, seed 0 only (the only seed with saved adapted features;
ImageNet-R/A/Sketch has none).

**Seeds.** 0–4 at the zero-shot level. A seed only sets the stream order (per-image features are seed-independent), so it
changes which images sit in the reference set of each batch, not the features.

**How the results were produced.** `python sanity.py`, `python experiment.py tune` (ImageNet-C seed 0),
`python experiment.py zero-shot` (6 datasets × seeds 0–4), `python experiment.py ramen` (seed 0), `python posthoc.py`
(pc references and diagnostics) → `tables/`. **This notebook reads only `tables/` and `logs/sanity.log`.**

**What counts as a result.** Mean gain > noise floor (2 × Ramen's range over seeds 0–4, reused for zero-shot):
ImageNet-C 0.53, DomainNet 0.11, ImageNet-R/A/Sketch 0.48, CIFAR-10-C 0.31, CIFAR-100-C 0.21, EuroSAT 1.51.
ImageNet-C is the tuning set: its CSLS / inverted-softmax numbers are in-sample (marked *).

**How to read this notebook.** 1 Setup · 2 Data · 3 Sanity · 4 Tuning · 5 Hubness before / after · 6 Zero-shot level,
5 seeds (the claim) · 7 Ramen level · 8 Verdicts · 9 Interpretation · 10 Glossary.
"""

METHOD = r"""## Method

**Notation.** $z_i$ = L2-normalised CLIP image feature of query $i$ (zero-shot level: the saved NoAdapt feature; Ramen
level: Ramen's adapted feature $\tilde z_i$). $w_c$ = normalised text embedding of class $c \in \{1,\dots,C\}$,
$\cos_{ic} = z_i^\top w_c$. Batches $t$ of 100 in the seed's stream order; $\mathcal R_t$ = all images up to and including
batch $t$. Prediction $\hat y_i = \arg\max_c s_{ic}$.

**Baseline (zero-shot).** $s_{ic} = \cos_{ic}$ (Ramen's logits are $100\cos_{ic}$; the scale does not change the argmax).

**CSLS.** Hub score of class $c$ = mean similarity of its $\kappa$ nearest queries in the reference set:
$$h_c^{(t)} = \frac{1}{\kappa} \sum_{j \in \operatorname{top}_\kappa(\cos_{\cdot c};\ \mathcal R_t)} \cos_{jc}, \qquad
s_{ic} = \cos_{ic} - \beta\, h_c^{(t)}.$$
$\kappa = \beta = 0$ is the baseline exactly.

**Permuted CSLS (control).** $s_{ic} = \cos_{ic} - \beta\, h_{\pi(c)}^{(t)}$ with a fixed random permutation $\pi$ of the classes.

**Inverted softmax.** $$s_{ic} = \tau \cos_{ic} - \log \sum_{j \in \mathcal R_t} e^{\tau \cos_{jc}}.$$

**Centring.** With $\bar z_t$ = mean of $z_j$ over $\mathcal R_t$ and $\bar w$ = mean of the $w_c$:
$$\hat z_i = \frac{z_i - \bar z_t}{\lVert z_i - \bar z_t \rVert}, \quad \hat w_c = \frac{w_c - \bar w}{\lVert w_c - \bar w \rVert}, \quad
s_{ic} = \hat z_i^\top \hat w_c.$$

**pc (post-hoc reference, the project's prior correction).** $p_i = \operatorname{softmax}(100 \cos_{i\cdot})$, running marginal
$\pi^{(t)} = m\, \pi^{(t-1)} + (1 - m)\, \bar p_t$ ($\bar p_t$ = batch mean, $\pi^{(0)}$ uniform, $m = 0.99$),
$$s_{ic} = \log p_{ic} - \lambda \log \frac{\max(\pi^{(t)}_c,\ 0.01/C)}{1/C}.$$

**Diagnostics (use labels; describe, never consumed).** Hub classes $\mathcal H$ = the $\max(1, \lfloor C/100 \rfloor)$ classes
most predicted by zero-shot. Share of predictions in $\mathcal H$ vs their true share; skew of the predicted-class counts;
TV distance of the predicted marginal to the true one; Spearman $\rho$ between $h_c$ and the predicted / true class counts.

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $\kappa$ | neighbours for the hub score | `hubness.Csls(kappa)` | 100 (capped by the batch size) |
| $\beta$ | CSLS strength | `hubness.Csls(beta)` | 0.5 |
| $\pi$ | class permutation (control) | `hubness.PermutedCsls` | fixed per run |
| $\tau$ | inverted-softmax temperature | `hubness.InvertedSoftmax(tau)` | 50 |
| $\mathcal R_t$ | reference set | `data.StreamData.batches` | stream so far incl. batch $t$ |
| $\lambda$, $m$ | pc strength, momentum | `stack.prior_correct` (read-only) | 1 or 2, 0.99 |
"""

CELLS = [
    md(HEADER),
    md(METHOD),
    md('## 1. Setup'),
    code("""import os, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # analysis only: reads tables/ and logs/
warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from report import HubnessReport, FLOOR

pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 60)
r = HubnessReport()
print('frozen settings:', r.frozen)"""),
    md('## 2. The data the code ran on\n\nAccuracy is domain-averaged (corruptions / DomainNet domains / R, A, Sketch). '
       'Ramen accuracy is the replay of the saved adapted features (seed 0).'),
    code('display(r.data_table())'),
    md("""## 3. Sanity check

Two checks (`sanity.py`, `logs/sanity.log`): (i) argmax of the saved features against the text embeddings reproduces the
cached predictions, and every row that differs is an fp16 rounding tie (top-2 logit gap below 0.05; the pre-registration
addendum lowered the bar from 99.9% agreement to this, before any result); (ii) CSLS with β = 0 equals zero-shot exactly.
All gains below are computed against the *replayed* zero-shot / Ramen predictions (same arithmetic)."""),
    code("""s = r.sanity()
display(s)
assert (s['largest top-2 logit gap where they differ'] < 0.05).all() and (s['CSLS(β=0) == zero-shot %'] == 100).all()
print(f'{len(s)} of {len(s)} checks pass: every disagreement is an fp16 tie; CSLS(β=0) == zero-shot on 100.00%')"""),
    md("""## 4. Tuning (ImageNet-C seed 0 only, zero-shot 27.27%)

Grid fixed in advance; the best setting per family is frozen and never re-tuned. Both winners sit at or near a grid edge:
CSLS's best is the largest κ (capped at the batch size 100) with the smallest β, so a milder β was not explored."""),
    code("""display(r.tuning().style.format({'acc %': '{:.2f}', 'gain (pts)': '{:+.2f}'}))
r.plot_tuning(); plt.show()"""),
    md("""## 5. Hubness before and after (seed 0, zero-shot level)

Is the premise true? The 1% most-predicted zero-shot classes should get far more predictions than their true share, and
each correction should shrink that. Labels are used here only to describe."""),
    code("""r.plot_hub_share(); plt.show()
display(r.profile())"""),
    md("""Does CSLS's hub score track how often a class is **predicted** (what a sink is) rather than how often it **occurs**?
Spearman ρ over classes (true counts use labels, for description only; CIFAR-C classes are exactly balanced, so ρ with the
true count is undefined)."""),
    code('display(r.hub_vs_frequency())'),
    md("""## 6. Zero-shot level, seeds 0–4: the pre-registered claim

Cell = mean gain over zero-shot ± std over seeds (seeds with a positive gain); ✔ = mean above the floor; * = in-sample
(the tuning set). pc columns are post-hoc references, not part of the claim."""),
    code('display(r.zero_shot_summary())'),
    code('r.plot_zero_shot(); plt.show()'),
    md('Seed 0 in images: fixed / broken vs zero-shot and how many predictions each method changes at all.'),
    code("display(r.seed0_flips())"),
    md("""## 7. Ramen level (seed 0 only; informational, no claim)

The same frozen settings applied to Ramen's adapted logits $100\\,\\tilde z_i^\\top W$, hub scores from the $\\tilde z$ of the
stream so far. Gain is over the replayed Ramen; fixed / broken are counted against Ramen."""),
    code("""display(r.ramen_level())
r.plot_ramen_level(); plt.show()"""),
    md("""## 8. Pre-registered verdicts

| Claim | Rule | Result | Verdict |
|---|---|---|---|
| Primary (CSLS) | > floor on ≥ 4 of 6 **and** > permuted control by > floor where it passes | 2 / 6 (ImageNet-C in-sample +0.54, EuroSAT +10.82); beats control there (+2.13, +18.07) | **FAIL** |
| Secondary (inverted softmax) | same rule | 3 / 6 (CIFAR-10-C, CIFAR-100-C, EuroSAT); ImageNet-C +0.49, 0.04 under its floor | FAIL |
| Secondary (centring) | same rule | 4 / 6 (R/A/Sketch, CIFAR-10-C, CIFAR-100-C, EuroSAT), 5/5 seeds positive there | passes as written; loses on ImageNet-C (−1.29) and DomainNet (−0.28) |
| Sanity | disagreements are fp16 ties; CSLS(β=0) == zero-shot | all checks | PASS |
"""),
    md("""## 9. Interpretation

- **Hubness is real, and the geometry sees it.** The 1% most-predicted zero-shot classes take 12.6% / 11.8% / 26.4% of
  predictions on ImageNet-C / DomainNet / EuroSAT against a true share of 0.98% / 0.93% / 9.26%. CSLS's hub score follows how
  often a class is predicted (ρ 0.34 / 0.21 / 0.71), not how often it occurs (0.11 / −0.00 / −0.10), as the premise needs.
- **Removing hubs is not the same as fixing errors.** Inverted softmax cuts the ImageNet-C hub share from 12.6% to 2.0% yet gains
  only +0.49 (2,863 fixed vs 2,490 broken of 75,000, seed 0); on DomainNet it changes 157,540 of 596,006 predictions (26.4%) for a
  net −0.69. Predictions moved off the hubs land on other wrong classes about as often as on the right one: the
  "de-sinking without fixing sink errors" pattern seen earlier for Ramen itself.
- **Same split as pc.** Every method gains on the balanced 10/100-class sets (CIFAR-C, EuroSAT) and loses or ties on the large or
  non-uniform ones. pc λ=1 beats every hubness correction on ImageNet-C (+0.92) and DomainNet (+0.61), so hubness correction is not
  a better pc there.
- **Where it differs.** Centring is the only method that gains on ImageNet-R/A/Sketch (+0.65 vs pc −2.62), because it uses no label
  marginal at all, but it loses on ImageNet-C and DomainNet, so it is not general. At the Ramen level on EuroSAT, inverted
  softmax (+7.64), centring (+5.72) and CSLS (+4.77) are well above pc (+1.87 / +2.49): seed 0 only, a balanced 10-class set, a
  lead rather than a result.
- **Controls.** Permuted CSLS hurts everywhere (−1.6 to −7.3 at the zero-shot level), so *which* classes are shifted matters; beating
  it is a low bar.
- **Not shown.** A milder CSLS (β < 0.5, grid edge); stacking with T3 / kNN; Ramen-level seeds 1–4 (adapted features saved for seed 0
  only); any effect on Ramen's filing (the zero-shot prediction that picks the queue), which would need a GPU run.
- **Next step.** Only the EuroSAT Ramen-level lead is worth one follow-up: Ramen re-runs on seeds 1–4 that save adapted features,
  then the frozen settings unchanged.
"""),
    md("""## 10. Glossary

| Term | Meaning |
|---|---|
| hub / sink class | a class that wins far more zero-shot predictions than its true frequency (e.g. pillow, envelope) |
| hubness | the tendency of a few class vectors to be the nearest neighbour of many queries in high dimensions |
| CSLS | cross-domain similarity local scaling: penalise each class by its mean similarity to its nearest queries |
| inverted softmax | normalise each class's similarity over the queries (column-wise) before taking the argmax |
| centring | subtract the mean image feature and mean text vector before the cosine |
| permuted control | the same correction with the per-class penalties shuffled across classes |
| pc (prior correction) | divide the predicted probabilities by a running predicted marginal (uniform target), strength λ |
| reference set $\\mathcal R_t$ | the images seen so far, current batch included; makes every method causal |
| zero-shot level / Ramen level | correction applied to CLIP's frozen features / to Ramen's adapted features |
| fixed / broken | images the correction turns right / wrong relative to the baseline it is applied to |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| in-sample | evaluated on the data the setting was tuned on (ImageNet-C) |
| fp16 tie | two classes whose logits are equal up to half-precision rounding, so argmax can flip |
"""),
]

nb = nbf.v4.new_notebook(cells=CELLS)
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.write(nb, '01_hubness.ipynb')
print('wrote 01_hubness.ipynb')
