"""Write 01_entropy_mix.ipynb (then: jupyter nbconvert --to notebook --execute --inplace 01_entropy_mix.ipynb)."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
README = open(os.path.join(HERE, 'README.md')).read()
prereg = README[README.index('### Math'):README.index('## Files')]

cells = [
    md(r"""# Entropy-weighted mix of the zero-shot and adapted predictions

**Question.** After Ramen's one step, does weighting the zero-shot softmax $p^0$ and the adapted softmax $p^1$ by their
entropies (more weight to the more confident one) beat Ramen's adapted prediction alone?

**Hypothesis (pre-registered).** H1: `ent_mix` beats Ramen by more than the noise floor on ≥ 2 of 6 datasets and is not
below −floor on any. H2: it also beats a constant mix with the same average weight. My prior: null.

**Why this test.** Exact and offline: Ramen's predictions never feed back into its memory, so every rule is a function
of the cached pair $(p^0_i, p^1_i)$. A constant-weight control separates "per-image entropy helps" from "any averaging
helps". A label-tuned threshold gives an upper bound for entropy switching.

| Rule | What it does | Uses true labels? |
|---|---|---|
| `ramen` | $\arg\max p^1$ (must reproduce cached Ramen) | no |
| `ent_mix` | $\arg\max (w^0 p^0 + w^1 p^1)$, $w^k \propto e^{-H(p^k)}$ | no |
| `ent_mix_T` | same with temperature $T$, picked on CIFAR-10-C seed 0 from {0.25, 0.5, 2} | no |
| `min_ent` | the lower-entropy prediction | no |
| `const_mix` | $(1-\bar w)p^0 + \bar w p^1$, $\bar w$ = stream mean of $w^1$ | no |
| oracle threshold | switch to zero-shot when $w^1 < \tau$, $\tau$ tuned with labels | **yes (bound)** |

**Data.** Seed-0 mixed streams, batch 100, 3090 cache: CIFAR-10-C 150,000 · CIFAR-100-C 150,000 · ImageNet-C 5K
75,000 · DomainNet 596,006 · EuroSAT 27,000 · ImageNet-R/A/Sketch 88,389. Configs `cfg/<ds>/Ramen.yaml`.
**Seeds.** Seed 0 screen (a seed changes the stream order); seeds 1–4 only for a rule that passes. None did.
**How produced.** `python run_entropy_mix.py CIFAR10C,CIFAR100C,ImageNetC5K,DomainNet,EuroSAT,ImageNetVariants 0`
(CPU, ~2 min) → `results/<ds>_s0_mix.pkl`.
**What counts.** Gain over Ramen > floor (2 × Ramen range over seeds 0–4): 0.31 / 0.21 / 0.54 / 0.11 / 1.51 / 0.48."""),
    md('## Method: mathematical formulation (copied from the pre-registration in README.md)\n\n' + prereg),
    md('## 1. Setup'),
    code("""import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd
from em_analysis import accuracy_table, verdicts, descriptive, disagreement_auroc, oracle_threshold_bound
from em_plots import plot_gain_vs_floor
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20); pd.set_option('display.precision', 2)"""),
    md('## 2. The data, and how often the step lowers the entropy'), code('descriptive(0)'),
    md('## 3. Sanity check\nThe `ramen` rule reproduces the cached Ramen predictions on 100.00% of images on all six datasets '
       '(asserted in `run_entropy_mix.py`; `logs/run_s0.log`).'),
    md('## 4. Results (domain-averaged accuracy, seed 0)'),
    code('t = accuracy_table(0); t'),
    code("t.sub(t['ramen'], axis=0).drop(columns='ramen')"),
    code('plot_gain_vs_floor(t);'),
    md('Pre-registered verdicts ($T$ chosen on CIFAR-10-C, which is then excluded for `ent_mix_T`):'),
    code('v, T = verdicts(0); print("chosen T =", T); v'),
    md("""## 5. Mechanism: the entropy knows something, but not enough
On images where zero-shot and Ramen disagree and one of them is right, does the weight $w^1$ rank "Ramen right" above
"zero-shot right"? Then the label-tuned upper bound for switching to zero-shot below a threshold on $w^1$."""),
    code('disagreement_auroc(0)'),
    code('oracle_threshold_bound(0)'),
    md("""## 6. Interpretation

- **Null on all six datasets.** No rule moves accuracy by more than the floor. Best: `ent_mix_T0.5` +0.13 on CIFAR-10-C
  (floor 0.31); worst: `ent_mix` −0.37 on EuroSAT (floor 1.51). H1 fails for every rule, so no seeds 1–4.
- **The entropy weight adds nothing over plain averaging.** `const_mix` (same average weight, no per-image information)
  is as good or better on 5 of 6 datasets (e.g. ImageNet-C +0.10 vs +0.01).
- **Why.** The step lowers the entropy on 91–99% of images, so $w^1$ is high almost everywhere (mean 0.60–0.74) and the
  mix follows Ramen on 90–96% of images. Where the two disagree, the weight does carry signal (AUROC 0.60–0.74 for
  "Ramen is the right one"), but Ramen is right in 62–82% of those disagreements. To beat Ramen a rule has to find a
  subset where zero-shot is right more often than not, and the entropy does not isolate one. Even the label-tuned best
  threshold gains only 8–192 images (0.02–0.13 pooled points), below every floor.
- **Fits the earlier dead ends.** "Keep zero-shot when confident" and the zero-shot anchors failed for the same reason:
  harmful and helpful flips look alike in confidence. Here the entropy *after* the step was added too, and it does not
  change that.
- **Caveats.** Seed 0, 3090 cache. Only mixes of the two softmaxes were tested, not entropy-weighted multi-step or
  multi-view ensembles.

**Next.** Entropy-based output weighting is closed. A signal that separates fixes from breaks has to come from outside the
model's own confidence (as with the earlier gates)."""),
    md("""## 7. Glossary

| Term | Meaning |
|---|---|
| $p^0$, $p^1$ | zero-shot softmax; softmax after Ramen's one SignSGD step |
| $H$ | entropy of a softmax; low = confident |
| $w^1$ | weight on $p^1$: $\\sigma((H^0 - H^1)/T)$ |
| `const_mix` | control: the same average weight for every image |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| fixed / broken | zero-shot wrong → right / right → wrong |
| oracle threshold | best switch point chosen with the true labels: an upper bound, not a method |"""),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}),
          os.path.join(HERE, '01_entropy_mix.ipynb'))
print('wrote 01_entropy_mix.ipynb')
