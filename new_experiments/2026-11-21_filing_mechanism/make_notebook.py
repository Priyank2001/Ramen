"""
Write 01_filing_mechanism.ipynb from the finished E1/E2/E3 outputs (tables/, results/, logs/); nothing is re-run.

    ~/miniconda3/envs/RAMEN/bin/python make_notebook.py
    ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_filing_mechanism.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# Why does filing Ramen's cache by the true label hurt? (E1, E2, E3)

**Question.** Ramen keeps one queue per class and files each test image under CLIP's zero-shot prediction. An ORACLE
that files each image under its **true** label gives a purer memory, yet lowers accuracy (seed 0: DomainNet −1.50,
ImageNet-C −0.71, EuroSAT −6.50 points). Why?

**Hypothesis ("containment").** Under zero-shot filing, all images that CLIP confuses the same way (same wrong zero-shot
class) land in one queue, and that queue is one of $|C_i|$ equally weighted queues. True-label filing spreads them over
many queues, so a wrong query's update now averages many entries whose entropy gradient re-sharpens its own wrong class.
Pre-registered test (E2, `PREREGISTRATION.md`): under true-label filing, hiding the entries that share the query's
zero-shot class recovers at least half of the oracle's DomainNet loss ($A \ge$ Ramen − 0.75) and beats hiding the same
number of random entries by more than the floor ($A - B > 0.11$).

**Why this test.** A matched-count random hide (B) separates "removing these entries" from "removing any entries".
E1 is a CPU replay of cached runs (no GPU); E2/E3 are full GPU runs of a subclass of `RamenTrueLabel`.

**The three parts.**

| Part | What it asks | How | Uses true labels? |
|---|---|---|---|
| E1 | With true-label *values* (CE toward $y_j$), where do right and wrong pulls come from? | replay of `labeloracle_zs_ce` / `labeloracle_true_ce`, DomainNet s0, 6,000 sampled queries | yes (oracle values) |
| E2 | Does hiding same-zero-shot-class entries give back the oracle's loss? | runs A–D below, 3 datasets | A, B, C yes |
| E3 | Does hiding the query's top-$m$ zero-shot classes close the quickdraw gap that A left? | $m = 3, 10$ + matched random | yes |

**E2 runs** (`RamenHideConfusion`, `local_methods.py`).

| Run | Filing | Hidden from query $i$ | Applied to | Uses true labels? |
|---|---|---|---|---|
| Ramen (cached) | zero-shot | nothing | — | no |
| oracle (cached) | true label | nothing | — | yes (filing) |
| **A** `hide_samezs_wrong_true` | true label | entries with the same zero-shot class (own entry kept) | zs-wrong queries | yes (filing, gate) |
| **B** `hide_random_wrong_true` | true label | same number of random entries | zs-wrong queries | yes (filing, gate) |
| C `hide_samezs_all_true` | true label | same zero-shot class | all queries | yes (filing) |
| D `hide_samezs_all_zs` | zero-shot | same zero-shot class | all queries | **no** (the label-free version) |

**E3 runs.** As A, but hide entries whose zero-shot class is in the query's top-$m$ zero-shot classes ($m$ = 3, 10;
`hide_top{m}_wrong_true`), each against a matched-count random hide (`hide_rand{m}_wrong_true`). EuroSAT skipped
(10 classes: top-10 is everything).

**Data.** DomainNet (6 domains, 596,006 images, 345 classes), ImageNet-C 5K (15 corruptions × 5,000 = 75,000,
1,000 classes), EuroSAT (27,000, 10 classes). CLIP ViT-B/16, each dataset's `cfg/<dataset>/Ramen.yaml`, batch 100.

**Seeds.** Seed 0 only (a seed sets the stream order). Everything here is a seed-0 screen.

**How the runs were produced.** `run_e2.py smoke <dataset>` (sanity), then `run_e2.py run <dataset>:<variant> ...`
on 3 GPUs (`logs/gpu*.log`, `logs/e3_gpu*.log`); `analysis_e2.py` / `analysis_e3.py` wrote `tables/`;
`label_value_pull.py DomainNet 0 --per-domain 1000` wrote `results/DomainNet_s0_label_value_pull.pkl`.
Cached run files: `new_experiments/results/` (HDD). **This notebook reads only `tables/`, `results/` and `logs/`.**

**What counts as a result.** Differences larger than the noise floor (2 × Ramen's range over seeds 0–4): DomainNet
0.11, ImageNet-C 0.53, EuroSAT 1.51 points. Accuracy is domain-averaged; image counts are pooled over the stream.

**How to read this notebook.** 1 Setup · 2 Data · 3 Sanity · 4 E1 pull replay · 5 E2 results · 6 E2 per domain and
mechanism · 7 E3 · 8 Pre-registered verdicts · 9 Interpretation · 10 Glossary.
"""

METHOD = r"""## Method

**Notation.** Batch $t$ holds $x_1,\dots,x_B$ ($B = 100$). $\theta_0$ = the affine weights and biases of every LayerNorm
of the CLIP image encoder; each sample gets its own copy $\theta_i$. $w_c$ = normalised text embedding of class
$c \in \{1,\dots,C\}$. $y_i$ = true label (**ORACLE**: any term containing $y$ uses ground truth).

$$z_i = \frac{f_{\theta_0}(x_i)}{\lVert f_{\theta_0}(x_i) \rVert_2}, \quad
p_i = \operatorname{softmax}\big(100\, z_i^\top W\big), \quad
\hat y_i = \arg\max_c p_{ic}, \quad
H_i = -\sum_c p_{ic} \log p_{ic}, \quad
g_i = \nabla_{\theta} H_i \big|_{\theta_0}$$

**Baseline (Ramen).**
1. Write $(z_i, g_i, H_i, \pi_i)$ into queue $\mathcal{M}_{\phi(i)}$ with filing $\phi(i) = \hat y_i$ (the zero-shot class);
   a full queue (capacity $K$) drops its oldest entry.
2. Retrieve $\mathcal{N}_k^c(z_i)$ = the $k$ entries of $\mathcal{M}_c$ nearest to $z_i$, $d_{ij} = \lVert z_i - z_j\rVert_2$.
3. $\hat g_i = \frac{1}{|C_i|} \sum_{c \in C_i} \sum_{j \in \mathcal{N}_k^c(z_i)} e^{-H_j}\, e^{-\beta d_{ij}}\, g_j$,
   $C_i = \{c : \mathcal{M}_c \neq \emptyset\}$.
4. $\theta_i = \theta_0 - \eta \operatorname{sign}(\hat g_i)$; predict with $\theta_i$, then reset to $\theta_0$.

**True-label oracle.** Filing $\phi(i) = y_i$ (ORACLE). Everything else unchanged; values are still entropy gradients
$g_j$, which push toward each entry's own zero-shot class $\hat y_j$.

**E2 / E3: hidden set.** Each entry keeps its zero-shot class $\hat y_j$ as a tag. For query $i$, a hidden set $S_i$ is
removed before the per-queue top-$k$:
$$\mathcal{N}_k^c(z_i) = \text{the } k \text{ nearest entries of } \mathcal{M}_c \setminus S_i, \qquad
C_i = \{c : \mathcal{M}_c \setminus S_i \neq \emptyset\}$$
- **A** (ORACLE gate): $S_i = \{\, j \neq i : \hat y_j = \hat y_i \,\}$ if $\hat y_i \neq y_i$, else $\emptyset$.
- **B** (control): $S_i$ = $|S_i^{A}|$ entries drawn uniformly at random from $\{j \neq i\}$ on the same queries.
- **C**: $S_i = \{\, j \neq i : \hat y_j = \hat y_i \,\}$ for every query (filing is still ORACLE).
- **D** (label-free): as C, but with Ramen's zero-shot filing $\phi(i) = \hat y_i$.
- **E3 top-$m$** (ORACLE gate): $S_i = \{\, j \neq i : \hat y_j \in \mathrm{top}_m(p_i) \,\}$ if $\hat y_i \neq y_i$;
  $m = 1$ is A exactly. Its control hides the same number of random entries.

The removed weight is not redistributed; $\hat g_i$ is the same formula over the visible entries.

**E1: label-value pull (replay, ORACLE values).** In the runs `labeloracle_*_ce`, an entry $j$ from an earlier batch holds
the CE gradient toward its true label $y_j$; an entry from the query's own batch (including the query) still holds $g_j$.
So entry $j$ pushes toward $\delta_j = y_j$ (earlier batch) or $\hat y_j$ (same batch). With
$a_{ij} = e^{-H_j} e^{-\beta d_{ij}} / |C_i|$ for retrieved $j$:
$$P^{\text{true}}_i = \sum_j a_{ij}\, \mathbb{1}[\delta_j = y_i], \qquad
P^{\text{wrong}}_i = \sum_j a_{ij}\, \mathbb{1}[\delta_j = \hat y_i] \quad (\hat y_i \neq y_i), \qquad
\text{net}_i = P^{\text{true}}_i - P^{\text{wrong}}_i,$$
each split by the queue $j$ came from (the query's zero-shot-class queue, its true-class queue, the rest).

| Symbol | Meaning | Code | Config key | DomainNet / ImageNet-C / EuroSAT |
|---|---|---|---|---|
| $\phi(i)$ | filing class | `RamenTrueLabel` | `filing` | `zero_shot` or `true_label` |
| $S_i$ | hidden set | `RamenHideConfusion.retrieve` | `hide` | `none` / `same_zs` / `random` |
| gate | which queries hide | `RamenHideConfusion` | `hide_on` | `all` / `zs_wrong` (ORACLE) |
| $m$ | top-$m$ zero-shot classes | `RamenHideConfusion` | `hide_top_m` | 1 (E2), 3, 10 (E3) |
| $K$ | queue capacity | `PriorityCache.max_capacity` | `max_capacity` | per `cfg/<dataset>/Ramen.yaml` |
| $k$, $\beta$, $\eta$ | neighbours, distance temperature, step | `Ramen` | `topk`, `beta`, `lr` | per dataset config |
| $P^{\text{true}}, P^{\text{wrong}}$ | weight shares | `LabelValuePull.measure` | — | E1 only |
"""

CELLS = [
    md(HEADER),
    md(METHOD),
    md('## 1. Setup'),
    code("""import os, warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''          # analysis only: reads tables/, results/, logs/
warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from report import FilingReport, FLOOR

pd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 80)
r = FilingReport()"""),
    md('## 2. The data the code ran on\n\nSeed-0 stream, zero-shot (CLIP) right and wrong. "zs-wrong" queries are the ones '
       'the ORACLE gate of A, B and E3 acts on; every per-query number below is out of these counts.'),
    code('display(r.data_table())'),
    md('## 3. Sanity check\n\nWith nothing hidden, `RamenHideConfusion` must reproduce its parent exactly: true filing == '
       '`RamenTrueLabel`, zero-shot filing == Ramen, 100% of predictions on a smoke subset (parsed from `logs/smoke_*.log`).'),
    code("""s = r.smoke_checks()
display(s)
assert len(s) and s['pass'].all(), 'a smoke check failed: the comparisons below would measure a bug'
print(f'{len(s)} of {len(s)} smoke checks identical (100.00%)')"""),
    md("""## 4. E1: with true-label values, where do the right and wrong pulls come from? (DomainNet seed 0)

Replay of the two label-value runs (ORACLE values; zero-shot filing `labeloracle_zs_ce` 58.50 vs true-label filing
`labeloracle_true_ce` 56.54, i.e. −1.96 for true-label filing). Mean weight share (%) on the **zero-shot-wrong** sampled
queries. Pre-registered in the docstring of `label_value_pull.py`: L1 "lookup" (true-class pull from the zs-class queue is
larger under zero-shot filing), L2 "wrong pull" (wrong pull is larger under true filing), L3 (net pull is lower under true
filing and predicts correctness)."""),
    code("""n, n_w = r.e1_counts()
print(f'{n:,} sampled queries (1,000 per domain), {n_w:,} zero-shot wrong ({n_w / n:.1%})')
t = r.e1_pull_table()
display(t.map(lambda v: f'{v:.2f}' if isinstance(v, float) else v))"""),
    md('Does the net pull predict the outcome? Zero-shot-wrong queries under zero-shot filing, split into fifths of net pull; '
       '"correct" = the label-value run gets the image right.'),
    code('display(r.e1_net_quintiles())'),
    md("""## 5. E2 results: hide same-zero-shot-class entries vs random

Accuracy domain-averaged; "vs Ramen (images)" and "correct images" are pooled over the stream.
"oracle loss recovered" = (run − oracle) / (Ramen − oracle)."""),
    code("""t2 = r.e2_table()
display(t2.style.format({'acc %': '{:.2f}', 'vs Ramen (pts)': '{:+.2f}', 'vs Ramen (images)': '{:+,}',
                         'oracle loss recovered %': '{:.0f}', 'floor': '{:.2f}'}))
print('Causal contrast A − B (paired; 95% CI from a cluster bootstrap over images, '
      'one cluster per base photo on ImageNet-C, active_seeds.cluster_bootstrap):')
display(r.e2_contrast())"""),
    code('r.plot_e2_gap(); plt.show()'),
    md("""## 6. E2 mechanism: what changes on zero-shot-wrong vs zero-shot-right queries

A, B and the oracle share the same cache contents and differ only in retrieval on zs-wrong queries, so on zs-right
queries they are identical by construction. C and D hide on **all** queries, so they also change the zs-right ones.
"keep the zs prediction" = the adapted prediction is still CLIP's wrong guess (P2 compares this across runs)."""),
    code("display(r.split_table(r.e2s, ['Ramen', 'oracle', 'A', 'B', 'C', 'D']))"),
    md('**DomainNet per domain** (accuracy − Ramen, points; E2 and E3 runs). Where is the oracle loss, and where does hiding repair it?'),
    code("""d = r.domains()
display(d.round(2))
r.plot_domains(); plt.show()"""),
    md("""## 7. E3: widen the hidden set to the query's top-$m$ zero-shot classes

`PREREGISTRATION_E3.md`. Diagnostic (not scored): the share of hidden entries that CLIP predicted as the query's
**true** class (helpful entries removed by the wider net). E2's A did not log it."""),
    code("""t3 = r.e3_table()
display(t3.style.format({'acc %': '{:.2f}', 'vs Ramen (pts)': '{:+.2f}', 'vs Ramen (images)': '{:+,}',
                         'oracle loss recovered %': '{:.0f}', 'floor': '{:.2f}', 'hidden per zs-wrong query': '{:,.0f}',
                         'hidden that were zs-predicted as the true class %': '{:.2f}'}, na_rep='—'))
for ds in ['DomainNet', 'ImageNetC5K']:
    a = t3.loc[ds]
    for m in (3, 10):
        print(f"{ds:12s} top-{m:<2d} − random {a.at[f'top-{m}', 'acc %'] - a.at[f'rand-{m}', 'acc %']:+.2f}   "
              f"top-{m:<2d} − A {a.at[f'top-{m}', 'acc %'] - a.at['A', 'acc %']:+.2f}   (floor {FLOOR[ds]})")"""),
    code('r.plot_e3_quickdraw(); plt.show()'),
    code("display(r.split_table(r.e3s, ['Ramen', 'oracle', 'A', 'B', 'top-3', 'rand-3', 'top-10', 'rand-10']))"),
    md("""## 8. Pre-registered verdicts

| Claim | Rule | Result | Verdict |
|---|---|---|---|
| E1 L1 lookup | true-class pull from zs-class queue larger under zs filing | 0.10% vs 0.00% | weak |
| E1 L2 wrong pull | wrong pull larger under true filing | 0.82% → 1.33% (other images) | PASS |
| E1 L3 net pull | lower under true filing, predicts correctness | −0.31% vs −0.99%; top fifth 27.4% vs bottom 4.1% correct | PASS |
| E2 P1 DomainNet | A ≥ Ramen − 0.75 **and** A − B > 0.11 | A = −0.77 (missed by 0.02); A − B = +0.74 | **FAIL as written** |
| E2 P1 ImageNet-C / EuroSAT | A − B > 0 | +0.32 / +10.66 | PASS |
| E2 P2 | under A, zs-wrong queries keep the zs prediction closer to Ramen than to the oracle | DN 49.8 (Ramen 57.5, oracle 71.0) | PASS (A goes below Ramen) |
| E2 P3 | D within the floor of Ramen | DN −0.17, IN-C 0.00, EuroSAT −1.56 | FAIL on 2 of 3 |
| E3 P1 | some top-$m$ beats A by > 0.11 on DomainNet | −0.38 / −0.33 | FAIL |
| E3 P2 | quickdraw ≥ 14.3 | best 13.37 | FAIL |
| E3 P3 | quickdraw A ≤ top-3 ≤ top-10 | 12.74 ≤ 12.86 ≤ 13.37 | PASS, barely |
| E3 P4 | ImageNet-C top-$m$ − random > 0 | +0.40 / +0.53 | PASS |
| E3 falsifier | top-$m$ within 0.11 of A and quickdraw ≤ 13.3 | top-$m$ is 0.33–0.38 *below* A; quickdraw 13.37 | not triggered (by 0.07) |
"""),
    md("""## 9. Interpretation

- **Containment is a real cause of the oracle's loss.** On all three datasets (10, 345, 1,000 classes), hiding the entries
  that share the query's zero-shot class (A) gives back part of the loss, and hiding the same number of random entries (B)
  gives back nothing (DomainNet B − oracle = −0.00, 7,588 vs 12,823 images below Ramen for A vs B). A − B is +0.74 on
  DomainNet (CI +0.71 to +0.76), well above the 0.11 floor.
- **It is about half the cause on DomainNet** (49%) and ImageNet-C (44%); on EuroSAT A overshoots Ramen by +4.36. The
  DomainNet remainder is almost all quickdraw (Ramen 17.54, oracle 11.05, A 12.74: 26% recovered); the other five domains are
  at or above Ramen after A.
- **E1 says the same from the value side.** With true-label values, true-label filing doubles the wrong pull from the
  zero-shot-class queue (0.60% → 1.32% of the weight), because that queue now holds only real members of the wrong class.
  Net pull separates outcomes (top fifth 27.4% correct vs bottom 4.1%).
- **There is no label-free version.** Hiding same-zs entries on every query (C, D) also hides the useful same-class
  neighbours of zero-shot-right queries (EuroSAT zs-right 90.3% → 64.6% in C). A works only because its gate knows which
  queries are wrong.
- **Widening to the top-$m$ zero-shot classes (E3) does not finish the job on DomainNet.** It is worse than A by 0.33–0.38 and
  moves quickdraw only to 13.37. The wider net removes helpful entries: 1.9–2.3% of hidden entries were CLIP-predicted as the
  query's true class, about 8× the random rate (0.28%). ImageNet-C moves the other way (top-10 recovers 65% vs A's 44%) but
  the gain over A is under its 0.53 floor.
- **Caveats.** Seed 0 only. A, B, C and E3 are ORACLE rules (true-label filing and gate), not methods. The remaining
  quickdraw loss is unexplained; the "confusion-cluster" idea did not account for it.
- **Next step.** For Ramen itself the practical lesson is to keep zero-shot filing; containment is part of why it works.
  A quickdraw follow-up would need a different mechanism than same- or near-class re-import.
"""),
    md("""## 10. Glossary

| Term | Meaning |
|---|---|
| filing | which class queue an image is written into: CLIP's zero-shot prediction (Ramen) or the true label (oracle) |
| queue / page | one per class; holds up to $K$ entries (feature, gradient, entropy, priority) |
| zs / zero-shot class | CLIP's prediction $\\hat y_i$ before adaptation |
| zs-wrong / zs-right query | an image whose zero-shot prediction is wrong / right (uses the label: descriptive or ORACLE gate) |
| containment | under zero-shot filing, same-confusion images are confined to one of $\\lvert C\\rvert$ equally weighted queues |
| hidden set $S_i$ | entries a query is not allowed to retrieve; removed before the per-queue top-$k$ |
| ORACLE | uses ground-truth labels; an upper bound or diagnosis, not a method |
| label values | ORACLE runs where cache entries hold the CE gradient toward the true label instead of the entropy gradient |
| pull ($P^{\\text{true}}$, $P^{\\text{wrong}}$) | share of retrieval weight on entries whose value pushes toward the query's true / wrong class |
| oracle loss recovered | (run − oracle) / (Ramen − oracle), in % |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| quickdraw | the DomainNet domain of rough doodles; CLIP's zero-shot accuracy there is far below the other domains |
| top-$m$ | the $m$ classes with the highest zero-shot probability for the query |
"""),
]

nb = nbf.v4.new_notebook(cells=CELLS)
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.write(nb, '01_filing_mechanism.ipynb')
print('wrote 01_filing_mechanism.ipynb')
