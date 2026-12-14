"""Markdown text for 02_prompt_bank_screen.ipynb (imported by make_notebook_pb.py)."""

HEADER = r"""# Idea 2, real signature: how close does a text-prompt domain signature come to the true-corruption oracle?

**Question.** The oracle notebook (`01_domain_oracle_imagenetc.ipynb`) keeps only support entries with the query's
*true* corruption. Idea 2 would estimate the domain from CLIP with a bank of style prompts,
$u(x) = \operatorname{softmax}(z^\top D_{\text{text}}/\tau_d)$, and weight entries by
$\exp(-\beta_d D_{\text{JS}}(u_i\Vert u_j))$. On the entries Ramen actually retrieves, how often does $u$ keep the
same ones the oracle would?

**Hypothesis / go rule (G2, pre-registered in `README.md` before any number was computed).** With bank and $\tau_d$
picked on ImageNet-C among the two eligible banks, the best score reaches precision@q ≥ 0.50 **and** ≥ the
precision@q of plain image distance + 0.10. If image distance alone reaches ≥ 0.50, Ramen with $\beta > 0$ is the
cheaper next step.

**Why this test.** It needs no Ramen run. The memory is replayed exactly (same write rule, fp16 priorities) from cached
zero-shot features, and the (query, retrieved entry) pairs are exactly what `dom_weight` filters. Checked against
the GPU run: 589,906 of 593,888 (99.33%) of the entries `dom_weight` used are the replay's entries (`pb_check.py`).

**Scores compared.**

| Score | What it is | Uses true labels? |
|---|---|---|
| `js_paste5_t*` | $-D_{\text{JS}}(u_i\Vert u_j)$, the proposal's five prompts | no |
| `js_generic20_t*` | same, 20 generic degradation / style prompts (written knowing ImageNet-C's corruption types: optimistic) | no |
| `js_named_t*` | same, one prompt per test corruption name | uses the test domain *list* (semi-oracle; not eligible for G2) |
| `proj_*` | cosine of stream-centred projections $z^\top D_{\text{text}}$ | no (transductive mean; descriptive) |
| `image_dist` | $-\lVert z_i - z_j\rVert$ (Ramen's $\beta$ term) | no |
| `random` | noise; its precision = the base rate | no |

Ground truth (the corruption of query and entry) is used **only to score**.

**Data.** Cached zero-shot (NoAdapt) features and predictions, seed-0 stream order. ImageNet-C 5K: 75,000 images,
15 corruptions × 5,000, severity 5, 1,000 classes, ViT-B/16, capacity 75 (tuning set). ImageNet-R/A/Sketch: 88,389
images, 3 domains, 1,000 classes, ViT-B/16, capacity 75 (held out, descriptive). The cache comes from the other
server: 99.39% of images are filed into the same queue as in this server's runs.

**Seeds.** Seed 0 order only; this is a screen, not an accuracy result.

**How produced.** `run_prompt_screen.py ImageNetC5K ImageNetVariants` (about 1 minute on one GPU), with
$q$ = 0.3127 = the kept share of `dom_weight` on the full run, read automatically. The τ grid extension
(`pb_tables/ImageNetC5K_scores_posthoc_tau.csv`) is post-hoc.

**How to read.** 0b method · 1 setup · 2 data · 3 sanity · 4 results · 5 per corruption · 6 interpretation · 7 glossary.
"""

MATH = r"""## 0b. Method: mathematical formulation

Ramen notation as in the oracle notebook. For query $i$ in batch $t$ and each non-empty class queue $c$, Ramen's
retrieved entry ($k=1$, $\beta=0$) is $j^*_c(i) = \arg\min_{j \in \mathcal{M}_c,\, j \ne i} \lVert z_i - z_j\rVert_2$
(the query's own entry is excluded here; it is trivially same-domain). The pairs $P_i = \{(i, j^*_c(i)) : c \in C_i\}$,
$n_i = |P_i|$.

**Oracle label (scoring only).** $\text{pos}(i,j) = \mathbb{1}[s_i = s_j]$, $s$ = true corruption.

**Domain signature (idea 2).** $D_{\text{text}} \in \mathbb{R}^{K\times 512}$ = normalised CLIP text embeddings of a
prompt bank; $u_i = \operatorname{softmax}(z_i^\top D_{\text{text}}^\top / \tau_d)$, and the pair score is
$\text{sc}(i,j) = -D_{\text{JS}}(u_i\Vert u_j)$, with
$D_{\text{JS}}(u\Vert v) = \tfrac12 \operatorname{KL}(u\Vert m) + \tfrac12\operatorname{KL}(v\Vert m)$, $m = \tfrac12(u+v)$.
Idea 2's weight $\exp(-\beta_d D_{\text{JS}})$ is monotone in this score, so ranking by it is what any $\beta_d$ does.

**Metric.** Keep the top $\lceil q\, n_i\rceil$ pairs of each query by score:
$$\text{precision@}q = \frac{\sum_i \sum_{(i,j) \in \text{top}_q(P_i)} \text{pos}(i,j)}{\sum_i \lceil q\, n_i\rceil}, \qquad
q = \operatorname{mean}_i \frac{|C_i'|}{|C_i|}\Big|_{\texttt{dom\_weight}} = 0.3127 .$$
The oracle (`dom_weight`) has precision 1 by construction; `random` has precision = base rate
$\sum_i \sum_{P_i}\text{pos} / \sum_i n_i$.

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $j^*_c(i)$ | Ramen's entry from queue $c$ | `MemoryReplay.batches` | capacity 75, fp16 priorities |
| $D_{\text{text}}$ | prompt bank | `pb_banks.py` | `paste5`, `generic20`, `named` |
| $\tau_d$ | signature temperature | `pb_screen.TAUS` | 0.0025 … 0.05 (pre-registered) |
| $q$ | kept share | `run_prompt_screen.default_q` | 0.3127 |
"""

INTERPRETATION = r"""## 6. Interpretation

- **G2 fails.** The best eligible prompt bank (`generic20`, τ = 0.05) keeps 13,241,268 of 22,885,964 pairs with the
  query's corruption (57.9%). The bar was image distance + 10 points (62.0%), and image distance alone keeps 52.0%.
  A wider τ grid (post-hoc) plateaus at 57%, and the semi-oracle `named` bank (test corruption names) reaches only
  55.0%. The proposal's own five prompts reach 43.5%.
- **Where prompts do better.** Weather, blur and digital corruptions (fog +15.7, snow +12.4, pixelate +11.6, frost
  +11.4 points over image distance). They are within 1.3 points of image distance on the three noise types and 3.6 points worse on glass blur. A large
  part of the remaining "errors" may be between near-identical corruptions (gaussian / shot / impulse noise).
  Whether those matter for adaptation is untested.
- **Class leakage.** Prompt signatures are nearly class-blind (same-class AUROC 0.50–0.55). Image distance strongly
  prefers same-class entries (0.70). The proposal's claim of "class-agnostic" holds. It is a different
  signal from image distance, not a strictly better one.
- **What the GPU runs add (notebook 01).** Accuracy against the purity of the kept support is steep and then flat:
  31.7% (random) → −0.77, 52.0% (image distance, `dist_keep`) → +0.59, 100% (true corruption) → +0.71. A prompt bank
  at 57.9% has at most about +0.1 to gain over `dist_keep`, which is already label-free and needs no prompts.
- **Held out (ImageNet-R/A/Sketch).** With 3 domains and a 62.3% base rate, every non-random score lands at 70–75%. Nothing is
  decisive there.
- **Verdict.** Idea 2 as a prompt bank is not worth a GPU run. The useful part of idea 2 is "prefer support from
  the query's domain", and image distance already delivers most of it (see `dist_keep`, `beta5`).
"""

GLOSSARY = r"""## 7. Glossary

| Term | Meaning |
|---|---|
| domain signature $u(x)$ | softmax of an image's similarity to a bank of style prompts |
| prompt bank | the list of style / degradation sentences encoded by CLIP's text tower |
| JS divergence | symmetric, bounded (≤ ln 2) divergence between two distributions |
| pair | (query, the entry Ramen retrieves from one class queue) |
| base rate | share of pairs whose entry has the query's true corruption (31.7% on ImageNet-C) |
| precision@q | share of same-corruption pairs among the top-q share each query keeps by a score |
| q | 0.3127: the share of queues `dom_weight` keeps on the full ImageNet-C run |
| semi-oracle | uses knowledge a deployed method would not have (here: the list of test corruptions) |
| replay | rebuilding Ramen's memory offline from cached zero-shot outputs, without adaptation (the memory does not depend on it) |
| G2 | the pre-registered go rule for a GPU run with a real prompt-bank signature |
"""
