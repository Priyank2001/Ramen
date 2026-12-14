"""Markdown text for 01_domain_oracle_imagenetc.ipynb (imported by make_notebook.py). INTERPRETATION is written
after the full runs."""

HEADER = r"""# Idea 2 ceiling: would a perfect domain signature help Ramen's support? (true-domain oracle, ImageNet-C)

**Question.** Idea 2 weights a support entry $j$ for query $i$ by how well their domains match, with the domain read
from CLIP through a bank of style prompts: $w^{\text{dom}}_{ij} = \exp(-\beta_d D_{\text{JS}}(u(x_i)\Vert u(x_j)))$.
No prompt bank can know the corruption better than the true corruption label. So: if the true corruption of every
query and every cache entry were known, would matching it beat Ramen?

**Hypotheses (pre-registered in `README.md` before any run; D2's control amended after the smoke run, before any
full-run result).**
- **D1 (domain-matched retrieval).** `dom_retrieve` − Ramen > 0.54 **and** `dom_retrieve` − `rand_retrieve` > 0.54.
- **D2 (domain-match weighting = idea 2 with a perfect $u$, $\beta_d\to\infty$).** `dom_weight` − Ramen > 0.54
  **and** `dom_weight` − `size_weight` > 0.54.
- Neither passes → idea 2 is a dead end (no prompt bank is built). One passes → screen a real prompt-bank signature.

**Why this test.** An oracle is the cheapest decisive test: if perfect domain information does not help, an
estimated one cannot help through this mechanism. Controls separate "matching the corruption" from "using fewer
queues": `rand_retrieve` / `rand_weight` match on random pseudo-corruptions (same 15 groups of 5,000), and
`size_weight` drops entries at random at the rate `dom_weight` drops them.

**Runs.**

| Run | What it changes | Uses true labels? |
|---|---|---|
| `NoAdapt` | zero-shot CLIP | no |
| `Ramen` | Ramen, re-run in this environment (the baseline) | no |
| `dom_off` | oracle code with the mask off: must equal Ramen | labels only for an alignment check |
| `dom_retrieve` | per queue, retrieve the nearest entry **with the query's corruption** | **yes: true corruption (oracle)** |
| `rand_retrieve` | same, with random pseudo-corruptions | no (control) |
| `dom_weight` | Ramen's nearest entry per queue, kept only if it has the query's corruption | **yes: true corruption (oracle)** |
| `size_weight` | Ramen's nearest entry per queue, kept at random at `dom_weight`'s rate | no (size-matched control) |
| `rand_weight` | as `dom_weight`, with random pseudo-corruptions | no (control) |

**Data.** ImageNet-C 5K: 75,000 images (the same 5,000 ImageNet validation photos under 15 corruptions,
severity 5), 1,000 classes, one mixed stream, batches of 100. CLIP ViT-B/16, `cfg/ImageNetC5K/Ramen.yaml`
(capacity 75 per class, $k = 1$, $\beta = 0$, SignSGD lr 0.01).

**Seeds.** Seed 0 only (screen). A seed sets the stream order. NoAdapt does not depend on it.

**Environment.** 2 × RTX A5000 server, `tta` env (torch 2.6) + `PYTHONPATH=/home/liyana/priyank/pylibs_ramen`.
This environment does not reproduce the October cache bit for bit (stream order identical, about 1% of predictions
differ: GPU/torch numerics). So NoAdapt and Ramen are re-run here and every comparison is within this environment.
The noise floor (0.54) was measured on the other server.

**How the runs were produced.** `run_domain_oracle.py` (see `README.md` for the exact commands); results in
`./results/`, smoke results (200 images per corruption) in `./smoke/`.

**What counts as a result.** A gain over Ramen and over the matched control larger than the noise floor 0.54
(domain-averaged accuracy).

**How to read this notebook.** 0b method · 1 setup · 2 data · 3 sanity · 4 results · 5 mechanism · 6 interpretation · 7 glossary.
"""

MATH = r"""## 0b. Method: mathematical formulation

**Notation (shared Ramen notation).** Batch $t$ holds $x_1,\dots,x_B$ ($B = 100$); $\theta_0$ = LayerNorm affine
parameters of the CLIP image encoder; $w_c$ = class text embeddings.
$$z_i = \frac{f_{\theta_0}(x_i)}{\lVert f_{\theta_0}(x_i)\rVert_2},\quad p_i = \operatorname{softmax}(100\, z_i^\top W),\quad
\hat y_i = \arg\max_c p_{ic},\quad H_i = -\textstyle\sum_c p_{ic}\log p_{ic},\quad g_i = \nabla_\theta H_i\big|_{\theta_0}.$$

**Ramen.** (1) Write $(z_i, g_i, H_i, \pi_i)$ into queue $\mathcal{M}_{\hat y_i}$ (capacity $K = 75$, newest kept).
(2) For each non-empty queue $c$, $\mathcal{N}_k^c(z_i)$ = its $k$ entries nearest $z_i$, $d_{ij} = \lVert z_i - z_j\rVert_2$.
(3) Aggregate
$$\hat g_i = \frac{1}{|C_i|}\sum_{c \in C_i}\ \sum_{j \in \mathcal{N}_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}}\, g_j .$$
(4) $\theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i)$. (5) Predict with $\theta_i$, then reset.
ImageNet-C: $k = 1$, $\beta = 0$.

**Oracle variants (uses the true corruption $s_j \in \{1,\dots,15\}$ of every image, an upper bound, not a method).**
Write $\mathcal{M}_c^{(s)} = \{j \in \mathcal{M}_c : s_j = s\}$. Writing, $e^{-H_j}$, the step and the reset are unchanged.
Let $V_i$ be the set of (queue, entry) pairs that contribute. Then
$$\hat g_i = \frac{1}{|C_i'|}\sum_{c \in C_i'}\ \sum_{j \in \mathcal{N}^c_i} e^{-H_j}\, g_j, \qquad
C_i' = \{c : \mathcal{N}^c_i \ne \emptyset\},$$
(the normaliser only scales $\hat g_i$; the step uses its sign), with
- `dom_retrieve`: $\mathcal{N}^c_i = \operatorname{arg\,min}_{j \in \mathcal{M}_c^{(s_i)}} d_{ij}$ (nearest entry **of the
  query's corruption**; empty if $\mathcal{M}_c^{(s_i)} = \emptyset$);
- `dom_weight`: $\mathcal{N}^c_i = \{j^*\}$ if $s_{j^*} = s_i$ else $\emptyset$, with $j^* = \operatorname{arg\,min}_{j \in \mathcal{M}_c} d_{ij}$
  (Ramen's entry, kept only if its corruption matches). This is idea 2's
  $w^{\text{dom}}_{ij} = \exp(-\beta_d D_{\text{JS}}(u_i \Vert u_j))$ with $u$ = one-hot true corruption and $\beta_d \to \infty$.

**Controls (no true labels).**
- `rand_retrieve`, `rand_weight`: the same rules with $s$ replaced by $\tilde s = s \circ \sigma$, a random
  permutation $\sigma$ of stream positions (seed 0): 15 groups of 5,000, unrelated to the image.
- `size_weight`: $\mathcal{N}^c_i = \{j^*\}$ with probability $q$, else $\emptyset$, independently per (query, queue);
  $q$ = the mean over images of $|C_i'|/|C_i|$ in `dom_weight`.

If $C_i' = \emptyset$ the update is 0, so $\theta_i = \theta_0$ and the prediction is zero-shot.

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $s_j$ | true corruption of stream position $j$ | `RamenDomainOracle.pos_true_domain` (from the Ramen run's stream order) | `domain_order` | `results/…_Ramen.pkl` |
| $\tilde s$ | shuffled corruption labels | `pos_domain` | `domain_labels: shuffled`, `shuffle_seed` | 0 |
| rule | which entries contribute | `RamenDomainOracle.aggregate` | `domain_oracle` | `none` / `retrieve` / `weight` / `keep_random` |
| $q$ | keep probability | `keep_prob` (filled from `dom_weight`) | `keep_prob` | see section 3 |
| $K, k, \beta, \eta$ | Ramen | `cfg/ImageNetC5K/Ramen.yaml` | `max_capacity`, `topk`, `beta`, `lr` | 75, 1, 0, 0.01 |
"""

INTERPRETATION = r"""## 6. Interpretation

- **A perfect domain signature helps (D1 and D2 pass, seed 0).** Retrieving the nearest entry *of the query's
  corruption* in every queue gives 34.08% (+0.97 over this server's Ramen, 33.11%, +727 images). Keeping Ramen's
  entry only when its corruption matches gives 33.82% (+0.71, +532 images). Both beat their controls by far more
  than the floor (+2.96 and +1.49).
- **The controls rule out "fewer queues".** Dropping the same share of queues at random (`size_weight`) *loses*
  0.77, and matching on random pseudo-corruptions loses 1.79–1.99. The gain comes from *which* entries remain, not
  from a smaller support.
- **Ramen's support is already partly domain-matched.** The nearest entry of a queue has the query's corruption
  for 31.3% of queues (chance 6.7%). The oracle gains most on elastic (+3.34) and frost (+2.76), where that share is
  low (23.7%, 22.9%), but across the 15 corruptions the link is weak (Spearman −0.24).
- **Image distance recovers most of the oracle's gain (B2 passes).** Keeping the 31.3% *nearest* queues (`dist_keep`,
  no labels) gives 33.70%: +0.59 over Ramen, +1.37 over the size-matched random control, and 13 of 15 corruptions
  positive. On the replay those kept entries are 52.0% same-corruption. Accuracy against that purity: 31.7% (random)
  → −0.77, 52.0% (`dist_keep`) → +0.59, 100% (oracle) → +0.71. Most of the gain arrives by 52%. A prompt bank at
  57.9% (notebook 02) therefore has at most about +0.1 left to win over `dist_keep`.
  Hypothesis, not measured: part of `dist_keep`'s gain is not domain at all. Image distance also prefers same-class
  entries (AUROC 0.70 vs ~0.52 for prompt signatures).
- **β sweep (B1 passes at the margin).** β = 2.5 / 5 give +0.53 / +0.59. β = 10 / 20 lose 0.81 / 2.89, as predicted:
  the query's own entry (distance 0) takes over the update. Same predictions as Ramen fall from 91.6% (β 2.5) to 50.8%
  (β 20).
- **β = 5 and `dist_keep` are different routes to the same number.** Both reach 33.70%, but they agree on 74.6% of
  predictions, and their per-corruption gains barely correlate (Spearman 0.19). β = 5 gains most on noise and blur;
  `dist_keep` gains most on shot noise, elastic and contrast.
- **Caveats.**
  - One seed.
  - The 0.54 floor was measured on the other server.
  - Both label-free passes clear the floor by only 0.05.
  - β = 5 is the best of four values.
  - `dist_keep`'s kept share q = 0.3127 was read from an oracle run. It is one scalar, but it came from labels.
- **Next.** Seeds 1–4 on this server for Ramen (gives this server's own floor), `beta5` and `dist_keep`, with
  q = 0.3127 and β = 5 frozen. Call a method only if the mean gain > floor and 5 of 5 seeds are positive. Then test the
  pair held out on ImageNet-R/A/Sketch.
"""

GLOSSARY = r"""## 7. Glossary

| Term | Meaning |
|---|---|
| Ramen | CLIP + per-batch TTA: class queues of (feature, entropy gradient, entropy); each image takes one SignSGD step on a weighted average of retrieved gradients, predicts, resets |
| queue / support | the cache entries filed under one zero-shot class / the entries that enter a query's update |
| corruption (domain) | one of the 15 ImageNet-C corruption types (all severity 5) |
| oracle | a variant that uses ground truth (here the true corruption of every image); an upper bound, not a method |
| `rand_*` control | the same rule with random pseudo-corruptions: tests whether *matching the real corruption* matters |
| `size_weight` control | drops entries at random at the oracle's rate: tests whether *using fewer queues* explains the result |
| kept share $q$ | mean fraction of a query's non-empty queues that still contribute under `dom_weight` |
| fixed / broken | zero-shot wrong → right / right → wrong |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 (0.54 on ImageNet-C, other server) |
| domain-averaged accuracy | mean of the 15 per-corruption accuracies |
| idea 2 | weighting support by a text-prompt domain signature $u(x) = \operatorname{softmax}(z^\top D_{\text{text}}/\tau_d)$ |
"""
