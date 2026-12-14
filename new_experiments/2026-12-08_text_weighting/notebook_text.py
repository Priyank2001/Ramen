"""Markdown text for 01_text_weighting_offline.ipynb (imported by make_notebook.py)."""

HEADER = r"""# Can CLIP's class text embeddings weight Ramen's support better? Offline screens of ideas 1 and 3

**Question.** CLIP's class text embeddings $t_c$ are frozen and free. Two proposed ways to use them in Ramen's
support weights are screened here, before any GPU run:
- **Idea 1, semantic-neighbourhood weighting.** Weight class queue $c$ by the text similarity between $t_c$ and the
  query's predicted class (hard), or the query's probability-weighted text embedding (soft).
- **Idea 3, text-margin reliability.** Weight a support entry by $z_j^\top(t_{(1)} - t_{(2)})$ instead of $e^{-H_j}$.

(Idea 2, domain-prompt weighting, needs a GPU oracle and is not in this notebook.)

**Hypotheses (pre-registered in `README.md` before any number was computed).**
- **G1 (soft semantic replaces `zs_prob`).** At the $\tau_s$ whose concentration $N_{\text{eff}}$ matches `zs_prob`
  $T=3$ on ImageNet-C, the class weight on the true-class queue for zero-shot-wrong images is $\ge 1.2\times$ that of
  $T=3$, and on zero-shot-right images it drops by $\le 5\%$. With $\tau_s^*$ frozen, the same holds on
  ImageNet-R/A/Sketch and DomainNet.
- **G1b (`zs_prob` $T=3$ × soft semantic).** Same rule for the product.
- **G3.** AUROC(text margin) − AUROC($-H$) for "this entry's zero-shot label is right" $\ge 0.02$ pooled on
  ImageNet-C, and on at least 8 of its 15 corruptions.
- A pass leads to a GPU run on ImageNet-C seed 0; a fail is recorded as a dead end.

**Why this test.** Both ideas change only *which* weights the existing cache entries get, and both weights are
functions of the zero-shot outputs that are already cached. So we can ask the necessary condition offline, with
true labels as the yardstick: does the new weight put more mass on the right support (idea 1: the true-class queue;
idea 3: correctly labelled entries) than what Ramen / `zs_prob` already use? If it does not, a GPU run cannot show a
gain through the proposed mechanism. The reverse does not hold: passing would only justify a GPU run.

**Variants (class-weight families, idea 1).**

| Name | Class weight $w_{ic}$ | Sweep | Uses true labels? |
|---|---|---|---|
| `uniform` | $1$ (Ramen) | — | no |
| `zs_prob_T*` | $p_{ic}^{1/T}$ (RamenActive `prob`) | $T \in \{0.5,1,2,3,5,10,20,50\}$ | no |
| `sem_hard_tau*` | $\exp(\tau_s \cos(t_{\hat y_i}, t_c))$ | $\tau_s \in \{1,\dots,400\}$ | no |
| `sem_soft_tau*` | $\exp(\tau_s \cos(\bar t_i, t_c))$, $\bar t_i = \sum_{c'} p_{ic'} t_{c'}$ | same | no |
| `zs_prob_T3_x_sem_soft_tau*` | $p_{ic}^{1/3} \exp(\tau_s \cos(\bar t_i, t_c))$ | same | no |

The probe that scores them (share on the true-class queue) **uses true labels**: it is a measurement, not a method.

**Data.** Cached zero-shot outputs (`NoAdapt`, seed-independent) of five datasets: ImageNet-C 5K (75,000 images,
15 corruptions × 5,000, severity 5, 1,000 classes, ViT-B/16), ImageNet-R/A/Sketch (88,389, 1,000 classes, ViT-B/16),
DomainNet (596,006, 6 domains, 345 classes, ViT-B/32), CIFAR-100-C (150,000, 100 classes, ViT-B/16), EuroSAT
(27,000, 10 classes, ViT-B/16). Text heads: `../2026-11-21_hubness/results/<ds>_text_features.npy` (the heads Ramen
classifies with).

**Seeds.** A seed sets the stream order. Here it only decides when each class queue first becomes non-empty
(probabilities are seed-independent). Seed 0's order (from the cached Ramen run) is used. There is no seed sweep,
because there is no accuracy number to compare to a noise floor.

**How the numbers were produced.** `CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/tta/bin/python run_offline.py`
(about 1 minute for all five datasets), writing `tables/`. This notebook only reads `tables/`.

**What counts as a result.** The pre-registered go/no-go rules above. The proxies have no noise floor.
ImageNet-C is the tuning set, R/A/Sketch and DomainNet are held out, and CIFAR-100-C / EuroSAT are descriptive.
Section 4c (comparison along the whole `zs_prob` curve) is descriptive and was added after the pre-registered result.

**How to read this notebook.** 0b method · 1 setup · 2 data · 3 sanity · 4 results (a: G1/G1b, b: G3, c: descriptive
curve comparison) · 5 mechanism · 6 interpretation · 7 glossary.
"""

MATH = r"""## 0b. Method: mathematical formulation

**Notation (shared Ramen notation).** Batch $t$ holds $x_1,\dots,x_B$ ($B=100$). $z_i$ = normalised CLIP image
feature, $t_c$ = normalised text embedding of class $c \in \{1,\dots,C\}$ (written $w_c$ in earlier notebooks),
$$p_i = \operatorname{softmax}(100\, z_i^\top T), \qquad \hat y_i = \arg\max_c p_{ic}, \qquad
H_i = -\textstyle\sum_c p_{ic} \log p_{ic}, \qquad g_i = \nabla_\theta H_i\big|_{\theta_0}.$$
Each image is written into queue $\mathcal{M}_{\hat y_i}$ before retrieval.

**Baseline aggregation (Ramen, and RamenActive with a class weight $w_{ic}$).**
$$\hat g_i = \frac{\sum_{c \in C_i} w_{ic} \sum_{j \in \mathcal{N}_k^c(z_i)} e^{-H_j}\, e^{-\beta d_{ij}}\, g_j}
{\sum_{c \in C_i} w_{ic}}, \qquad C_i = \{c : \mathcal{M}_c \ne \emptyset \text{ when } i \text{ retrieves}\}.$$
Ramen: $w_{ic} = 1$. `zs_prob` ($T$): $w_{ic} = \operatorname{softmax}(100\, z_i^\top T / T)_c \propto p_{ic}^{1/T}$.

**Idea 1 (changes $w_{ic}$ only).** Every entry of $\mathcal{M}_c$ was filed with $\hat y_j = c$, so the proposed
$w^{\text{sem}}_{ij} = \exp(\tau_s \cos(t_{\hat y_i}, t_{\hat y_j}))$ is a class-level weight:
$$w^{\text{hard}}_{ic} = \exp\big(\tau_s \cos(t_{\hat y_i}, t_c)\big), \qquad
w^{\text{soft}}_{ic} = \exp\big(\tau_s \cos(\bar t_i, t_c)\big),\ \ \bar t_i = \textstyle\sum_{c'} p_{ic'}\, t_{c'}, \qquad
w^{\times}_{ic} = p_{ic}^{1/3}\, w^{\text{soft}}_{ic}.$$

**Idea 1 probe (uses the true label $y_i$, oracle measurement).** Normalised class shares
$\pi_{ic} = w_{ic} / \sum_{c' \in C_i} w_{ic'}$ for $c \in C_i$ (else 0), and
$$M_{\text{true}} = \operatorname{mean}_{i:\, \hat y_i \ne y_i}\ \pi_{i, y_i}, \qquad
N_{\text{eff}}(i) = 1 \big/ \textstyle\sum_c \pi_{ic}^2 .$$
$M_{\text{true}}$ is the share of the class weight that a zero-shot-wrong query puts on the queue of its true class,
the only queue whose entries are (mostly) labelled like the query. $N_{\text{eff}}$ is the effective number of
queues. Concentrating ($N_{\text{eff}} \downarrow$) raises every share of the top classes, so families are compared at
equal median $N_{\text{eff}}$. Ignored on purpose: the entry factor $e^{-H_j}e^{-\beta d_{ij}}$, which entry is
retrieved, and queue purity.

**Idea 3 (would change $e^{-H_j}$).** With $t_{(1)}, t_{(2)}$ the texts of $j$'s two most likely classes,
$$m_j = z_j^\top\big(t_{(1)} - t_{(2)}\big) = \tfrac{1}{100}\big(\log p_{j(1)} - \log p_{j(2)}\big), \qquad
w^{\text{rel}}_j = \sigma\big(\tau_m (m_j - \delta)\big).$$
$w^{\text{rel}}$ is monotone in $m_j$, so how well it ranks entries does not depend on $\tau_m, \delta$. The screen
compares rankings: AUROC of $m_j$, $-H_j$ (Ramen's $e^{-H_j}$ is monotone in it) and $p_{j(1)}$ for the event
$\hat y_j = y_j$ (**uses true labels**).

| Symbol | Meaning | Code | Value in these runs |
|---|---|---|---|
| $w_{ic}$ | class-queue weight | `tw_selectors.py` (`Uniform`, `ZeroShotProb`, `SemanticHard`, `SemanticSoft`, `ProbTimesSoft`) | sweeps in `tw_configs.py` |
| $T$ | `zs_prob` temperature | `ZeroShotProb.temperature` | 0.5 … 50; reference 3 |
| $\tau_s$ | semantic temperature | `SemanticHard/SemanticSoft.tau` | 1 … 400 |
| $C_i$ | non-empty queues | `ZeroShotStream.nonempty` (first batch each class is predicted) | seed-0 stream |
| $\pi_{ic}$, $M_{\text{true}}$, $N_{\text{eff}}$ | probe | `QueueMassProbe` | — |
| $m_j$ | text margin | `ReliabilityScreen.scores` (`text_margin`) | — |
"""

INTERPRETATION = r"""## 6. Interpretation

- **Idea 1 fails its pre-registered test, on every dataset.** At the concentration of `zs_prob` $T=3$, soft semantic
  weighting puts 0.33–0.46× as much weight on the true-class queue of zero-shot-wrong images as $T=3$ does
  (ImageNet-C, R/A/Sketch, DomainNet). The product with $T=3$ (G1b) is 1.06–1.15× at its nearest grid point, below
  the 1.2 bar, and that point is also slightly more concentrated than $T=3$.
- **The descriptive comparison along the whole curve says the same.** At equal $N_{\text{eff}}$, no semantic
  configuration on any of the five datasets beats the `zs_prob` curve by more than 1% (best ratio 1.007). Hard
  semantic weighting is the worst (0.13–0.26× at $\tau_s = 20$), as predicted.
- **Why.** The ranking of classes does not depend on temperature, so section 5 compares rankings directly. The text
  neighbourhood of the query (hard or soft) places the true class in the top 10 for fewer wrong images than the
  query's own zero-shot probabilities do. $p_i$ already carries the image's evidence for the true class. Text-text
  similarity replaces that with the class taxonomy around the *predicted* class, and under corruption the error is
  often a sink class (CRT monitor, window screen) whose text neighbours are not the true class. Smoothing $p_i$ through
  the text graph removes information.
- **Idea 3 fails its pre-registered test, and is worse than the baseline it would replace.** The text margin ranks
  correct vs wrong zero-shot labels *worse* than entropy on all five datasets (pooled ImageNet-C −0.057; 0 of 15
  corruptions reach +0.02, 14 of 15 are negative). The margin uses only the top-2 logits; the entropy and the max
  probability also see how much mass the other 998 classes hold. Swapping $e^{-H_j}$ for $w^{\text{rel}}_j$ would
  feed the update more wrong-label entries, not fewer. The one exception is the extreme top: among the 3,750
  entries each score trusts most on ImageNet-C, the margin admits 387 wrong (10.3%) against entropy's 412 (11.0%).
  From the top 10% on it is worse (top 20%: 5,323 vs 4,839 wrong of 15,000), and Ramen weights all entries,
  not just the top 5%.
- **What this does not rule out.** These screens are class-level and offline. They do not measure accuracy, and they
  ignore which entry of a queue is retrieved and queue purity. A gain through some other mechanism cannot be excluded,
  but the stated mechanisms (more weight on the relevant class, cleaner support) are contradicted.
- **Not new, though.** The max probability is a better reliability ranking than entropy on 4 of 5 datasets
  (ImageNet-C +0.016). That is a small descriptive effect. The 2026-10 gate experiments suggest ranking quality alone
  does not buy accuracy ("purity never bought accuracy").
- **Next.** Record ideas 1 and 3 as dead ends. If text embeddings are tried again, idea 2 (domain prompts) is the
  only one that adds information not already in $p_i$. Its true-domain oracle (one GPU run, ImageNet-C seed 0) decides
  whether any domain weighting can pay off.
"""

GLOSSARY = r"""## 7. Glossary

| Term | Meaning |
|---|---|
| Ramen | CLIP + per-batch TTA: class queues of (feature, entropy gradient, entropy); each query takes a SignSGD step on a weighted average of retrieved gradients, predicts, resets |
| class queue $\mathcal{M}_c$ | the entries whose zero-shot prediction was $c$ (not their true label) |
| `zs_prob`, $T$ | RamenActive's class weighting: queue $c$ weighted by the query's zero-shot probability of $c$, softened by temperature $T$; $T=3$ is the best known setting |
| active set | the queues (and entries) that contribute to a query's update |
| $\pi_{ic}$ | the share of query $i$'s class weight on queue $c$, among non-empty queues |
| $M_{\text{true}}$ | mean $\pi_{i,y_i}$ over zero-shot-wrong images: weight on the true-class queue (uses true labels) |
| $N_{\text{eff}}$ | effective number of queues, $1/\sum_c \pi_{ic}^2$ (1000 = uniform on ImageNet, 1 = one queue) |
| matched $N_{\text{eff}}$ | comparing two weightings at the same concentration, so that "more mass on the true class" is not just "more mass on the top classes" |
| text margin | $z^\top(t_{(1)} - t_{(2)})$, the top-1 minus top-2 logit gap divided by 100 |
| AUROC | probability that a random correctly-labelled entry scores higher than a random wrongly-labelled one (0.5 = chance) |
| sink | a class that absorbs many wrong predictions under a corruption (e.g. noise → CRT monitor) |
| oracle / probe | a measurement that uses true labels; not a method |
| noise floor | 2 × (max − min) of Ramen accuracy over seeds 0–4; not applicable to the offline proxies here |
| pre-registered | the rule was written in `README.md` before any number was computed |
"""
