"""Markdown cells of 01_error_admission.ipynb (header, math, section notes, interpretation, glossary)."""

HEADER = r"""# Error-driven cache admission: once the cache covers every class, write only the images zero-shot gets wrong

**Question.** Ramen writes every test image into the queue of its zero-shot prediction. Once the cache already covers
every class (each queue holds $\ge k$ entries, so the cache's feature cloud has a Voronoi cell of every class), is it better
to write **only the images whose zero-shot prediction is wrong**? Each new entry would then add a point where the
classifier fails, not one more point where it already works (the idea of Hart's condensed nearest neighbour).
Every image, written or not, still retrieves from the cache and takes Ramen's entropy-minimisation step.

**This is an ORACLE.** Deciding "wrong" uses the ground-truth label. A gain would show the direction can pay off; a method
would still need a label-free error detector.

**Hypothesis (pre-registered in `README.md` before the full runs).** P1: `wrong_only` beats `ramen32` by more than the
noise floor **and** beats its random control `random_skip` by more than the floor. P2: the same for `wrong_only_self`.
My prediction was that `wrong_only` hurts on all four datasets (the queues fill with confusers, and skipped correct images
lose their own entry, which protects them), and that `wrong_only_self` is closer to Ramen but not above the floor.

**Variants.**

| Run name | What it changes | Uses true labels? |
|---|---|---|
| `ramen32` | Ramen with fp32 priorities (the baseline) | no |
| `wrong_only` | once warm, write image $i$ only if zero-shot is wrong; skipped images are never written | **yes (oracle)** |
| `random_skip` | once warm, skip the same number of images per batch, chosen at random | counts only (control) |
| `wrong_only_self` | as `wrong_only`, but every image still retrieves its own entry in its own step (written, then undone) | **yes (oracle)** |
| `random_skip_self` | as `random_skip`, with the own entry kept for the own step | counts only (control) |

**Data.** Mixed streams (domains / corruptions shuffled together), batch 100.
ImageNet-C 5K: 75,000 images (15 corruptions × 5,000, severity 5), 1,000 classes, CLIP ViT-B/16.
DomainNet: 596,006 images (6 domains), 345 classes, ViT-B/32.
EuroSAT: 27,000 images (1 domain), 10 classes, ViT-B/16.
CIFAR-10-C: 150,000 images (15 corruptions × 10,000, severity 5), 10 classes, ViT-B/32.
Configs: `cfg/<dataset>/Ramen.yaml` + `priority_fp32: true` + the arm's keys (`ea_configs.py`).
Warm-up: $k = 5$ entries in **every** queue. On ImageNet-C 2 of the 1,000 classes are never predicted zero-shot, so that
rule never fires; there the gate applies to image $i$ once **its own** queue has 5 entries.

**Seeds.** Seed 0 only (a screen). A seed sets the stream order and the random control's choices. Seeds 1–4 only for an arm
that passes P1/P2.

**How the runs were produced.** `bash queue.sh` on the 2 × A5000 server: smoke (200 images / domain, both sanity checks
must hold), then `python run_error_admission.py ImageNetC5K,EuroSAT,CIFAR10C` (GPU 0) and
`python run_error_admission.py DomainNet` (GPU 1). Results in `results/` (never mixed with the October 3090 cache).

**What counts as a result.** Gain over `ramen32` > noise floor (2 × range of Ramen over seeds 0–4): ImageNet-C 0.54,
DomainNet 0.11, EuroSAT 1.65, CIFAR-10-C 0.30, and gain over the matched random control > floor.

**How to read.** 1 setup · 2 data · 3 sanity · 4 results · 5 mechanism (cache purity, Voronoi cells) · 6 interpretation ·
7 glossary."""

MATH = r"""## Method: mathematical formulation

**Notation (shared with `references/ramen.md`).** Batch $t$ holds $x_1,\dots,x_B$ ($B=100$). $z_i$ = normalised CLIP
feature under $\theta_0$, $p_i = \operatorname{softmax}(100\,z_i^\top W)$, $\hat y_i = \arg\max_c p_{ic}$ (zero-shot
prediction), $H_i = -\sum_c p_{ic}\log p_{ic}$, $g_i = \nabla_\theta H_i|_{\theta_0}$, $y_i$ = true label.

**Baseline (Ramen).**
1. **Write** (before retrieval): add $(z_i, g_i, H_i, \pi_i)$ to $\mathcal M_{\hat y_i}$ ($\pi_i$ = arrival index, fp32
   here; a full queue of capacity $K$ replaces its oldest entry).
2. **Retrieve**: $\mathcal N_k^c(z_i)$ = the $k_{\text{ret}}$ entries of $\mathcal M_c$ nearest to $z_i$, $d_{ij} = \lVert z_i - z_j\rVert_2$.
3. **Aggregate**: $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N^c(z_i)} e^{-H_j}e^{-\beta d_{ij}} g_j$, $C_i$ = non-empty queues.
4. **Update**: $\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$. 5. **Predict** with $\theta_i$, then reset to $\theta_0$.

**The variant changes step 1 only.** $n_c(t) = |\mathcal M_c|$ before batch $t$ is written.

*Warm-up gate.*
$$w_i = \mathbb 1\Big[\min_{c} n_c(t) \ge k\Big]\ \text{(rule `all`)},\qquad
w_i = \mathbb 1\big[n_{\hat y_i}(t) \ge k\big]\ \text{(rule `queue`, ImageNet-C only)}.$$

*Admission* $a_i$ (image $i$ is written iff $a_i = 1$; non-warm images are always written):
$$a_i^{\texttt{wrong\_only}} = 1 - w_i\,\mathbb 1[\hat y_i = y_i] \qquad\text{(ORACLE: contains } y_i\text{)}$$
$$a_i^{\texttt{random\_skip}} = 1 - \mathbb 1[i \in R_t],\quad R_t \subset \{i : w_i = 1\}\ \text{uniform},\quad
|R_t| = \textstyle\sum_i w_i\,\mathbb 1[\hat y_i = y_i] \qquad\text{(control: same count per batch)}$$

*Write.* $(z_i, g_i, H_i, \pi_i) \to \mathcal M_{\hat y_i}$ iff $a_i = 1$. The filing class stays $\hat y_i$; the true label
decides **whether** to write, never **where**.

*Self-retrieval.* `persist`: a skipped image is not in the cache when it retrieves, so its own $g_i$ (distance 0) is absent
from its $\hat g_i$. `temporary` (`*_self` arms): all $B$ images are written, $\hat g$ is computed for the batch, then the
batch's writes are undone (evicted rows restored exactly) and only the images with $a_i = 1$ are written again. The cache
holds the same images as under `persist`, but each image's own step is computed exactly as in Ramen's write-then-retrieve.

Retrieval, aggregation, update and prediction are unchanged for **every** image.

*Voronoi cell (logged, not used).* Before batch $t$ is written, $j^*(i) = \arg\min_{j\in\cup_c\mathcal M_c}\lVert z_i - z_j\rVert$;
the cell's class is the filing class of $j^*$ (= the cache's 1-NN prediction), and $y_{j^*}$ its true label (diagnostic).

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $k$ | warm-up entries per queue | `WarmupRule.k` | `warmup_k` | 5 |
| $w_i$ | gate applies | `AllClassesWarm`, `QueueWarm` | `warmup` | `all` (ImageNet-C `queue`) |
| $a_i$ | image written | `AdmitWrongOnly` (oracle), `AdmitRandomMatched` | `admission` | per arm |
| — | own entry kept for own step | `RamenErrorAdmission.forward` | `self_retrieval` | `persist` / `temporary` |
| $\pi_i$ | priority | `Ramen.counter` | `priority_fp32` | true (all arms) |
| $K, k_{\text{ret}}, \beta, \eta$ | Ramen cache / step | `PriorityCache`, `SignSGD` | `max_capacity`, `topk`, `beta`, `lr` | IN-C 75/1/0, DN 300/10/5, EuroSAT & C10 7,500/50/5; lr 0.01 |"""

SEC2 = r"""## 2. The data the code ran on

Images, classes, zero-shot errors (the images `wrong_only` writes once warm), and when the gate turned on."""

SEC3 = r"""## 3. Sanity checks

Smoke subset (200 images per domain): `ramen32` must equal the repo's `Ramen` with the same config, and the undo path
(`temporary` + admit everything) must equal `ramen32`, both on 100.00% of images."""

SEC4 = r"""## 4. Results

Domain-averaged accuracy. "vs ramen32" in points and in images (pooled count). Fixed / broken are relative to the
zero-shot prediction. "skipped" = images not written."""

SEC5 = r"""## 5. Mechanism: what the cache holds, and where the images fall in its Voronoi tessellation

**Purity** = share of cache entries whose true label equals the queue they are filed in. **Voronoi cell** of a warm image =
its nearest entry in the cache before its batch is written: "cell class correct" = the cache's 1-NN prediction is right;
"nearest entry is a true-class image" uses the entry's true label."""

INTERPRETATION = r"""## 6. Interpretation

- **Error-only admission hurts, even as an oracle.** `wrong_only` loses 0.81 (ImageNet-C), 0.90 (DomainNet), 10.57
  (EuroSAT) and 5.44 (CIFAR-10-C) points to Ramen, and 0.73–11.61 points to the random control that skips the same number
  of writes. All four exceed the noise floor. `wrong_only_self` loses less (−0.48 / −0.20 / −7.96 / −2.37): it hurts on
  three datasets and is negative within the floor on ImageNet-C.
- **Why.** Entries are still filed under the zero-shot label, so once the gate is on, queue $c$ only receives images
  zero-shot *mistook* for $c$. Purity falls to 0.1–8.8% and the cache's Voronoi-cell (1-NN) prediction gets worse on every
  dataset. A wrong image now retrieves other errors filed under the same wrong class, and its entropy step sharpens that
  class: zero-shot errors are fixed **less** often than under Ramen on all four datasets.
- **Two separate losses.** (a) Fewer errors fixed: both oracle arms, from the cache content. (b) Correct images lose their own
  entry: only `wrong_only`, and `_self` removes most of it (except on EuroSAT).
- **The count of skipped writes is not the problem.** Random skipping of the same count stays within about 1 point of Ramen,
  and above the oracle everywhere.
- **Caveats.** Seed 0 only; $k = 5$ only; ImageNet-C uses the per-queue warm-up because the all-classes rule never fires
  there. The failure is large and consistent, so seeds 1–4 were not run.
- **Next.** Don't pursue a label-free version: an error detector cannot do better than the oracle, which already loses.
  The one variant left untested is to file admitted errors under their *true* label. That is a different, much stronger
  oracle (it relabels the cache), and the ClassStats / RamenTrueLabel oracles already show that class identity is the
  bottleneck."""

GLOSSARY = r"""## 7. Glossary

| Term | Meaning |
|---|---|
| Ramen | CLIP test-time adaptation: per-class gradient memory, retrieve neighbours' entropy gradients, one SignSGD step on the LayerNorm affine parameters, predict, reset |
| `ramen32` | Ramen with fp32 priorities; the baseline here (fp16 priorities freeze full queues after 65,520 images) |
| queue / $\mathcal M_c$ | the cache entries filed under class $c$ (by zero-shot prediction) |
| warm | the gate applies: every queue (ImageNet-C: the image's own queue) holds $\ge k = 5$ entries |
| admission | whether an image is written into the cache |
| oracle | uses the ground-truth label, so it is an upper bound, not a method |
| matched random control | skips the same number of images per batch as the oracle, chosen at random |
| self-retrieval | an image retrieving its own entry (distance 0) because Ramen writes before it retrieves |
| purity | share of cache entries whose true label equals the class they are filed under |
| Voronoi cell | the region of feature space nearest to one cache entry; the cell's class = the cache's 1-NN prediction |
| fixed / broken | image wrong under zero-shot and right after adaptation / the reverse |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4; a gain must exceed it |
| domain-averaged accuracy | mean of the per-domain (per-corruption) accuracies |"""
