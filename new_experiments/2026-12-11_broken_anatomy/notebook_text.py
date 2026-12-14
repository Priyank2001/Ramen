"""Markdown cells of 01_broken_anatomy.ipynb (header, math, section notes, interpretation, glossary)."""

HEADER = r"""# What kind of images does Ramen break, and how do they differ from the ones it fixes?

**Question.** Which images does zero-shot CLIP get right and Ramen get wrong ("broken")? How do they compare with the
images Ramen fixes (zero-shot wrong, Ramen right)? Would a separate network trained on the broken images have something
to learn?

**Hypothesis.** None. This notebook is descriptive. It tests no method and claims no accuracy gain, so the noise floor
does not apply. Every number comes from one seed.

**Why this test.** It needs no GPU. The October 3090 cache already holds the zero-shot and Ramen softmax, the zero-shot
image features and the per-image predictions for every image. The raw images are read from disk only for the grids.

| Group | Definition | Uses true labels? |
|---|---|---|
| broken | zero-shot right, Ramen wrong | **yes (description only)** |
| fixed | zero-shot wrong, Ramen right | **yes (description only)** |
| both right / both wrong | the other two cells | **yes (description only)** |
| class move $a \to b$ | zero-shot said $a$, Ramen says $b \neq a$ | no |

**Data.** Seed-0 mixed streams, batch 100, the repo configs (`cfg/<Dataset>/Ramen.yaml`):
- CIFAR-10-C: 150,000 images, 15 corruptions × 10,000, severity 5, 10 classes, ViT-B/32
- CIFAR-100-C: 150,000 images, 15 corruptions × 10,000, severity 5, 100 classes, ViT-B/16
- ImageNet-C 5K: 75,000 images, 15 corruptions × 5,000, severity 5, 1,000 classes, ViT-B/16
- DomainNet: 596,006 images, 6 domains, 345 classes, ViT-B/32
- EuroSAT: 27,000 images, 1 domain, 10 classes, ViT-B/16

**Seeds.** Seed 0 only. A seed changes the stream order, so Ramen's memory and its predictions change. NoAdapt does
not depend on the seed. Exact counts would move between seeds, but the patterns described here are large compared with that.

**How the results were produced.** `describe.py` (class `BrokenProfile`) reads
`../results/<ds>_<model>_mixed_nall_bs100_s0_{NoAdapt,Ramen}{.pkl,_probs.npy,_feats.npy}`. `show_examples.py`
(class `ExampleGrid`) loads raw images through the repo's dataset classes with `transform=None` and checks every image's
label against the cache. `plots.py` holds the figures. This notebook is written by `make_notebook.py` and executed with
`jupyter nbconvert --execute` (command in `README.md`).

**What counts as a result.** A description that holds on every dataset, or a clear difference between datasets, given
as counts with percentages.

**How to read this notebook.** §2 data. §3 sanity checks. §4 where the broken images are: composition, confidence,
neighbour classes, class moves, domains, classes. §5 example images: broken, then fixed for the same moves, then the
most common fixes. §6 interpretation. §7 glossary.
"""

MATH = r"""## Definitions (what each number below computes)

Ramen's notation (`.claude/skills/ramen-experiment/references/ramen.md`). For image $i$ in the stream: zero-shot
softmax $p^0_i = \operatorname{softmax}(100\, z_i^\top W)$, with $z_i$ the normalised image feature under $\theta_0$;
Ramen's softmax $p^1_i = \operatorname{softmax}(100\, \tilde z_i^\top W)$, with $\tilde z_i$ the feature after the
one-step update $\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$. Predictions are
$\hat y^0_i = \arg\max_c p^0_{ic}$ and $\hat y^1_i = \arg\max_c p^1_{ic}$. $y_i$ is the **true label: oracle, used only to describe**.
$d_i$ is the domain (corruption or DomainNet domain).

**Groups.**
$$\mathcal{B} = \{i : \hat y^0_i = y_i \neq \hat y^1_i\}\ \text{(broken)},\qquad
\mathcal{F} = \{i : \hat y^0_i \neq y_i = \hat y^1_i\}\ \text{(fixed)},\qquad
\mathcal{S} = \{i : \hat y^0_i = y_i = \hat y^1_i\}\ \text{(both right)}.$$

**Confidence.** Zero-shot top-1 probability $c^0_i = \max_c p^0_{ic}$, margin $m^0_i = p^0_{i(1)} - p^0_{i(2)}$ (top-1
minus top-2), Ramen top-1 $c^1_i = \max_c p^1_{ic}$. Rank of Ramen's class in the zero-shot ranking:
$r_i = 1 + \lvert\{c : p^0_{ic} > p^0_{i\hat y^1_i}\}\rvert$. For a broken image, $r_i = 2$ means Ramen picked zero-shot's second choice.

**Class moves.** For $a \neq b$, $M_{ab} = \{i : \hat y^0_i = a,\ \hat y^1_i = b\}$. The same move is a break when the
truth is $a$ and a fix when it is $b$:
$$B_{ab} = \lvert\{i \in M_{ab} : y_i = a\}\rvert, \qquad F_{ab} = \lvert\{i \in M_{ab} : y_i = b\}\rvert, \qquad
\text{net}_{ab} = F_{ab} - B_{ab}.$$
A broken image is "in a net-positive move" when its move has $\text{net}_{ab} > 0$ over the whole stream.

**Domains.** Break rate $= \lvert\mathcal{B} \cap d\rvert \,/\, \lvert\{i \in d : \hat y^0_i = y_i\}\rvert$ (the share of what zero-shot got
right that Ramen breaks). Fixed per broken $= \lvert\mathcal{F} \cap d\rvert / \lvert\mathcal{B} \cap d\rvert$.

**Classes Ramen over-predicts.** $\hat\pi^1_c / \pi_c > 1.5$, with $\hat\pi^1_c$ the share of Ramen predictions that are
$c$ and $\pi_c$ the true share (oracle).

**Class closeness.** $\mu_c$ = the normalised mean of $z_i$ over images with $y_i = c$ (oracle). The cosine
$\mu_{y_i}^\top \mu_{\text{wrong}}$ and the rank of the wrong class among the true class's nearest prototypes
(1 = nearest) measure how close the wrong class is.

| Symbol | Meaning | Code (`describe.py`, `BrokenProfile`) |
|---|---|---|
| $p^0, p^1$ | zero-shot / Ramen softmax | `p0`, `p1` (`*_probs.npy`) |
| $\hat y^0, \hat y^1, y$ | predictions, true label | `zp`, `rp`, `y` |
| $\mathcal{B}, \mathcal{F}, \mathcal{S}$ | groups | `g['broken']`, `g['fixed']`, `g['stable']` |
| $c^0, m^0, r$ | confidence, margin, rank | `confidence()` |
| $B_{ab}, F_{ab}$ | move counts | `moves()`, `move_split()` |
| $\mu_c$ | class prototypes | `proto_cos()` (`*_feats.npy`) |
"""

SEC2 = r"""## 2. The data the code ran on

Accuracies are domain-averaged (mean of per-domain accuracies; the headline convention). Group counts are pooled over
the stream. On DomainNet the two conventions differ, because its domains have different sizes."""

SEC3 = r"""## 3. Sanity checks

- The NoAdapt and Ramen caches have the same labels in the same order.
- The argmax of the cached zero-shot softmax equals the cached zero-shot prediction on more than 99% of images. This is asserted in `BrokenProfile`; the exact count is printed below.
- In §5, every displayed image's label is checked against the cached label."""

SEC4A = r"""## 4. Where the broken images are

### 4.1 How many
Each bar splits all images into the four zero-shot × Ramen outcomes."""

SEC4B = r"""### 4.2 How confident zero-shot was
If broken images were confident zero-shot predictions, a confidence gate could protect them. They are not. Their
zero-shot confidence sits in the same low band as the fixed images'."""

SEC4C = r"""### 4.3 Where Ramen's wrong class comes from
`ramen_class_was_zs_top2_pct`: share of the group whose Ramen class was zero-shot's #2 ($r_i \le 2$). For the
both-right group this is 100% by construction. Prototype cosine: the true class against the wrong class (Ramen's for broken,
zero-shot's for fixed), against random class pairs."""

SEC4D = r"""### 4.4 The same move is sometimes a fix and sometimes a break
A move $a \to b$ breaks images whose truth is $a$ and fixes images whose truth is $b$. The table lists the moves behind
the most common broken pairs. The chart asks: of all broken images, how many sit in moves that fix more than they break?

**Correction to the first write-up.** The first write-up of this folder called frog → deer and automobile → truck
"one-way pulls". It set 847 broken frogs against 106 frogs that went deer → frog. That compares two different moves.
The fair comparison is the same move with the other truth: frog → deer also fixes 1,123 real deer, and automobile → truck
fixes 2,302 real trucks. Both moves gain more than they lose."""

SEC4E = r"""### 4.5 Domains
Harder domains break more of what zero-shot got right, but they also fix more."""

SEC4F = r"""### 4.6 Classes that lose the most
The true classes with the most broken images, their break rate (broken ÷ zero-shot right) and their fixed count."""

SEC5 = r"""## 5. Example images

For each dataset, three grids:
1. **broken**: four common moves $a \to b$, images whose truth is $a$;
2. **fixed, same moves**: the same four moves, images whose truth is $b$ (where Ramen's move was right);
3. **fixed, most common fixes**: the four moves with the most fixed images.

Images are chosen at random (rng seed 0). The captions show the domain, the zero-shot probability of $a$ and Ramen's
probability of $b$. The row label gives the move's broken and fixed counts over the whole stream. CIFAR images are
32×32 and EuroSAT 64×64, both shown upscaled with nearest-neighbour."""

INTERPRETATION = r"""## 6. Interpretation

**What the numbers show (seed 0, five datasets).**
- **Ramen fixes 2–5× more than it breaks.** The broken counts are 8,498 of 150,000 (5.7%) on CIFAR-10-C, 6,800 of 150,000
  (4.5%) on CIFAR-100-C, 2,864 of 75,000 (3.8%) on ImageNet-C, 10,298 of 596,006 (1.7%) on DomainNet and 1,075 of 27,000
  (4.0%) on EuroSAT. Fixed images outnumber broken ones in every domain; the lowest ratio is 1.11, on DomainNet real.
- **Broken images were right by a hair.** Median zero-shot confidence on broken images is 0.18–0.35, with a top-1 − top-2
  margin of 0.05–0.12. That is the same band as the fixed images (0.14–0.31). Images both models get right sit at 0.56–0.91.
  So no confidence threshold can keep the broken images without also blocking the fixes, which matches the
  entropy-mix and confidence-gate dead ends.
- **Ramen moves them one class over.** Ramen's wrong class was already in zero-shot's top 5 in 73–90% of broken images,
  and it is a near neighbour of the true class.
- **The same move both fixes and breaks.** On CIFAR-10-C, 7,970 of 8,498 broken images (93.8%) sit in moves that fix more
  than they break. Examples: bird → deer, 777 broken and 1,612 fixed; automobile → truck, 846 broken and 2,302 fixed. These
  breaks are the cost of a move that pays off. The share is 55.8% on CIFAR-100-C, but only 26.4% on EuroSAT, 22.5% on
  DomainNet and 5.8% on ImageNet-C. On the large label spaces, most moves are rare (21,718 distinct moves on DomainNet and
  24,633 on ImageNet-C), so each move carries a handful of images. EuroSAT has real losing moves: river → highway breaks
  137 and fixes 5, permanent → annual crop breaks 156 and fixes 38.
- **The images.** Many broken images are ambiguous, and Ramen's answer is often defensible:
  - CIFAR-10-C bird → deer is mostly ostriches and emus;
  - ImageNet-C overskirt → gown shows ball gowns;
  - DomainNet house → barn and pear → teapot are quickdraw doodles that fit either class;
  - EuroSAT river → highway shows straight, canal-like rivers.

  The fixed images for the same move are of the same kind (blurry deer, noisy trucks, dark forest tiles). Put side by
  side, the two grids look alike.
- **What the most common fixes look like.** On DomainNet the top fixes are quickdraw doodles where zero-shot picked a
  generic shape word and Ramen named the object: squiggle → zigzag (139 fixed, 27 broken), envelope → pillow
  (135 / 29), ear → headphones (126 / 3), zigzag → stairs (113 / 5). These moves are lopsided because the right answer is
  obvious to a person. The broken moves are not lopsided: there, both classes fit the image.

**What this does not show.** Only seed 0. There is no causal account of why one image tips one way and its look-alike the
other way (the step mechanics are in `2026-12-10_wrong_alignment`). Whether a label-free signal separates the two is not
tested here.

**For the "train a network on broken images" idea.** The broken set is mostly ambiguous images, plus some label noise.
The images on the right side of the same moves look the same. A network trained only on broken images would learn
"ambiguous image", which fits the fixed images equally well. If a separator is tried at all, the target should be
broken vs fixed *within the same move*, trained on held-out labelled data. The class-level part (EuroSAT's losing moves)
is the only systematic piece found, and that looks like a class-prior problem, not a per-image one.
"""

GLOSSARY = r"""## 7. Glossary

| Term | Meaning |
|---|---|
| zero-shot (ZS, NoAdapt) | CLIP with the frozen encoder: image feature × class text embeddings |
| Ramen | the test-time method: per-class memory of features and entropy gradients, one SignSGD step on the encoder's LayerNorm parameters per image, then reset |
| broken | zero-shot right, Ramen wrong |
| fixed | zero-shot wrong, Ramen right |
| both right / stable | both models right |
| class move $a \to b$ | zero-shot predicted $a$ and Ramen predicted $b$ |
| net-positive move | a move whose fixes (truth $b$) outnumber its breaks (truth $a$) over the stream |
| break rate | broken ÷ images zero-shot got right, in a domain or class |
| top-1 probability / margin | largest softmax probability / largest minus second largest |
| prototype | normalised mean zero-shot image feature of one true class (uses labels; description only) |
| over-predicted class | Ramen predicts it more than 1.5× as often as it occurs |
| domain-averaged accuracy | mean of per-domain accuracies (the headline convention in this repo) |
| oracle | any quantity that uses the true label; here only for description, never for prediction |
| seed | changes the stream order (so Ramen's memory and predictions); zero-shot does not depend on it |
"""
