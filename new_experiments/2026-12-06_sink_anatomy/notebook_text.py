"""Markdown cells of 01_sink_anatomy.ipynb that do not depend on results (header, formulation, glossary)."""

HEADER = r"""# Sink anatomy: what goes wrong into what, where in the image, and at which layer

**Goal.** Find something Ramen could act on. This follows `../2026-12-06_imagenet_hubness/`: on ImageNet-C, a quarter of
zero-shot errors fall into each corruption's "concept class" (noise → CRT monitor, contrast → website, frost → window screen),
and those *sink* images keep little evidence of their true class at the output. Here we open the encoder:
- which images fall into the sinks
- where in the image the evidence for the sink and for the true class sits (heatmaps)
- at which layer the true class is lost
- whether intermediate layers hold anything Ramen could use (better predictions, better retrieval keys)

**Hypotheses** (pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before any result):
- H1: for sink errors, the true class ranks ≥ 2× better at some layer < 12 (logit lens).
- H2: some layer < 12 gives a 10-NN same-class share ≥ 2 points above layer 12 on ImageNet-C, without losing > 2 points on clean val.
- H3: a probe fitted on clean images recovers sink images' true class at ≥ 2× the hub-removed zero-shot top-1 (evidence in the feature, not the head).
- H4: the sink evidence is diffuse under noise / contrast and concentrated under frost / snow.
- H5: dropping the 20% of patches most relevant to the prediction beats dropping 20% at random by more than the 0.53 floor.

**Why this test.** One offline GPU pass over cached images (no adaptation, no Ramen run): each image's logit-lens features at
all 12 layers, relevance maps for the predicted and the true class, and two patch-dropped features. The analysis below is CPU/GPU matrix work over those arrays.

**Data.** CLIP ViT-B/16 (`clip` package, fp16 for features as in Ramen's NoAdapt, fp32 copy for gradients). Text head =
ImageNet class names × the repo's default template ensemble (same as the cached runs).
- ImageNet-C 5K, severity 5: 15 corruptions × the same 5,000 val images = 75,000 rows, in the seed-0 stream order of the cached NoAdapt run.
- Clean ImageNet val, 50,000 images. Each ImageNet-C image is paired with *its own* clean image via the original file name (`pairs.py`).
  The 45,000 clean images not in ImageNet-C are used only to fit the linear probes (H3).

**Seeds.** Nothing here depends on the seed: zero-shot, the logit lens, the relevance maps, the probes (fixed seed 0) and the random patch drop (fixed generator) are deterministic.

**How it was produced.** `CUDA_VISIBLE_DEVICES=1 python extract.py inc`, `CUDA_VISIBLE_DEVICES=2 python extract.py clean` → `new_experiments/results/sink_anatomy/*.npy`.
Then this notebook (`python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace 01_sink_anatomy.ipynb`).

**What counts as a result.** The thresholds of H1–H5 above. The 0.53 ImageNet-C noise floor applies to any accuracy change (H5).
H2 picks its layer on ImageNet-C itself, so a pass is a screen that needs a held-out check.

**Sections.** 1 setup · 2 data, groups, sanity · 3 what falls into which sink · 4 layers (logit lens, divergence from clean, probes) ·
5 retrieval keys by layer · 6 heatmaps · 7 patch dropping · 7b post-hoc reliability screen · 8 interpretation · 9 glossary."""

FORMULATION = r"""## Formulation

**Encoder.** CLIP ViT-B/16 turns image $x$ into 196 patch tokens plus a CLS token. Write $x^{(l)} \in \mathbb{R}^{197\times 768}$ for the tokens after residual block $l = 1,\dots,12$, and $A^{(l)} \in \mathbb{R}^{12 \times 197 \times 197}$ for that block's attention probabilities (12 heads).
The image feature is $z = \mathrm{norm}(\mathrm{ln\_post}(x^{(12)}_{\text{CLS}})\,P)$. The text head $W$ has rows $w_c$, the zero-shot prediction is $\hat y = \arg\max_c\, 100\, z^\top w_c$, and $y$ is the true label.

**Groups** (as in the hubness notebook; computed per corruption $d$ from $\hat y$). $H_d$ = the 10 most-predicted classes.
- correct: $\hat y = y$
- sink: $\hat y \in H_d,\ y \notin H_d$
- other: $\hat y \ne y,\ \hat y \notin H_d$

**M1, logit lens.** $u^{(l)} = \mathrm{norm}(\mathrm{ln\_post}(x^{(l)}_{\text{CLS}})\,P)$, i.e. the final read-out applied to an intermediate CLS token, so $u^{(12)} = z$. The same read-out of the mean patch token gives $v^{(l)}$.
Rank of class $c$ at layer $l$: $r^{(l)}_c = 1 + |\{c' : u^{(l)\top} w_{c'} > u^{(l)\top} w_c\}|$. Reported per group: top-1 ($r^{(l)}_y = 1$), median $r^{(l)}_y$, and median $r^{(l)}_{\hat y}$ (where the final prediction stands at layer $l$).

**M2, divergence.** $\cos\big(u^{(l)}(x_{\text{corr}}),\, u^{(l)}(x_{\text{clean}})\big)$ for the same underlying image.

**M3, retrieval keys.** $\mathcal{N}^{(l)}_{10}(i)$ = the 10 nearest rows to $u^{(l)}_i$ by cosine among the other 74,999 images.
Reported: the same-class share $\frac{1}{10}\sum_{j\in\mathcal N} \mathbb 1[y_j = y_i]$ and the same-corruption share. *These use labels to score the keys; the keys themselves are label-free.*
Ramen retrieves with $d_{ij} = \lVert z_i - z_j\rVert$, i.e. the $l = 12$ keys.

**M4, probe** (*uses clean-train labels: measures information, not a method*). Per layer $l$: $\hat y^{\text{probe}} = \arg\max_c (V u^{(l)} + b)_c$. $V, b$ are fitted by cross-entropy on $u^{(l)}$ of the 45,000 clean val images outside ImageNet-C (AdamW, lr $10^{-2}$, weight decay $10^{-4}$, 300 epochs, inputs scaled ×10). It is then applied unchanged to the corrupted images.

**M5, relevance map** (Chefer, Gur & Wolf 2021). For a class $c$, take the score $s_c = 100\,z^\top w_c$ and its gradients $\nabla A^{(l)} = \partial s_c / \partial A^{(l)}$. Then
$$R \leftarrow I_{197}, \qquad R \leftarrow R + \mathbb{E}_h\big[(\nabla A^{(l)} \odot A^{(l)})^+\big]\, R \quad (l = 1..12), \qquad m_c = R_{\text{CLS},\,1:196} \in \mathbb{R}^{14\times 14}.$$
Computed for $c = \hat y$ ("predicted-class map") and $c = y$ ("true-class map").
- concentration $\kappa(m)$ = share of the positive mass in the top 10% of patches (uniform 0.10)
- object overlap $o(m) = \sum_{p \in T} m_p / \sum_p m_p$, with $T$ = the top 20% patches of the *clean* image's true-class map (uniform 0.20)

**M6, patch dropping** (label-free). $D$ = the 39 patches (20%) with the largest $m_{\hat y}$. Re-encode with those patch tokens removed from the sequence (CLS and the other 157 kept, positions unchanged): $\hat y^{\text{drop}} = \arg\max_c z_{\setminus D}^\top w_c$.
Control: $D_{\text{rand}}$ = 39 uniformly random patches (fixed generator).

| Symbol | Code | Value |
|---|---|---|
| $u^{(l)}, v^{(l)}$ | `ViTInspector.layers` → `inc_cls.npy`, `inc_patch_mean.npy` | 12 layers, fp16 |
| $m_{\hat y}, m_y$ | `ViTInspector.relevance` → `inc_rel_pred.npy`, `inc_rel_true.npy` | fp32 model |
| $z_{\setminus D}$ | `ViTInspector.features(drop=…)` → `inc_drop_rel.npy`, `inc_drop_rand.npy` | $\lvert D\rvert = 39$ |
| $H_d$ | `Anatomy._groups` | 10 |
| probe $V, b$ | `Anatomy._fit_probe` | see above |"""

GLOSSARY = r"""## Glossary

| term | meaning |
|---|---|
| sink / sink error | a corruption's top-10 predicted class that absorbs many wrong predictions / a zero-shot error predicted into one (true class not a hub) |
| other error | a zero-shot error predicted outside the corruption's top-10 classes |
| clean partner | the original ImageNet val image that the corrupted image was made from |
| logit lens | reading an intermediate layer's CLS token out with the final LayerNorm, projection and text head, as if it were the last layer |
| probe | a linear classifier fitted on clean images' features at one layer (uses labels; measures whether class information is linearly present) |
| relevance map | Chefer et al. 2021: gradient-weighted attention, propagated through the 12 blocks, giving how much each 16×16 patch supports a class score |
| concentration | share of a map's positive mass in its top 10% of patches (0.10 = spread evenly) |
| object overlap | share of a map's mass inside the top 20% of the clean image's true-class map (0.20 = unrelated to the object) |
| patch dropping | removing patch tokens from the ViT's input sequence before re-encoding |
| 10-NN same-class share | share of an image's 10 nearest neighbours (cosine) with the same true class: how useful the features are as retrieval keys |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4; 0.53 on ImageNet-C |"""
