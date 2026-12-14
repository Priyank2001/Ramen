"""Markdown cells of 01_wrong_alignment.ipynb (header, math, section notes, interpretation, glossary)."""

HEADER = r"""# Why is Ramen's step not aligned with the true-label gradient on wrong images?

**Question.** On images zero-shot gets wrong, Ramen's sign step is almost orthogonal to the true-label CE gradient
$g^{CE}$: median cos +0.020 on ImageNet-C and −0.002 on DomainNet, below the control that uses *another* image's
$g^{CE}$ (`2026-11-18_grad_alignment`). What in Ramen's actual effect on the logits produces this?

**Hypotheses (pre-registered in `README.md` before any number was computed).** P0: the logit-space read-out tracks the
probe's cosine (Spearman ≥ 0.6, gate). P1: Ramen sharpens (median $a_i > 0$). P2: that sharpening works against wrong
images. P3: no image-specific pull toward the true class on large label spaces. P4: the shared per-domain shift helps
wrong images. P5: sharpening is as large as the net effect. **Post hoc**, after P3 failed: controls C1 (rank) and C2
(rank + class), each with a rule written before it was computed. **Exploratory**: E1, E2 (counterfactual logits).

**Why this test.** It costs no GPU. The October 3090 cache holds the zero-shot and Ramen softmax for every image, and
the `ga_probe` run (which logged $\cos(\operatorname{sign}\hat g_i, g^{CE}_i)$) predicts exactly what Ramen predicts.
So the exact change of every class logit is known for all 698,006 images, and it can be split into parts.

| Quantity | What it is | Uses true labels? |
|---|---|---|
| $S$ sharpening, $a_i$ | the part of the logit change proportional to the zero-shot logits | no |
| $B$ shared shift | domain mean of the change after $S$ | domain id only |
| $F$ rank effect (C1) | domain mean change of the class at each zero-shot rank | domain id only |
| $G$ class offset (C2) | domain mean change of each class after $F$ | domain id only |
| $Q^{(2)}$ image-specific | what is left: $\Delta - F - G$ | no |
| read-outs $A, M, \pi$ | first-order CE decrease, margin change, true-class percentile | **yes (oracle, description)** |
| E1 / E2 | Ramen's logits minus $S$ / minus $F$ | no (E2 per-domain variant uses domain ids) |

**Data.** Seed-0 mixed streams, batch 100: ImageNet-C 5K (75,000 images, 15 corruptions × 5,000, 1,000 classes,
ViT-B/16), DomainNet (596,006 images, 6 domains, 345 classes, ViT-B/32), EuroSAT (27,000 images, 1 domain,
10 classes, ViT-B/16). Configs `cfg/<dataset>/Ramen.yaml` unchanged.

**Seeds.** Seed 0 only; a seed changes the stream order. Everything here is descriptive, and E1 / E2 are exploratory.

**How it was produced.** `python run_decompose.py ImageNetC5K,DomainNet,EuroSAT` (P0–P5, E1),
`python run_rank_control.py …` (C1, C2), `python run_no_rank_bonus.py …` (E2): CPU only, under 3 minutes in total.
Outputs: `results/<ds>_s0_{decomposition,rankcontrol,noF}.pkl`. Inputs: `../results/<ds>_*_s0_{NoAdapt,Ramen,ga_probe}*`.

**What counts as a result.** The pre-registered rules in section 4. For E1 / E2, a gain over Ramen above the noise floor
(ImageNet-C 0.54, DomainNet 0.11, EuroSAT 1.51), which would only justify a causal, pre-registered test.

**How to read.** 1 setup · 2 data · 3 sanity · 4 pre-registered hypotheses · 5 the two forces (C1, C2) ·
6 why the cosine looks small · 7 exploratory counterfactuals · 8 interpretation · 9 glossary."""

MATH = r"""## Method: mathematical formulation

**Ramen** (notation of `references/ramen.md`). Image $x_i$, zero-shot feature $z_i$, $p_i = \operatorname{softmax}(100\,z_i^\top W)$,
$\hat y_i = \arg\max_c p_{ic}$, $g_i = \nabla_\theta H_i|_{\theta_0}$ written to queue $\mathcal M_{\hat y_i}$;
$\hat g_i = \frac{1}{|C_i|}\sum_{c \in C_i}\sum_{j \in \mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$;
$\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$; predict with $\theta_i$; reset.

**Logits.** $s^0_i = \log p^0_i$ (cached NoAdapt), $s^1_i = \log p^1_i$ (cached Ramen, i.e. after the step), both
centred over classes, $\tilde x = x - \frac1C\sum_c x_c$ (the softmax ignores constants). Change: $\Delta_i = \tilde s^1_i - \tilde s^0_i$.

**Pre-registered split.**
$$\Delta_i = \underbrace{a_i\tilde s^0_i}_{S_i} + B_{d_i} + R_i,\qquad a_i = \frac{\langle\Delta_i,\tilde s^0_i\rangle}{\lVert\tilde s^0_i\rVert^2},
\qquad B_d = \operatorname{mean}_{j: d_j = d}(\Delta_j - S_j).$$

**Post-hoc split (C1, C2).** With $r^0_i(c)$ the zero-shot rank of class $c$ for image $i$ (1 = top):
$$\Delta_{ic} = \underbrace{f_{d_i}(r^0_i(c))}_{F_{ic}} + \underbrace{G_{d_i c}}_{\text{class offset}} + Q^{(2)}_{ic},\qquad
f_d(r) = \operatorname{mean}_{j: d_j = d}\Delta_{j,\,c_j(r)},\qquad G_{dc} = \operatorname{mean}_{j: d_j = d}(\Delta_{jc} - F_{jc}).$$
$F$ is what an image gets *because of the rank* of each class, whatever the class. $G$ is what a class gets in every
image of a domain (e.g. a hub class being emptied). $Q^{(2)}$ is specific to the image.

**Read-outs (ORACLE: they use the true label $y_i$; description only).** Linear in $v$, so they split exactly over parts:
- $A_i(v) = v_{y_i} - \sum_c p^0_{ic} v_c$: first-order *decrease* of the true-label CE loss. Link to the probe: to first
  order $\Delta_i \approx -\eta J_i\operatorname{sign}\hat g_i$ with $J_i = \partial s/\partial\theta$, and $g^{CE}_i = J_i^\top(p^0_i - e_{y_i})$,
  so $A_i(\Delta_i) = -\langle p^0_i - e_{y_i}, \Delta_i\rangle \approx \eta\langle g^{CE}_i, \operatorname{sign}\hat g_i\rangle = \eta\sqrt D\,\lVert g^{CE}_i\rVert\cos(\operatorname{sign}\hat g_i, g^{CE}_i)$.
- $M_i(v) = v_{y_i} - v_{\hat y_i}$: change of the true-vs-predicted margin (zero-shot-wrong images).
- $\pi_i(v) = \frac{1}{C-1}\#\{c\ne y_i: v_c < v_{y_i}\}$: percentile of the true class in the change; 0.5 = chance.

**Exploratory counterfactuals (label-free).** E1: $\arg\max_c(\tilde s^1_{ic} - S_{ic})$. E2: $\arg\max_c(\tilde s^1_{ic} - F_{ic})$ with $f$
pooled over the stream (`noF_pool`; uses the whole stream, so not causal).

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $\eta$ | SignSGD step | `lr` in `cfg/<ds>/Ramen.yaml` | 0.01 |
| $D$ | adapted LayerNorm parameters | — | 39,936 (ViT-B/16), 19,968 (ViT-B/32) |
| $a_i, S_i, B_d, R_i$ | pre-registered split | `LogitDecomposition.table` | — |
| $f_d, F, G, Q^{(2)}$ | post-hoc split | `LogitDecomposition.rank_control_table` | — |
| $A, M, \pi$ | read-outs | `LogitDecomposition.readouts` | — |"""

SEC2 = """## 2. The data the code ran on
Zero-shot = the argmax of the cached NoAdapt logits (equal to the cached NoAdapt prediction on every image).
Accuracies are domain-averaged. W = zero-shot-wrong images, the subject of this notebook."""

SEC3 = """## 3. Sanity checks (from the run logs)
- Ramen's argmax of the cached softmax equals the cached Ramen prediction on 75,000 / 596,006 / 27,000 of 75,000 /
  596,006 / 27,000 images (100.00%), and `ga_probe` equals Ramen on every image (asserted in `wa_data.CachedRun.frame`).
- The zero-shot argmax equals the class Ramen filed the image under (logged by the probe) on 74,740 / 594,956 / 26,907
  images (99.65% / 99.82% / 99.66%; fp16 near-ties in Ramen's own forward pass).
- No probability underflowed to 0. The parts add up to the total to within 3.5e-6. A loop implementation on 20 images per
  dataset agrees to within 7e-7 (`logs/smoke.log`, `logs/rank_control.log`)."""

SEC4 = """## 4. Pre-registered hypotheses
P3–P5 apply only to ImageNet-C and DomainNet (EuroSAT has P3 with the opposite rule)."""

SEC5 = """## 5. Two opposing forces on wrong images (post-hoc controls C1, C2)
P3 failed: the true class ranks far above chance in the residual. The controls check that this is not just the
true class's high zero-shot rank (C1), or Ramen favouring some classes in every image of a domain (C2)."""

SEC5B = """**The split by outcome.** Means, so that total = F + G + Q² exactly. First: the first-order CE decrease $A$ (all
images). Then: the margin change $M$ (true class vs zero-shot class; zero for zero-shot-right images by definition)."""

SEC6 = """## 6. Why the cosine looks small
The parameter-space cosine divides by $\\lVert g^{CE}\\rVert$, which is much larger on wrong images. The logit-space
read-out $A(\\Delta) \\approx \\eta\\sqrt D\\lVert g^{CE}\\rVert\\cos$ does not. Its ranking tracks the cosine (P0), but not its level."""

SEC7 = """## 7. Exploratory counterfactuals (label-free, not pre-registered, not a method claim)
E1 removes the linear sharpening $S$; E2 removes the rank effect $F$ (the top-1 bonus)."""

INTERPRETATION = """## 8. Interpretation

**What the numbers say.**
- **The low cosine on wrong images does not mean Ramen lacks information about the true class.** In the logits, after
  removing everything explained by zero-shot rank or by class identity in the domain, the true class still gains more
  than the other classes on most zero-shot-wrong images. Median percentile: 0.92 ImageNet-C, 0.81 DomainNet, 0.89
  EuroSAT (chance 0.5; C2 rule passes on all three datasets).
- **A label-free top-1 bonus pulls the other way.** Ramen raises whatever class zero-shot ranks first by +0.26
  (ImageNet-C), +0.84 (DomainNet), +1.42 (EuroSAT) logits more than the rank-2 class. This is the entropy-minimisation
  signature: on a wrong image it confirms the wrong class. On the "both wrong" images the bonus costs the margin −0.62 /
  −1.02 / −2.02 on average, against +1.53 / +0.49 / +1.46 from the image-specific part.
- **The cosine then nets out near zero, most clearly on DomainNet and EuroSAT.** There the bonus is large: mean A(Δ) on
  both-wrong images is +0.08 / −0.16 while the image-specific part alone is +0.30 / +0.75. On ImageNet-C the bonus is
  small and the net logit effect on wrong images is clearly positive (median A(Δ) +1.33 vs +0.41 on right images). The
  small cosine there comes from the norm: $\\lVert g^{CE}\\rVert$ is 2.4× larger on wrong images (13× on DomainNet), so
  the cosine understates the effect.
- **Pure temperature sharpening is not the mechanism.** $a_i$ is small (median 0.09 / 0.06 / 0.42), its contribution
  on wrong images is ~0 (P2 fails on ImageNet-C, P5 fails), and removing it (E1) changes accuracy by −0.13 / +0.01 / −0.38.
  The top-1 bonus is non-linear: it lifts rank 1 much more than a temperature change would.
- **Broken images are the mirror case.** The top-1 (= true) class gets its bonus, but the image-specific part demotes
  it (true-class percentile of Q² 0.54 / 0.04 / 0.11).
- **The bonus is a trade-off, not a bug (E2).** Removing it fixes far more errors (DomainNet 20,419 → 33,148) but breaks
  far more right images (10,298 → 28,919): −0.40 / −1.15 / −7.47 points. It is what keeps right images right.

**What they do not say.**
- *Where* the image-specific lift comes from is not measured. Hypothesis: the same, mostly generic parameter step goes
  through each image's own Jacobian, so it undoes part of the corruption and raises whichever class the image content
  supports. That would fit `2026-11-18` (the true-class queue's share is tiny) and `2026-11-22` (most of Ramen's ImageNet-C
  gain is not a mean shift of the frozen feature).
- The percentile shows the direction of the lift, not that it is large enough. Fixes still need the lift to beat the
  zero-shot margin plus the bonus. The fix rate falls with the true class's zero-shot rank (ImageNet-C 36% at rank 2,
  4% beyond rank 20).
- One seed and the October 3090 cache. C1 / C2 / E1 / E2 are post hoc. $F$ and $G$ use domain ids and the whole stream.

**Next step.** Two follow-ups:
1. (one GPU run per dataset) Apply the *same* step to every image of a batch (e.g. the batch-mean of $\\operatorname{sign}\\hat g$), save the logits, and measure π(Q²).
   If it stays ≫ 0.5, the lift comes from re-encoding (the image's Jacobian), not from retrieval.
2. A label-free way to shrink the bonus only where it is harmful needs a wrong-image detector. Earlier gates failed
   ("helpful and harmful flips have the same margin profile"), so this is only worth trying with a new signal."""

GLOSSARY = """## 9. Glossary

| Term | Meaning |
|---|---|
| zero-shot wrong (W) | images whose NoAdapt argmax ≠ true label |
| fixed / broken | zero-shot wrong → Ramen right / zero-shot right → Ramen wrong |
| $g^{CE}$ | gradient of the true-label cross-entropy w.r.t. the LayerNorm parameters (oracle, logged by `ga_probe`) |
| cos step | $\\cos(\\operatorname{sign}\\hat g_i, g^{CE}_i)$; positive = the step lowers the true-label loss to first order |
| control (other image) | $\\cos(\\hat g_i, g^{CE}_{i-1})$: the same update against another image's CE gradient |
| $\\Delta$ | exact change of the centred logits caused by Ramen's step |
| sharpening $S$, $a_i$ | the part of Δ proportional to the zero-shot logits (a temperature change) |
| rank effect $F$ / top-1 bonus | the average change of the class at each zero-shot rank; the top-1 class gains most |
| class offset $G$ | what a class gains in every image of a domain beyond its rank (e.g. hubs demoted) |
| image-specific $Q^{(2)}$ | Δ − F − G |
| $A$, $M$, $\\pi$ | first-order CE decrease; true-vs-predicted margin change; true-class percentile (0.5 = chance) |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| post hoc / exploratory | defined after seeing results; can suggest, not confirm |"""
