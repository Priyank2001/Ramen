# 2026-12-03 · Free energy instead of entropy as Ramen's cache value

**Question.** Ramen stores each image's entropy gradient as its cache value. On images zero-shot gets wrong, that
gradient points away from the true class: in `2026-11-18_grad_alignment` the median cosine with the true-label
cross-entropy gradient is −0.36 on DomainNet, −0.11 on ImageNet-C and −0.24 on EuroSAT. Does the free energy
$E(s) = -\operatorname{logsumexp}_c s_c$ give a value that points toward the true class more often, without losing the
near-perfect alignment entropy has when zero-shot is right?

**Plan.** Stage 1 is an offline gradient screen: no memory and no stream, a random 5,000-image sample per dataset.
Stage 2 is seed-0 accuracy runs inside Ramen, done only if Stage 1 passes the rule below.

## Files

| File | Job |
|---|---|
| `fe_losses.py` | Loss strategies (`entropy`, `free_energy`, `centred_free_energy`, `pseudo_label_ce`) and `LOSSES`. Run it to check every logit-space gradient against autograd. |
| `screen.py` | Stage 1. Per-image gradients of every loss and the oracle CE at $\theta_0$, cosines and controls, one own SignSGD step. `--summary` prints the tables and the pre-registered verdict. |
| `screen/` | Stage 1 outputs, `<dataset>_s0_n<N>.npz`, one row per image. |
| `span_oracle.py` | Span oracle: best cosine with the true-label gradient that any per-image mix of label-free gradients can reach, with controls. Saves Gram matrices so any mix can be analysed offline. `--summary` prints tables. |
| `span/` | Span-oracle outputs, `<dataset>_s0_n5000.npz`. |
| `smoke/` | 200-image EuroSAT smoke output (pipeline check only, not a result). |
| `logs/` | Run logs. |

## Math

Baseline (Ramen; notation as in the other experiment READMEs). $s_i = 100\, z_i^\top W$, $p_i = \operatorname{softmax}(s_i)$,
$\hat y_i = \arg\max_c p_{ic}$. Image $i$ writes $(z_i, g_i, H_i)$ into queue $\hat y_i$ with
$g_i = \nabla_\theta H(p_i)|_{\theta_0}$. Retrieval:
$\hat g_i = \frac{1}{|C_i|}\sum_{c}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$, then
$\theta_i = \theta_0 - \eta \operatorname{sign}(\hat g_i)$ with $\eta = 0.01$.

The variant changes only the value: $g_i = \nabla_\theta L(s_i)|_{\theta_0}$. The retrieval weight $e^{-H_j}$ keeps
the entropy.

| $L$ | $L(s)$ | $\partial L / \partial s_c$ |
|---|---|---|
| entropy (Ramen) | $-\sum_c p_c \log p_c$ | $-p_c(\log p_c + H)$ |
| free energy | $-\operatorname{logsumexp}_c s_c$ | $-p_c$ |
| centred free energy | $-\operatorname{logsumexp}_c s_c + \frac1C\sum_c s_c$ | $-(p_c - 1/C)$ |
| pseudo-label CE (reference, known null) | $\mathrm{CE}(s, \hat y)$ | $p_c - \mathbb 1[c=\hat y]$ |
| **oracle** CE (true label $y$) | $\mathrm{CE}(s, y)$ | $p_c - \mathbb 1[c=y]$ |

A step down the free energy raises every logit in proportion to its probability. A true class ranked second is
pushed up, whereas entropy pushes down every class whose $\log p_c < -H$. The top-1 still gains most in logit space.
Because $z$ is unit-norm, raising all logits together turns into moving $z$ toward the mean text embedding. That
direction is the same for every image, and the centred variant removes it. The softmax, and so the prediction, is
unchanged by that shift.

## Stage 1 pass rule (pre-registered 2026-12-03, before the full screen)

Per dataset, on the sample: with $\cos_L$ = the median over images of $\cos(g_L(i), g_{ce}(i))$, a candidate (free
energy, centred free energy) passes the dataset if

1. on zero-shot-wrong images, $\cos_L - \cos_{\text{entropy}} \ge 0.10$, and $\cos_L$ is above the control
   $\cos(g_L(i), g_{ce}(i-1))$ (another image's CE gradient);
2. on zero-shot-right images, $\cos_L \ge 0.50$.

It passes Stage 1 if it passes on at least 2 of the 3 datasets (DomainNet, ImageNet-C 5K, EuroSAT). Reported as
descriptive only: sign agreement, the shared-direction cosine, gradient norms, and own-step fixed/broken counts.

The thresholds were set in the code before the 200-image smoke run. The smoke run only checks the pipeline (oracle
own-step fixes 93 of 98 zero-shot errors, as expected) and the thresholds were not changed after it.

## Results (Stage 1, seed 0, 5,000 random images per dataset)

Run: `screen.py <dataset> --batches 50` (GPU 1: DomainNet; GPU 2: ImageNet-C, then EuroSAT), `screen.py --summary`.
Zero-shot wrong: DomainNet 2,390 of 5,000 (47.8%), ImageNet-C 3,667 (73.3%), EuroSAT 2,599 (52.0%).

Median cos with the oracle true-label CE gradient (control = another image's CE gradient, ≈ 0 everywhere):

| Loss | DN right | DN wrong | IN-C right | IN-C wrong | EuroSAT right | EuroSAT wrong |
|---|---|---|---|---|---|---|
| entropy (Ramen) | +0.991 | −0.364 | +0.959 | −0.115 | +0.973 | −0.253 |
| free energy | +0.425 | −0.050 | +0.401 | +0.058 | +0.292 | +0.097 |
| centred free energy | +0.839 | −0.277 | +0.745 | −0.011 | +0.850 | −0.146 |
| pseudo-label CE | +1.000 | −0.373 | +1.000 | −0.217 | +1.000 | −0.385 |
| **oracle** CE | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 |

Own one-step update (no memory), fixed / broken relative to zero-shot:

| Loss | DomainNet | ImageNet-C | EuroSAT |
|---|---|---|---|
| entropy | 94 / 45 (net +49) | 228 / 84 (+144) | 170 / 157 (+13) |
| free energy | 135 / 153 (−18) | 290 / 287 (+3) | 665 / 456 (+209) |
| centred free energy | 141 / 109 (+32) | 327 / 167 (+160) | 308 / 269 (+39) |
| **oracle** CE | 1,804 / 6 | 2,853 / 17 | 2,419 / 20 |

**Verdict: both fail Stage 1 (0 of 3 datasets each). Stage 2 not run.**
- Free energy fails condition 2 everywhere: right-image alignment falls from 0.96–0.99 to 0.29–0.43. On wrong images
  it moves the median from negative to about zero (−0.05 / +0.06 / +0.10, sign agreement 0.46–0.54 = chance). It
  stops pointing away from the true class but does not point toward it.
- Centred free energy keeps right-image alignment (0.75–0.85). It gains +0.09 / +0.10 / +0.11 on wrong images but
  stays below the control on every dataset (−0.28 / −0.01 / −0.15).

**Why (mechanism, tied to the numbers).** Every label-free loss here has a logit gradient that depends only on $p$.
On a wrong image the top-1 still gets the largest push from free energy ($\partial E/\partial s_c = -p_c$), so the
best it can do is stop pushing the true class down. That matches the measured move to about zero, not to positive.
Its right-image loss comes from the extra non-class-specific component (shared-direction cosine 0.54–0.61 on EuroSAT).
The own-step table shows a trade: free energy fixes more and breaks more. It is net-better only on EuroSAT (+209 vs
+13), the 10-class, one-domain set where a shared direction already helped in `2026-11-30_update_direction`
(`shared_+α`). That EuroSAT observation is post hoc and does not count as a pass.

## Span oracle: can any mix of label-free gradients point to the true class?

**Question (the user's follow-up).** Instead of one loss, mix the label-free gradients per image, e.g.
$a_i\, g_H + b_i\, g_E$, with weights chosen so the stored value stops hurting, or helps, on wrong images. Before
learning such weights, bound what any weights could achieve.

**Math.** Basis at $\theta_0$: $H$ = entropy gradient, $E$ = free-energy gradient, $M = \nabla_\theta \frac1C\sum_c s_c$
($E + M$ = centred free energy), $P$ = gradient of CE toward the zero-shot top-1. **Oracle** $g = \nabla_\theta\,\mathrm{CE}(s, y)$.
For a span $S = \operatorname{span}\{b_1..b_k\}$, with Gram matrix $G_{jl} = \langle b_j, b_l\rangle$ and $c_j = \langle b_j, g\rangle$:
$$\text{bound}_S = \max_{w\in\mathbb R^k} \cos\Big(\sum_j w_j b_j,\ g\Big) = \frac{\lVert \operatorname{proj}_S g\rVert}{\lVert g\rVert} = \frac{\sqrt{c^\top G^{+} c}}{\lVert g\rVert},\qquad w^* = G^{+}c.$$
Weights may be negative, so a sign flip (e.g. maximising entropy) is allowed. The bound is per image, so it is an upper
bound for any mixing rule, learned or not.

**Controls.**
- The other image's span: the basis of image $i-1$, which shares only directions common to all images.
- $k$ random Gaussian directions (chance, about $\sqrt{k/D}$).
- **Wrong-label control** (added after the 200-image smoke run, before the full run): the same bound toward
  $\mathrm{CE}(s, y')$ with $y'$ a random class $\ne y, \hat y$, and with $y'$ = zero-shot's best class
  $\ne y, \hat y$. If the span reaches a wrong class as well as the true one, the class information is in the oracle
  weights $w^*$, not in the gradients, and learning $w$ amounts to learning the label.

**Reading (stated before the run).** On zero-shot-wrong images, a median $\{H,E\}$ bound of at least 0.5 on at least
2 of 3 datasets means learning a mix is worth pursuing. At most 0.2 means dead; in between is inconclusive. Read next
to the wrong-label control.

**Also reported.** The per-image optimal $\{H,E\}$ mix and how often it flips the entropy sign. The best single fixed mix
for all images (the label-free rule). An oracle that uses one mix for right images and one for wrong images. The own
SignSGD step along the per-image optimal mix.

Smoke (200 EuroSAT images, pipeline check): the $\{H\}$ bound equals the screen's median $|\cos|$ (0.364), and the
synthetic tests pass (basis containing $g$ → 1; collinear basis → $|\cos|$; random ≈ $\sqrt{k/D}$).

### Span-oracle results (seed 0, the same 5,000 images per dataset as the screen)

Median best cosine with the gradient toward each target on zero-shot-**wrong** images (DomainNet 2,390 /
ImageNet-C 3,667 / EuroSAT 2,599):

| Span → target | DomainNet | ImageNet-C | EuroSAT |
|---|---|---|---|
| {H} → true class (= \|cos\|) | 0.475 | 0.437 | 0.425 |
| {H,E} → **true class** | **0.609** | **0.556** | **0.553** |
| {H,E} → random wrong class (CONTROL) | 0.675 | 0.678 | 0.648 |
| {H,E} → zero-shot 2nd-choice wrong class (CONTROL) | 0.630 | 0.602 | 0.609 |
| {H,E,M,P} → true class | 0.775 | 0.744 | 0.843 |
| {H,E,M,P} → random wrong class (CONTROL) | 0.782 | 0.799 | 0.845 |
| {H,E} of another image → true class | 0.174 | 0.126 | 0.170 |
| 2 random directions | 0.006 | 0.006 | 0.006 |

On zero-shot-right images {H,E} reaches 0.97–0.99 (entropy alone 0.96–0.99).

| | DomainNet | ImageNet-C | EuroSAT |
|---|---|---|---|
| optimal {H,E} mix flips the entropy sign: right images | 6 of 2,610 (0.2%) | 6 of 1,333 (0.5%) | 24 of 2,401 (1.0%) |
| ... wrong images | 1,771 of 2,390 (74.1%) | 2,135 of 3,667 (58.2%) | 1,766 of 2,599 (67.9%) |
| best single fixed mix for all images: right / wrong | 0.990 / −0.363 | 0.847 / −0.059 | 0.966 / −0.233 |
| ORACLE one mix per group (knows right/wrong): wrong | +0.367 | +0.133 | +0.277 |
| own step, per-image optimal {H,E}: fixed / broken | 360 / 34 | 470 / 73 | 981 / 135 |
| own step, per-image optimal {H,E,M,P}: fixed / broken | 698 / 6 | 903 / 17 | 1,732 / 20 |
| own step, oracle CE: fixed / broken | 1,804 / 6 | 2,853 / 17 | 2,419 / 20 |

**Verdict.** The rule stated before the run reads "worth pursuing" (0.61 / 0.56 / 0.55 ≥ 0.5 on 3 of 3), but **the
wrong-label control overturns it**. The same spans reach a random wrong class better (0.68 / 0.68 / 0.65) than the true
class, on every dataset and every span. These gradients hold no information that singles out the true class; the
oracle weights $w^*$ supply it. **Learning mixing weights from label-free signals is dead.**

**Why.** Most of the {H,E} bound is the entropy gradient with its sign flipped ({H} alone already gives 0.43–0.48).
The optimal mix on wrong images sits at 160–180° (minus entropy, a bit of free energy). Maximising entropy pushes the
wrong top-1 down and every other class up, so it moves about equally toward the true class and toward any other wrong
class. That is "undo the confident mistake", not "go to the right class". A rule that does it must know which images
are wrong: no single fixed mix helps (it stays at entropy on DomainNet and EuroSAT). With a perfect right/wrong
detector, one mix per group reaches only +0.37 / +0.13 / +0.28 on wrong images. Even per-image oracle weights fix only
20% (DN), 16% (IN-C) and 41% (EuroSAT) as many images as the true-label step.

**Link to "stop adapting when the model goes wrong".** Stopping (no step) gives cosine 0. The best "reverse when wrong"
rule gives the per-group oracle above. Both need a detector of wrong images. The gain is then bounded by the detector,
not by the loss mix. The next decisive check is offline: how many of Ramen's broken flips a label-free signal can
catch without also blocking its fixed flips.
