"""Markdown cells of 01_dlae_boundary.ipynb (header, math, section notes, interpretation, glossary)."""

HEADER = r"""# Which images sit on a class boundary after Ramen adapts? (DLAE's rule)

**Question.** After Ramen's per-sample step, split the test images into *boundary points* and *interior points*
with DLAE's test (Wu et al., CVPR 2026, "Dynamic Logits Adjustment and Exploration for TTA in VLMs"). Then: does the
split locate Ramen's errors, does it add anything over a plain small-margin test, and does adaptation move images
off the boundary?

**DLAE's rule, in one line.** DLAE rescales every class logit by a factor that shrinks classes the stream has predicted
often (*dynamic logit adjustment*, DLA). An image whose top-1 class **changes** under that rescaling is a boundary
point (DLAE's `doubt` flag). Its two candidate classes are Ramen's prediction and DLA's alternative. The rule is taken from DLAE's
released code (`utils.get_clip_logits`, `main_dlae.run_test_dlae`), because the paper PDF could not be fetched.

**Hypotheses (pre-registered in `README.md` before any number was computed; seed 0, main α).**
H1: Ramen's error rate on boundary points ≥ 2× its rate on interior points, every dataset.
H2: boundary points have a higher Ramen error rate than the same number of smallest-margin images, ≥ 4 of 5 datasets.
H3: fewer boundary points under Ramen's logits than under the zero-shot logits, every dataset.
E1 (exploratory): predicting with DLA's alternative class beats Ramen by more than the noise floor.

**Why this test.** It costs no GPU run. The October 3090 cache stores Ramen's adapted image feature for every image
(the one its final prediction is made from), and the text head is cached. So Ramen's exact adapted logits are
$100\,\tilde z_i^\top w_c$, and DLAE's rule can be replayed over the stream on top of them.

| Selection | What it is | Uses true labels? |
|---|---|---|
| DLAE boundary | top-1 flips under DLA of Ramen's logits | no |
| interior | the rest | no |
| margin-matched (control) | same count, smallest top-1 − top-2 logit margin | no |
| random-matched (control) | same count, uniform at random | no |
| read-outs: error rate, fixed / broken, who is right | | **yes (oracle, description only)** |
| E1: DLA's alternative as the prediction | | no |

**Data.** Seed-0 mixed streams, batch 100, configs `cfg/<dataset>/Ramen.yaml` unchanged: CIFAR-10-C (150,000 images,
15 corruptions × 10,000, 10 classes, ViT-B/32), CIFAR-100-C (150,000, 100 classes, ViT-B/16), ImageNet-C 5K (75,000,
15 × 5,000, 1,000 classes, ViT-B/16), DomainNet (596,006, 6 domains, 345 classes, ViT-B/32), EuroSAT (27,000,
1 domain, 10 classes, ViT-B/16).

**Seeds.** Seed 0 only (a seed sets the stream order). DLAE's state is causal, so the stream order matters.
H1–H3 are descriptive claims about this stream. E1 would need seeds 0–4 before it counts.

**How it was produced.** `python run_boundary.py CIFAR10C,CIFAR100C,ImageNetC5K,DomainNet,EuroSAT` (GPU only for the
fp16 matmul that reproduces the logits; under 10 min in total). Outputs: `results/<ds>_s0_a<α>.pkl`, one row per image.

**What counts as a result.** The pre-registered rules (section 4). For E1, a gain over Ramen above the noise floor
(CIFAR-10-C 0.31, CIFAR-100-C 0.21, ImageNet-C 0.54, DomainNet 0.11, EuroSAT 1.51).

**How to read this notebook.** 1 setup · 2 data · 3 sanity check · 4 hypotheses · 5 where the boundary points come
from (classes, margins, κ, domains, stream) · 6 α sweep · 7 E1 · 8 interpretation · 9 glossary.
"""

MATH = r"""## Method: mathematical formulation

**Notation** (Ramen's, `references/ramen.md`). Stream position $i = 1,\dots,N$. $\tilde z_i$ = Ramen's adapted,
normalised feature of $x_i$ (after its one SignSGD step on the LayerNorm affine parameters, before the reset). $w_c$ =
text embedding of class $c \in \{1,\dots,C\}$.
$$s_{ic} = 100\,\tilde z_i^\top w_c,\qquad \hat y^R_i = \arg\max_c s_{ic},\qquad p_i = \operatorname{softmax}(s_i).$$
Ramen itself is unchanged: write $(z_i, g_i, H_i)$ to queue $\mathcal M_{\hat y_i}$, retrieve
$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}} g_j$,
$\theta_i = \theta_0 - \eta\operatorname{sign}\hat g_i$, predict with $\theta_i$. Everything below runs **after** that,
on $s_i$. The "before adaptation" reference applies the same rule to the zero-shot logits $s^0_{ic} = 100\,z_i^\top w_c$.

**DLAE state** (label-free, causal), as initialised in DLAE: $n_c(1) = 1$, $n(1) = C$, $m_c(1) = 0$, $k_c(1) = 0$.

**Dynamic logit adjustment** (DLAE `logits_adjustment`, `exp_decay`):
$$\pi_c(i) = \frac{n_c(i)}{n(i)},\qquad \delta_i = p_{i,\hat y^R_i} - m_{\hat y^R_i}(i),\qquad
s'_{ic} = s_{ic}\,\exp\!\big(-\alpha\,(1-\delta_i)\,\pi_c(i)\big),\qquad \hat y'_i = \arg\max_c s'_{ic}.$$

**Boundary point** (DLAE `doubt`): $\;b_i = \mathbb 1[\hat y'_i \neq \hat y^R_i]$. Interior: $b_i = 0$.

Write $a_i = \alpha(1-\delta_i)$ and $\hat y = \hat y^R_i$. Since every $s_{ic} > 0$, $b_i = 1$ exactly when some class
$c$ satisfies $s_{ic}e^{-a_i\pi_c} > s_{i\hat y}e^{-a_i\pi_{\hat y}}$, i.e.
$$s_{i\hat y} - s_{ic} \;<\; s_{i\hat y}\big(1 - e^{-a_i(\pi_{\hat y} - \pi_c)}\big)
\;\approx\; s_{i\hat y}\,a_i\,(\pi_{\hat y} - \pi_c).$$
It is a margin test whose threshold grows
with how much more often Ramen's class has been predicted than the competitor, and with how unconfident the image is
relative to its class's running mean.

**State update** with the adjusted prediction (as DLAE): $n_{\hat y'_i} \mathrel{+}= 1$, $n \mathrel{+}= 1$,
$m_{\hat y'_i} \leftarrow (k_{\hat y'_i} m_{\hat y'_i} + p'_{i,\hat y'_i})/(k_{\hat y'_i} + 1)$, $k_{\hat y'_i} \mathrel{+}= 1$,
$p'_i = \operatorname{softmax}(s'_i)$.

**Semantic consistency** of a boundary point: $\kappa_i = \cos(w_{\hat y^R_i}, w_{\hat y'_i})$. DLAE uses it in its cache score
$H\,e^{-\alpha_1\kappa}$. Here it is a descriptor only.

**Controls**, with $n_b = \sum_i b_i$: margin-matched $M$ = the $n_b$ images with the smallest $s_{i(1)} - s_{i(2)}$; random-matched
$R$ = $n_b$ images uniform at random (numpy seed 0).

**Read-outs (oracle: $y_i$ is the true label, description only).** Error rate $\Pr[\hat y^R_i \ne y_i \mid \text{set}]$;
outcome vs zero-shot (fixed: $\hat y^0_i \ne y_i = \hat y^R_i$; broken: $\hat y^0_i = y_i \ne \hat y^R_i$; both right; both wrong).
**E1:** accuracy of $\hat y'_i$ minus accuracy of $\hat y^R_i$ (domain-averaged), label-free.

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $\alpha$ | adjustment strength | `DynamicLogitAdjustment(alpha=…)` | 0.8 ImageNet-C (DLAE `imagenet.yaml`), 1.0 elsewhere (DLAE `eurosat.yaml`) |
| $\pi_c$ | running prediction share | `.count / .total` | init 1 / C |
| $m_c$ | running mean adjusted confidence | `.conf_mean` | init 0 |
| $\delta_i$ | confidence vs class mean | `r_delta` | — |
| $b_i$ | boundary flag | `r_boundary` (`z_boundary` before adaptation) | — |
| $\hat y'_i$ | DLA's alternative | `r_pred_adj` | — |
| $\kappa_i$ | text similarity of the pair | `r_kappa` | — |
"""

SEC2 = """## 2. The data the code ran on

Accuracy columns are domain-averaged, counts are pooled. These are the cached seed-0 runs (October 3090 cache)."""

SEC3 = """## 3. Sanity check

The logits are rebuilt from cached fp16 features and must reproduce the cached predictions (pre-registered gate:
≥ 99.9%). They are computed as the model did: fp16 matmul in batches of 100. In fp32, 0.3–0.6% of images disagree,
because fp16 rounding (0.016 at a logit of 30) ties or swaps the top two classes. The port of DLAE's rule was checked
against a line-by-line torch transcription of DLAE's code on the first 3,000 images of every dataset, for both logit
sources: identical (unadjusted, adjusted) predictions on 3,000 of 3,000 (`run_boundary.py --smoke`)."""

SEC4 = """## 4. Hypotheses

Verdicts against the pre-registered rules (H2's rule says "≥ 4 of 5 datasets")."""

SEC4B = """Ramen's error rate in each set. *Share of all Ramen errors* is the recall: how many of Ramen's errors the set catches."""

SEC4C = """Context for H2: AUROC of the continuous score −margin and of the binary DLAE flag for predicting a Ramen error over all
images. A flag that marks few images has an AUROC near 0.5 even when it is precise, so compare precision at equal count
(the table above), not these AUROCs, between the two."""

SEC4D = """**H3 and the outcome of adaptation.** Boundary status before (zero-shot logits) and after (Ramen's logits), same
rule and α:"""

SEC4E = """Outcome of adaptation by group. *Enrichment* = share of boundary points within the outcome ÷ share overall
(> 1: boundary points are over-represented)."""

SEC5 = """## 5. Where boundary points come from

**Which classes.** $C\\cdot\\pi$ = how often the class has been predicted relative to uniform (1 = uniform rate).
DLA shrinks over-predicted classes, so boundary points are images assigned to an over-predicted class
with a small margin to a less-predicted one."""

SEC5B = """**Who is right on a boundary point**: Ramen's class, DLA's alternative, or neither (true label = oracle read-out)."""

SEC5C = """**Semantic consistency κ** (text cosine of the two classes), boundary points split into tertiles per dataset."""

SEC5D = """**Most common boundary pairs** (Ramen's class → DLA's alternative)."""

SEC5E = """**Per domain.**"""

SEC6 = """## 6. α sweep (descriptive)

Pre-registered α ringed. Larger α = stronger prior correction = more boundary points."""

SEC7 = """## 7. Exploratory E1: predict with DLA's alternative

Label-free. Changes only boundary points (by definition). Against the noise floor."""

INTERP = """## 8. Interpretation

**What DLAE's rule picks out after adaptation.** A small set: 1.1% of ImageNet-C (827 of 75,000), 2.0% of DomainNet
(11,804 of 596,006), 4.0% / 4.5% of CIFAR-10-C / CIFAR-100-C, and 20.3% of EuroSAT (5,484 of 27,000). These are images
with a tiny margin (median 0.02–0.34 logit vs 0.9–3.1 inside), predicted as a class the stream already over-predicts
(median $C\\pi$ 1.1–3.3 vs 0.8–1.0 for the alternative), and less confident than that class's running mean
(median $\\delta$ −0.17 to −0.43). In other words, they are low-confidence members of sink classes. 71% of DomainNet's
boundary points are quickdraw images, mostly ones filed as *squiggle*.

**H1 fails (3 of 5).** Ramen is wrong on 75–93% of boundary points on every dataset. The ratio to interior points is
2.97× / 2.86× / 2.09× on CIFAR-10-C / EuroSAT / DomainNet, but only 1.71× / 1.36× on CIFAR-100-C / ImageNet-C. On those
two datasets the interior error rate is already 52% / 67%, so a 2× ratio was impossible (100 / 67 = 1.5): the rule
was badly posed for high-error datasets, and it still fails as written. More important, **boundary points hold few of
Ramen's errors**: 1.5% (ImageNet-C), 4.1% (DomainNet), 7.4–10.9% (CIFAR), 42% (EuroSAT). Most of Ramen's errors are
confident, interior errors, so they cannot be found by a boundary test.

**H2 passes (5 of 5).** Ramen's error rate on DLAE boundary points is 5–15 points higher than on the same number of
smallest-margin images (e.g. EuroSAT 77.5% vs 62.9%, CIFAR-10-C 75.4% vs 66.5%). The class-frequency term adds
something: among equally uncertain images, those filed under an over-predicted class are wrong more often. As a ranking
over *all* images, though, plain −margin is far better (AUROC 0.74–0.84 vs 0.51–0.67 for the binary flag), because the
flag covers only a few percent of images.

**H3 passes (5 of 5).** Ramen's logits have 32% (EuroSAT) to 72% (ImageNet-C) fewer boundary points than the zero-shot
logits under the same rule. This is churn, not just removal: e.g. DomainNet 31,973 leave and 9,271 join. A plausible
mechanism is that Ramen sharpens the logits (median $a_i > 0$ in `2026-12-10_wrong_alignment`), which widens margins.
That is a hypothesis: margins before vs after were not compared here.

**Boundary points are where Ramen breaks images.** Ramen's broken images (zero-shot right → Ramen wrong) are
over-represented among boundary points by 1.4× (ImageNet-C) to 4.3× (CIFAR-10-C). On EuroSAT, 667 of its 1,075 broken
images (62%) are boundary points. Images both models get right are almost absent (enrichment 0.07–0.19).

**On a boundary point DLA's alternative is right more often than Ramen**, on every dataset (EuroSAT 43.2% vs 22.5%,
CIFAR-10-C 36.1% vs 24.6%, DomainNet 12.5% vs 6.9%). But on the large label spaces neither is right on 68–81%, and the
alternative is the runner-up 69–90% of the time. EuroSAT's *Highway or Road → Sea or Lake* pair has 428 images:
Ramen right on 0, the alternative right on 403.

**E1 (exploratory, one seed).** Predicting with DLA's alternative beats Ramen above the floor on CIFAR-10-C (+0.45),
CIFAR-100-C (+0.47) and EuroSAT (+4.20), and is null on ImageNet-C (+0.06) and DomainNet (+0.08). This is an output
prior correction, a known direction in this repo: pc helps on CIFAR / EuroSAT and fails on large label spaces and on
ImageNet-R/A/Sketch. So E1 most likely re-finds pc rather than adding to it. The gain grows with α up to 3.2 everywhere,
and α was not tuned (the larger values are post hoc).

**Caveats.** Seed 0 only. The DLAE state is driven by Ramen's logits, not by DLAE's own adapted text head. On
ImageNet-C, 66 of the 827 boundary points (8%) come from duplicate class names (*missile*, *sunglasses*), which have
identical text embeddings and therefore tie exactly. The read-outs use true labels for description only.

**Not adapting boundary points does not help (read off the outcome table, post hoc).** Keeping the zero-shot prediction
on boundary points would gain broken − fixed images: +278 (CIFAR-10-C, +0.19 pooled), +142 (CIFAR-100-C), −5
(ImageNet-C), +167 (DomainNet, +0.03), −110 (EuroSAT). All are below the floors. Boundary points hold many broken
images but almost as many fixed ones, as with the confidence gates already in the dead-end list.

**Next step.** Compare E1 with the existing prior-correction baseline on the same caches. If DLA ≈ pc, stop. If it adds
to pc, run seeds 0–4 pre-registered at the DLAE α."""

GLOSSARY = r"""## 9. Glossary

| Term | Meaning |
|---|---|
| DLAE | Dynamic Logits Adjustment and Exploration (Wu et al., CVPR 2026), a VLM TTA method with a text residual, a positive cache and the two parts below |
| DLA | dynamic logit adjustment: multiply class logits by $e^{-\alpha(1-\delta)\pi_c}$, shrinking often-predicted classes |
| boundary point | image whose top-1 class changes under DLA (DLAE's `doubt` flag); in DLAE these go to an exploratory cache |
| interior point | not a boundary point |
| $\pi_c$ | running share of the stream assigned to class $c$ (with +1 smoothing) |
| $\delta_i$ | image confidence minus the running mean confidence of its class; negative = less sure than usual |
| κ | text-embedding cosine of the two classes of a boundary point (DLAE's "semantic consistency") |
| margin | top-1 minus top-2 logit of Ramen's adapted logits (logit = 100·cos) |
| margin-matched / random-matched | controls with the same number of images as the boundary set |
| fixed / broken | zero-shot wrong → Ramen right / zero-shot right → Ramen wrong |
| sink / over-predicted class | class predicted far more often than its true frequency ($C\pi \gg 1$) |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| oracle | uses true labels; here only for describing, never for selecting |
| E1 | exploratory: use DLA's alternative as the prediction |
"""
