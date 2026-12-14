"""Markdown cells of 01_same_step.ipynb (header, math, section notes, interpretation, glossary)."""

HEADER = r"""# Where does Ramen's true-class lift come from: the image's own re-encoding, or its own retrieved step?

**Question.** `2026-12-10_wrong_alignment` found that on zero-shot-wrong images, Ramen's logit change lifts the true
class above the other classes after removing every rank and class effect: median true-class percentile of the
image-specific part $Q^{(2)}$ 0.92 ImageNet-C, 0.81 DomainNet, 0.89 EuroSAT (chance 0.5). Is that information carried
by the *step* (the gradient $\hat g_i$ Ramen retrieves for image $i$), or would any Ramen-like step produce it, because
each image goes through the adapted LayerNorms with its own activations (**re-encoding**)?

**Hypotheses (pre-registered in `README.md` before any run).** R0 (metric sanity): a random sign step keeps
≤ 25% of the lift. R1 (main): a step shared by the whole batch keeps ≥ 75% ⇒ mostly re-encoding, ≤ 25% ⇒ mostly
retrieval, otherwise both. R2 (support): another image's step, same thresholds. My prediction was "both" on
ImageNet-C and DomainNet and "mostly retrieval" on EuroSAT. **Post hoc**, after seeing R1/R2: a continuous version of the
share, and the shuffled arm split by whether the borrowed step came from the same domain (section 6).

**What each arm does.** The memory is filled exactly as in Ramen, so $\hat g_i$ is Ramen's. Each batch is predicted once
per arm, always starting from $\theta_0$; only the step differs.

| Arm | Step | Keeps |
|---|---|---|
| `ramen` | the image's own $\eta\operatorname{sign}(\hat g_i)$ | everything (must equal Ramen on 100.00%) |
| `batch_mean` | $\eta\operatorname{sign}$ of the batch mean of $\hat g$, the same for all 100 images | a generic Ramen direction |
| `shuffled` | $\eta\operatorname{sign}(\hat g_{i-1})$, the step of the previous image in the batch | a Ramen step retrieved for a different image |
| `random` | $\eta\operatorname{sign}(\xi_i)$, $\xi_i\sim\mathcal N(0,I)$ | the step size only |

All four arms are label-free; only the read-out uses labels.

**Data.** Seed-0 mixed streams, batch 100. Batches mix corruptions / domains. ImageNet-C 5K: 75,000 images
(15 corruptions × 5,000, 1,000 classes, ViT-B/16). DomainNet: 596,006 images (6 domains, 345 classes, ViT-B/32).
EuroSAT: 27,000 images (1 domain, 10 classes, ViT-B/16). Configs `cfg/<dataset>/Ramen.yaml` unchanged.

**Seeds.** Seed 0 only. A seed changes the stream order, which changes both what is in memory and which images share a
batch. Results are descriptive (single seed).

**How it was produced.** `bash queue.sh`: `python run_same_step.py ImageNetC5K,EuroSAT` on GPU 0 and
`python run_same_step.py DomainNet` on GPU 1 (A5000, 15 + 4 + 60 min, peak 13.5 GB). Outputs:
`results/<prefix>_samestep{.pkl,_p0.npy,_p_<arm>.npy}`. Analysis (CPU, ~4 min): `ArmAnalysis(ds).compute()`, cached in
`results/<prefix>_samestep_analysis.pkl`. Everything is computed from this run's $p^0$ and arms, never mixed with the
October 3090 cache (the servers are not bitwise equal).

**What counts as a result.** The pre-registered rules R0–R2 on the share $s$. Accuracy differences are descriptive, against
the noise floor (ImageNet-C 0.54, DomainNet 0.11, EuroSAT 1.51).

**How to read.** 1 setup · 2 data · 3 sanity · 4 pre-registered result · 5 accuracy · 6 post-hoc checks ·
7 interpretation · 8 glossary."""

MATH = r"""## Method: mathematical formulation

**Ramen** (notation of `references/ramen.md`). Image $x_i$, zero-shot feature $z_i$, $p^0_i = \operatorname{softmax}(100\,z_i^\top W)$,
$\hat y_i = \arg\max_c p^0_{ic}$, $g_i = \nabla_\theta H_i|_{\theta_0}$ written to queue $\mathcal M_{\hat y_i}$;
$$\hat g_i = \frac{1}{|C_i|}\sum_{c \in C_i}\sum_{j \in \mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j,\qquad
\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i),\qquad p^{\text{ramen}}_i = \operatorname{softmax}\big(100\,z_i(\theta_i)^\top W\big),$$
then reset to $\theta_0$.

**Arms.** Only the step changes; the memory, $\hat g_i$ and $\theta_0$ are Ramen's. For batch $\mathcal B$ ($|\mathcal B| = B = 100$, stream order):
$$\theta^a_i = \theta_0 - \eta\operatorname{sign}(u^a_i),\qquad
u^{\text{ramen}}_i = \hat g_i,\quad u^{\text{batch\_mean}}_i = \tfrac1B\textstyle\sum_{b\in\mathcal B}\hat g_b,\quad
u^{\text{shuffled}}_i = \hat g_{\sigma(i)},\ \sigma(i) = i - 1 \bmod B,\quad u^{\text{random}}_i = \xi_i\sim\mathcal N(0, I_D).$$
$p^a_i = \operatorname{softmax}(100\,z_i(\theta^a_i)^\top W)$: every arm is evaluated with image $i$'s own forward pass. That is
the re-encoding: the same $\theta$ changes the features of different images differently.

**Decomposition** (unchanged from `2026-12-10_wrong_alignment`, re-estimated per arm). Centred log-probabilities
$\tilde x = x - \frac1C\sum_c x_c$; $\Delta^a_i = \widetilde{\log p^a_i} - \widetilde{\log p^0_i}$;
$$\Delta^a_{ic} = \underbrace{f^a_{d_i}(r^0_i(c))}_{F^a_{ic}\ \text{rank effect}} + \underbrace{G^a_{d_i c}}_{\text{class offset}} + Q^{(2),a}_{ic},$$
$f^a_d(r)$ = domain mean of the change at zero-shot rank $r$; $G^a_{dc}$ = domain mean of what is left for class $c$.
Top-1 bonus $= f^a(1) - f^a(2)$ (image-weighted over domains).

**Read-outs (ORACLE: they use the true label $y_i$; description only).** On W (zero-shot-wrong images):
$\pi_i(v) = \frac{1}{C-1}\#\{c\ne y_i: v_c < v_{y_i}\}$ (true-class percentile, 0.5 = chance), $M_i(v) = v_{y_i} - v_{\hat y_i}$ (margin change).
Share of Ramen's lift kept by arm $a$ (pre-registered):
$$s_a = \frac{\operatorname{median}_{W}\pi(Q^{(2),a}) - 0.5}{\operatorname{median}_{W}\pi(Q^{(2),\text{ramen}}) - 0.5}.$$

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $\eta$ | SignSGD step | `lr` in `cfg/<ds>/Ramen.yaml` | 0.01 |
| $D$ | adapted LayerNorm parameters | — | 39,936 (ViT-B/16), 19,968 (ViT-B/32) |
| $u^a$ | arm direction | `ss_methods.{RamenStep, BatchMeanStep, ShuffledStep, RandomStep}.direction` | — |
| $\xi_i$ | random direction | `RandomStep(seed=0)` | fixed generator |
| $f^a, G^a, Q^{(2),a}$ | decomposition | `wa_decompose.LogitDecomposition.rank_control_table` | — |
| $s_a$ | share | `ss_analysis.share` | — |"""

SEC2 = """## 2. The data the code ran on
W = zero-shot-wrong images (the argmax of this run's $p^0$ ≠ true label), the subject of the share."""

SEC3 = """## 3. Sanity check
Arm `ramen` must equal the prediction Ramen itself returned in the same run, on 100.00% of images (`SameStepExperiment.sanity_check`).
A shared or random step must not make every arm look the same, which R0 checks on the metric side."""

SEC4 = """## 4. Pre-registered result: how much of the lift survives without the image's own step
Dot = median true-class percentile of $Q^{(2)}$ on W; $s$ = share of Ramen's lift above chance.
On EuroSAT (10 classes) π can only take the values $k/9$, so the median saturates at 8/9 = 0.889 for three arms (see section 6)."""

SEC5 = """## 5. Accuracy per arm (descriptive)
Domain-averaged accuracy minus Ramen's, against the noise floor (shaded). Fixed / broken are counted against zero-shot."""

SEC6 = """## 6. Post-hoc checks (decided after seeing section 4)
**6a. A continuous share.** The mean of π and the mean margin change $M(Q^{(2)})$, which do not saturate on EuroSAT."""

SEC6B = """**6b. Does a step from the same domain do as well as the image's own?** Batches mix domains, so `shuffled` borrows a
step from an image of the same domain only by chance (6.8% of W on ImageNet-C, 22.5% on DomainNet). Below, W is split by
the partner's domain. Ramen's median is taken on the *same images* so the share compares like with like.
The accuracy column is over all images of each group (right and wrong)."""

INTERPRETATION = """## 7. Interpretation

**What the numbers say.**
- **R0 passes:** a random sign step of the same size keeps 3–14% of the lift (median share 0.07 / 0.03 / 0.14; on the mean
  0.05 / 0.02 / 0.03). The metric does not credit any perturbation.
- **R1: mostly re-encoding on all three datasets.** One step shared by all 100 images of a mixed batch keeps 0.88
  (ImageNet-C), 0.82 (DomainNet) and 1.00 (EuroSAT, saturated; 0.91 on the mean) of the true-class lift. My prediction
  ("both" / "mostly retrieval on EuroSAT") was wrong. The lift does not need the image's own retrieved gradient: the image's own
  forward pass turns a generic Ramen direction into an image-specific change that favours the true class.
- **R2: mostly re-encoding on ImageNet-C (0.77) and EuroSAT (1.00), "both" on DomainNet (0.68).** A step retrieved for one other
  image keeps less than the batch mean does. The batch mean averages out the idiosyncratic part of single steps.
- **What image-specific retrieval adds is mostly the domain (post hoc, 6b).** A step borrowed from an image of the
  *same* domain keeps 0.95 (ImageNet-C, 3,691 images) and 0.92 (DomainNet, 63,317 images) of the lift on the same images.
  On ImageNet-C it costs only −0.10 points of accuracy on those images. A step from *another* domain keeps 0.75 / 0.59 and
  costs −3.53 / −1.28 points.
- **Retrieval drives the top-1 bonus.** The bonus that confirms the zero-shot class shrinks from +0.26 / +0.84 / +1.42
  (own step) to +0.18 / +0.21 / +0.52 (batch mean). Self-retrieval (the image's neighbours were filed under its own
  zero-shot class) is what makes the step reinforce its own prediction.
- **Accuracy:** a shared step costs −2.29 (ImageNet-C) and −0.88 (DomainNet), both beyond the noise floor. So retrieval
  matters for accuracy there, and per 6b mainly through domain matching. On EuroSAT the batch mean is **+2.46** above Ramen
  (floor 1.51; 5,930 fixed vs 4,962; 1,379 broken vs 1,074). This is single-seed and exploratory.

**What they do not say.**
- *Why* re-encoding favours the true class is not measured. One reading: a step in the typical Ramen direction undoes part
  of the shift in normalisation statistics that the corruption or domain caused, and the image content then speaks for itself.
  This is a hypothesis.
- The share is a statement about the *direction* of the lift (π), not its size. The margin $M(Q^{(2)})$ keeps less:
  0.64 / 0.55 / 0.82 of Ramen's for the batch mean. The own step makes the lift larger, but not more true-class-specific.
- 6b is post hoc and the same-domain pairs are not a random subset (they come from where domains cluster in a batch).
  Their share uses Ramen's median on the same images, which controls for that only partly.
- One seed; the EuroSAT +2.46 needs seeds 0–4 before it means anything (EuroSAT is the noisiest dataset).

**Next step.** Two options:
1. (cheap, label-free) A **domain-shared step**: replace $\\hat g_i$ by the mean of $\\hat g$ over recent images that retrieve
   from the same neighbourhood, or by a per-batch mean on a domain-sorted stream. Seeds 0–4 on EuroSAT for the batch-mean
   arm first, since that is the only gain above a floor here.
2. The accuracy loss of a *cross-domain* step says that what Ramen's retrieval contributes is domain identification. That
   fits the earlier domain-oracle result, where text-embedding weights helped with the true domain."""

GLOSSARY = """## 8. Glossary

| Term | Meaning |
|---|---|
| zero-shot wrong (W) | images whose zero-shot argmax ≠ true label |
| fixed / broken | zero-shot wrong → arm right / zero-shot right → arm wrong |
| $\\hat g_i$ | Ramen's retrieved gradient for image $i$ (weighted sum of stored entropy gradients of its neighbours) |
| arm | one way of choosing the step; all arms start from $\\theta_0$ and use the image's own forward pass |
| re-encoding | the same parameter change alters each image's features differently, because each image has its own activations |
| retrieval | which stored gradients an image's step is built from |
| $\\Delta$ | exact change of the centred log-probabilities caused by a step |
| rank effect $F$ / top-1 bonus | average change of the class at each zero-shot rank; $f(1) - f(2)$ |
| class offset $G$ | what a class gains in every image of a domain beyond its rank |
| image-specific $Q^{(2)}$ | Δ − F − G |
| $\\pi$ | true-class percentile in a change vector (0.5 = chance); uses labels |
| share $s$ | (median π of an arm − 0.5) / (median π of Ramen − 0.5) on W |
| partner | the image whose step `shuffled` borrows (previous image in the batch) |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| post hoc / exploratory | defined after seeing results; can suggest, not confirm |"""
