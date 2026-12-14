# Why Ramen's step is not aligned with the true-label gradient on wrong images (2026-12-10)

**Question.** On images zero-shot gets wrong, Ramen's sign step is almost orthogonal to the true-label CE gradient
(median cos +0.020 ImageNet-C, −0.002 DomainNet, below the other-image control; `2026-11-18_grad_alignment`).
*What in Ramen's actual effect on the logits makes it so?* Three candidate parts of the logit change:
(S) **sharpening** of the image's own zero-shot logits (more confident in whatever zero-shot predicts, which
confirms the error), (B) a **shared shift** common to every image of a domain, (R) an **image-specific residual**.

Offline, no GPU, seed 0, from the October 3090 cache (internally consistent: the `ga_probe` run equals Ramen on every
image). Labels and domain ids are used only to describe. Nothing in `src/`, `cfg/`, the shared harness or earlier
folders is edited.

## Pre-registration (written 2026-12-10, before any number of this analysis was computed)

### Math

Ramen notation (`.claude/skills/ramen-experiment/references/ramen.md`). For image $i$: zero-shot logits
$s^0_i = \log p^0_i$ (cached NoAdapt softmax), Ramen's adapted logits $s^1_i = \log p^1_i$ (cached Ramen softmax), both
defined up to a per-image constant, which every quantity below ignores. $\tilde x = x - \tfrac1C\sum_c x_c$ (centring
over classes). $\hat y_i = \arg\max_c s^0_{ic}$, $y_i$ the true label (**oracle**, description only), $d_i$ the domain
(corruption / DomainNet domain; **oracle** domain id, description only; EuroSAT has one domain).

Logit change and its three parts (exact, additive):
$$\Delta_i = \tilde s^1_i - \tilde s^0_i = \underbrace{a_i\,\tilde s^0_i}_{S_i\ \text{sharpening}}
+ \underbrace{B_{d_i}}_{\text{shared}} + \underbrace{R_i}_{\text{residual}},\qquad
a_i = \frac{\langle \Delta_i, \tilde s^0_i\rangle}{\lVert \tilde s^0_i\rVert^2},\qquad
B_d = \frac{1}{n_d}\sum_{j: d_j = d} (\Delta_j - S_j).$$
$a_i > 0$ means Ramen multiplies the zero-shot logits by $1 + a_i$ (a lower temperature); $a_i$ and $S_i$ are label-free.

Read-outs (linear in $v$, so they split exactly over $S, B, R$):
- **Alignment gain** $A_i(v) = v_{y_i} - \sum_c p^0_{ic} v_c$ = the first-order *decrease* of the true-label CE loss
  caused by the logit change $v$. Link to the probe: to first order $\Delta_i \approx -\eta J_i \operatorname{sign}\hat g_i$
  ($J_i$ = Jacobian of the logits w.r.t. $\theta$), so $A_i(\Delta_i) \approx \eta\sqrt D\,\lVert g^{CE}_i\rVert
  \cos(\operatorname{sign}\hat g_i, g^{CE}_i)$, the quantity that was "≈ 0 on wrong images".
- **Margin change** $M_i(v) = v_{y_i} - v_{\hat y_i}$ (zero-shot-wrong images; a fix needs $s^1_{y} > \max_c s^1_c$).
- **True-class percentile** $\pi_i(v) = \frac{1}{C-1}\#\{c \ne y_i : v_c < v_{y_i}\}$: how the true class ranks in
  the change, 0.5 = chance (no image-specific information about $y_i$).

### Hypotheses (seed 0; ImageNet-C 5K, DomainNet, EuroSAT; W = zero-shot-wrong images)

- **P0 (gate: the logit view explains the cosine).** Spearman $\rho\big(A_i(\Delta_i),\ \lVert g^{CE}_i\rVert\cos_{\text{step},i}\big)
  \ge 0.6$ on W, per dataset. Where it fails, P2–P5 are not used to explain the parameter-space cosine.
- **P1 (Ramen sharpens).** Median $a_i > 0$ over all images, every dataset.
- **P2 (sharpening works against wrong images).** On W, median $A_i(S_i) < 0$, every dataset; on zero-shot-right
  images median $A_i(S_i) > 0$.
- **P3 (no image-specific redirection on large label spaces).** On W, median $\pi_i(R_i) \in [0.45, 0.55]$ on
  ImageNet-C and DomainNet; $> 0.55$ on EuroSAT.
- **P4 (the shared shift is what is left).** On W, median $A_i(B_{d_i}) > 0$ on ImageNet-C and DomainNet.
- **P5 (sharpening is as large as the net effect).** On W, $|\text{median } A_i(S_i)| \ge |\text{median } A_i(\Delta_i)|$
  on ImageNet-C and DomainNet.

Descriptive (no rule): the same read-outs by outcome (fixed / broken / both wrong / both right), by the zero-shot rank
of $y_i$ (2, 3–5, 6–20, > 20), for sink errors on ImageNet-C (prediction in the domain's 10 most-predicted classes,
`2026-12-06_imagenet_hubness` definition), and the share of $\lVert\Delta_i\rVert^2$ per part.

**Exploratory E1 (label-free, post hoc, not a method claim).** Remove the sharpening part:
$s^{\text{unsharp}}_i = \tilde s^1_i - S_i$ (needs only $s^0_i, s^1_i$). Accuracy vs Ramen against the floor
(ImageNet-C 0.54, DomainNet 0.11, EuroSAT 1.51). A pass would only justify a pre-registered test with seeds 0–4.

### Post-hoc control C1 (added 2026-12-10 after P3 failed, rule written before C1 was computed)

P3 failed on ImageNet-C and DomainNet: the true class ranks high in $R_i$ (median $\pi$ 0.94 / 0.84). The true class
of a wrong image usually has a high zero-shot rank (2–20 of 1,000), so a change that lifts *every* top contender
above the bulk, whatever the true class, would also give a high $\pi$. The linear $S_i$ cannot remove such a
non-linear rank effect. Control: the **rank profile** $f_d(r) = \frac{1}{n_d}\sum_{j: d_j = d}\Delta_{j,\,c_j(r)}$,
where $c_j(r)$ is the class at zero-shot rank $r$ of image $j$ (label-free given the domain id), and the
rank-adjusted change $Q_{ic} = \Delta_{ic} - f_{d_i}(\operatorname{rank}^0_i(c))$.
**Rule:** on W, median $\pi_i(Q_i) \in [0.45, 0.55]$ ⇒ the true class's high rank is explained by its zero-shot rank
(no image-specific redirection); $> 0.55$ ⇒ Ramen's change carries image-specific information about $y_i$ beyond rank.
Also reported: $A_i(Q_i)$ and $M_i(Q_i)$ by outcome.

### Post-hoc control C2 (added after C1 gave 0.79–0.91; rule written before C2 was computed)

The competitors of a wrong image's true class at the same rank are often hub / sink classes, which Ramen may demote in
every image of a domain (class identity, not image content). C2 also removes a per-domain, per-class offset:
$Q^{(2)}_{ic} = Q_{ic} - G_{d_i c}$, $G_{dc} = \frac{1}{n_d}\sum_{j: d_j = d} Q_{jc}$ (label-free given the domain id).
**Rule:** on W, median $\pi_i(Q^{(2)}_i) > 0.55$ on a dataset ⇒ the true-class lift is image-specific there (not
explained by zero-shot rank or by which class it is); in $[0.45, 0.55]$ ⇒ explained by rank + class identity.
By linearity $A(\Delta) = A(F) + A(G) + A(Q^{(2)})$ with $F_{ic} = f_{d_i}(\operatorname{rank}^0_i(c))$: reported by outcome.

### Exploratory E2 (added after C1/C2; not pre-registered, not a method claim)

C1 shows a large label-free rank effect $F$: the zero-shot top-1 class gains about 0.3 (ImageNet-C), 0.8
(DomainNet) and 1.4 (EuroSAT) logits more than the rank-2 class. E2 predicts with Ramen's logits minus that effect:
$\arg\max_c (\tilde s^1_{ic} - F_{ic})$, with $f$ per domain (`noF_dom`, needs domain ids) or pooled over the stream
(`noF_pool`, label- and domain-free, but computed from the whole stream, so not causal). Same floors as E1. Any pass only
justifies a causal, pre-registered version with seeds 0–4.

## Files

| File | Job |
|---|---|
| `README.md` | pre-registration, post-hoc rules, math, results, verdicts |
| `wa_data.py` | `CachedRun`: seed-0 NoAdapt / Ramen softmax and the `ga_probe` log of one dataset, aligned by stream position (asserts probe == Ramen) |
| `wa_decompose.py` | `LogitDecomposition`: centred logit change Δ, pre-registered split S / B / R, post-hoc split F / G / Q², read-outs A / M / π, E1 predictions |
| `run_decompose.py` | CLI for P0–P5 and E1 (`--smoke`: 3,000 images + loop check) → `results/<ds>_s0_decomposition.pkl` |
| `run_rank_control.py` | CLI for C1 / C2 → `results/<ds>_s0_rankcontrol.pkl`, `_rankprofile.npy` (f_d), `_classoffset.npy` (G) |
| `run_no_rank_bonus.py` | CLI for E2 → `results/<ds>_s0_noF.pkl` |
| `wa_analysis.py` | pure tables: data, hypotheses, controls, part splits, norms, sinks, E1 / E2 |
| `wa_plots.py` | one function per figure |
| `notebook_text.py`, `make_notebook.py` | write `01_wrong_alignment.ipynb` |
| `01_wrong_alignment.ipynb` | the notebook (executed) |
| `logs/` | smoke, run, notebook logs |

## How to run (CPU only, < 3 min in total)

```bash
cd new_experiments/2026-12-10_wrong_alignment
export HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen:$PWD; B=/home/liyana/anaconda3/envs/tta/bin
$B/python run_decompose.py ImageNetC5K,DomainNet,EuroSAT --smoke
$B/python run_decompose.py ImageNetC5K,DomainNet,EuroSAT
$B/python run_rank_control.py ImageNetC5K,DomainNet,EuroSAT
$B/python run_no_rank_bonus.py ImageNetC5K,DomainNet,EuroSAT
$B/python make_notebook.py && $B/jupyter nbconvert --to notebook --execute --inplace 01_wrong_alignment.ipynb
```

## Checks

Ramen's argmax of the cached softmax equals the cached prediction on 100.00% of images (75,000 / 596,006 / 27,000);
`ga_probe` == Ramen on every image. Zero-shot argmax == the class Ramen filed under on 99.65% / 99.82% / 99.66% (fp16
near-ties). No probability underflowed. Parts add up to Δ within 3.5e-6; loop re-implementation on 20 images per
dataset agrees within 7e-7.

## Results (seed 0; W = zero-shot-wrong images: 54,532 / 281,161 / 14,022)

**Pre-registered.**

| | ImageNet-C | DomainNet | EuroSAT |
|---|---|---|---|
| P0 Spearman(A(Δ), ‖g_ce‖·cos step) on W (≥ 0.6) | 0.68 holds | 0.74 holds | 0.71 holds |
| P1 median a (> 0) | +0.090 holds | +0.056 holds | +0.419 holds |
| P2 median A(S) on W (< 0) / right (> 0) | +0.001 / +0.085 **fails** | −0.036 / +0.014 holds | −0.019 / +0.190 holds |
| P3 median π(R) on W | 0.94 **fails** (rule [0.45, 0.55]) | 0.84 **fails** | 0.89 holds (rule > 0.55) |
| P4 median A(B) on W (> 0) | +0.21 holds | +0.11 holds | — |
| P5 \|med A(S)\| ≥ \|med A(Δ)\| | 0.001 vs 1.33 **fails** | 0.036 vs 0.137 **fails** | — |

**Post hoc (rules written before computing).** Median true-class percentile on W: C1 (rank-adjusted Q) 0.91 / 0.79 / 0.89;
C2 (rank + class adjusted Q²) **0.92 / 0.81 / 0.89**, above 0.5 on 45,037 of 54,532 (82.6%) / 204,723 of 281,161 (72.8%)
/ 11,453 of 14,022 (81.7%): **image-specific** on all three.

Rank profile (pooled over domains, relative to rank 2): the zero-shot top-1 class gains **+0.26 / +0.84 / +1.42** logits.
Mean margin change M = F + G + Q² on W:

| | ImageNet-C | DomainNet | EuroSAT |
|---|---|---|---|
| both wrong: total / F / G / Q² | +1.41 / −0.62 / +0.50 / +1.53 | −0.21 / −1.02 / +0.31 / +0.49 | −0.83 / −2.02 / −0.27 / +1.46 |
| fixed: total / F / G / Q² | +4.35 / −0.35 / +0.60 / +4.09 | +2.56 / −0.74 / +0.41 / +2.89 | +3.57 / −1.96 / −0.05 / +5.57 |
| broken: median π(Q²) | 0.54 | 0.04 | 0.11 |

‖g_ce‖ on wrong vs right images (medians): 24.2 vs 10.0 (2.4×) / 19.9 vs 1.5 (13×) / 11.7 vs 6.3 (1.9×). Median A(Δ)
wrong vs right: +1.33 vs +0.41 / +0.14 vs +0.08 / +0.81 vs +0.80.

**Exploratory (label-free counterfactuals, vs Ramen, domain-averaged).** E1 (minus S): −0.13 / +0.01 / −0.38 (null).
E2 (minus pooled F): −0.40 / **−1.15** / **−7.47**: zero-shot errors fixed 7,205 → 7,870 / 20,419 → 33,148 / 5,007 → 6,756,
but zero-shot-right images broken 2,864 → 3,831 / 10,298 → 28,919 / 1,075 → 4,840.

## Why it makes sense / what happened

- **Sharpening (S, P1/P2/P5).** *Why expected:* Ramen averages entropy gradients, so it should lower the temperature
  and confirm whatever zero-shot predicts, including errors. *What happened:* it does lower the temperature (a > 0), but
  the linear part is tiny on wrong images (P5 fails), and removing it (E1) is null. Not the mechanism.
- **Image-specific redirection (R, P3, C1, C2).** *Why expected (P3):* 2026-11-18 found the true-class queue gets ~1/|C|
  of the weight, so no image-specific pull on large label spaces. *What happened:* the opposite. After removing rank and
  class effects, the true class gains more than other classes on 73–83% of wrong images. Ramen's logit change *does*
  know something about the true class. Where it comes from is **not measured**. Hypothesis: the generic step goes through
  each image's own Jacobian (re-encoding), not through retrieval of the true-class queue.
- **Top-1 bonus (F).** Not pre-registered: found while checking P3. A non-linear, label-free lift of the current
  top-1 class (+0.26 / +0.84 / +1.42 logits over rank 2). On wrong images it is the main term against the true class.
- **So why is cos ≈ 0 on wrong images?** Two forces cancel: the image-specific lift (pro-CE) and the top-1 bonus (anti-CE,
  because the top-1 is the wrong class). On DomainNet and EuroSAT they nearly cancel (mean A on both-wrong +0.08 / −0.16).
  On ImageNet-C the bonus is small and the net effect on wrong images is clearly positive. The cosine looks smaller there
  because ‖g_ce‖ is 2.4× larger on wrong images. The logit read-out ranks images like the cosine (P0) but not on the same level.
- **"Below the other-image control" (2026-11-18):** consistent with the bonus, as a **hypothesis**: another image's CE
  gradient (usually of a right image) shares the "raise your top-1" direction. Not measured here.
- **E2:** the bonus is what keeps right images right. Removing it costs about 1.5 extra breaks per extra fix on DomainNet (18,621 vs 12,729).
  A selective version needs a wrong-image detector, and earlier confidence / margin gates failed.

## Verdicts

| Item | Verdict |
|---|---|
| P0 (logit view explains the cosine ranking) | holds on all 3 |
| P1 (Ramen sharpens) | holds on all 3 |
| P2 (linear sharpening hurts wrong images) | holds DomainNet, EuroSAT; fails ImageNet-C (≈ 0) |
| P3 (no image-specific pull, large label spaces) | **fails** (0.94 / 0.84): Ramen does carry true-class information |
| P4 (shared shift helps wrong images) | holds (ImageNet-C, DomainNet) |
| P5 (sharpening ≥ net effect) | fails: linear sharpening is negligible |
| C2 (image-specific beyond rank and class) | image-specific on all 3 (0.92 / 0.81 / 0.89) |
| E1 (remove S) | null |
| E2 (remove top-1 bonus) | hurts (−0.40 / −1.15 / −7.47) |

**Next.** (1) One GPU run per dataset that applies the *same* step to every image of a batch and saves logits: if π(Q²)
stays ≫ 0.5, the lift comes from re-encoding, not retrieval. (2) Shrinking the bonus only on wrong images needs a new
wrong-image signal; don't retry confidence or margin gates.
