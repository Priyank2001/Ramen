"""Interpretation cell of 01_sgd_step_sweep.ipynb (written after the seed-0 runs, 2026-11-30)."""

INTERPRETATION = r"""## 6. Interpretation

**Verdict: the raw gradient hurts on every dataset.** The best $\eta$ of 15 (picked with labels, so an optimistic
upper bound) is below Ramen by far more than the noise floor everywhere:

| Dataset | best $\eta$ | best raw-grad acc | Ramen | vs Ramen (images) | floor | share of Ramen's gain over zero-shot |
|---|---|---|---|---|---|---|
| CIFAR-10-C | 0.05 | 67.96 | 72.61 | −4.66 (−6,983) | 0.31 | 59% |
| CIFAR-100-C | 1 | 40.11 | 46.10 | −5.98 (−8,976) | 0.21 | 33% |
| ImageNet-C | 0.5 | 28.32 | 33.08 | −4.76 (−3,572) | 0.54 | 18% |
| DomainNet | 0.5 | 55.48 | 56.80 | −1.31 (−9,127) | 0.11 | 8% |
| EuroSAT | 0.1 | 56.84 | 62.63 | −5.79 (−1,563) | 1.51 | 60% |

(DomainNet is 0.5 and 1 within 0.002 points; the table shows the domain-averaged argmax.)

**What the logs say about why.**
- **$\hat g$ is heavy-tailed.** The median image's largest coordinate is 225× (CIFAR-10-C) to 807× (DomainNet) its mean coordinate (section 5).
  A raw step big enough to move the typical coordinate as far as sign does ($\eta_{\text{mean}}$: 1.6 on CIFAR-10-C,
  44 on ImageNet-C, 189 on DomainNet) moves the largest coordinates by order 1 and wrecks the LayerNorms: accuracy
  collapses to 0.7% (ImageNet-C, $\eta = 10$) or 11–20% on the 10-class sets.
- **The best $\eta$ sits where the largest coordinate moves about 0.02–0.1** ($\eta \times$ median max $|\hat g_d|$:
  C10 0.07, C100 0.05, IN-C 0.045, DN 0.02, EuroSAT 0.10). At that step the mean coordinate moves only 0.00003 (DomainNet) to 0.0003
  (CIFAR-10-C, EuroSAT), 30–400× less than Ramen's 0.01. The raw step is limited by its few largest coordinates, and the rest barely move.
- **The loss grows with the label space.** $\hat g$ averages over every non-empty queue ($1/|C_i|$), so with
  hundreds or thousands of classes it is small and dominated by a few coordinates. On DomainNet, $\eta = 0.1$ fixes
  977 and breaks 863 of 596,006 zero-shot predictions. On the 10-class sets the raw step recovers ~60% of Ramen's gain;
  on DomainNet 8%.
- This matches the 2026-10 NSGD result (−3.8 / −5.8 on CIFAR-10/100-C at sign's L2 length): normalising does not
  help either, because at sign's L2 length the largest coordinates already destroy the model. **Ramen's gain depends
  on the sign step moving all 39,936 numbers by the same amount.** Scaling the step by gradient magnitude, globally
  or per image, gives that up.

**What this does not show.**
- Seed 0 only. The gaps are 3.8× (EuroSAT) to 28× (CIFAR-100-C) the noise floor, so more seeds will not
  change the verdict.
- Per-coordinate rescaling between sign and raw (e.g. clipping $|\hat g_d|$, Adam-like per-coordinate
  normalisation, or $\operatorname{sign}(\hat g)\,|\hat g|^{p}$ with $0 < p < 1$) was not tested. This sweep is the
  $p = 1$ end; sign is $p = 0$. If anything there, it would have to beat sign by more than the floor, and nothing
  here suggests magnitude carries useful information.

**Next step.** Close the update-rule direction: sign is the right step for Ramen's aggregated gradient, and
global step tuning was already a dead end (2026-10-09). If the user wants it, the cheapest remaining check is the
$|\hat g|^{p}$ family at $p \in \{0.25, 0.5\}$ in the same one-pass harness (one more arm list, no new code).
"""
