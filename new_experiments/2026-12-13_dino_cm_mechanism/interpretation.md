## 7. Interpretation

**Short answer.** dino_cm beats Ramen because it puts weight on the **true class's queue**. The cache is not cleaner, and
the images it retrieves within a queue are not better. On all six datasets (seed 0) the three pre-registered oracle tests
pass.

Before reading the numbers:
- **Results** are accuracy changes vs Ramen in points. "keeps" and "recovers" are shares of $G$.
- **M1:** removing the true-class queue from dino_cm keeps less than 25% of $G$.
- **M2:** keeping only the true-class queue's weight, with the rest spread flat, recovers at least 75% of $G$.
- **M3:** putting the same weight on a random wrong queue gains less than 25% of $G$.
- **Ratios over 100%:** they can exceed 100% because the flat arm places exactly dino_cm's true-queue weight but drops its other concentrations, such as the pull toward the zero-shot queue.

| Dataset | $G$ (floor) | M1: no true queue | M2: true queue only, rest flat | M3: same weight on a random queue |
|---|---|---|---|---|
| ImageNet-V2 | +2.70 (0.52) | −9.82 | +6.41 (237%) | −0.19 |
| EuroSAT | +4.31 (1.65) | −31.41 | +8.16 (189%) | +0.61 (14%) |
| ImageNet-C 5K | +4.61 (0.54) | −3.95 | +7.78 (169%) | −1.74 |
| ImageNet-R/A/Sketch | +4.08 (0.54) | −6.53 | +9.08 (223%) | −1.10 |
| CIFAR-100-C | +5.24 (0.21) | −8.75 | +8.63 (165%) | −0.30 |
| DomainNet | +2.16 (0.11) | −6.27 | +5.90 (273%) | −0.43 |

**On M1, a check.** The "no true queue" arm also removes the zero-shot queue on images zero-shot gets right, which
alone costs a lot. So I also checked zero-shot-wrong images on their own. There, too, it falls below Ramen on every
dataset: net images vs Ramen are −134, −2,880, −1,401, −935, −5,736 and −8,864.

**What does not explain it:**
- **Cache purity.** Both methods use the same memory, so purity is identical by construction. At the end of the stream
  the share of correctly filed entries is 62.3% (ImageNet-V2), 48.1% (EuroSAT), 32.2% (ImageNet-C), 46.9% (ImageNet-R/A/Sketch),
  43.4% (CIFAR-100-C) and 62.0% (DomainNet).
- **Correctly filed entries in the active set.** dino_cm's active set does not hold more of them either. On zero-shot-wrong
  images the share is 0.81 → 0.43 on ImageNet-V2 and 0.67 → 0.63 on DomainNet. What rises is the weight on entries with the
  **query's** true label, excluding the image's own entry:
  - ImageNet: 0.001–0.003 → 0.15–0.19;
  - DomainNet: 0.010 → 0.087;
  - CIFAR-100-C: 0.033 → 0.175.
- **Better images within a queue.** DINO retrieval with Ramen's uniform queue weights (`dino_search`) is about 0 on the
  ImageNet sets, CIFAR-100-C and DomainNet: −9% to +3% of $G$. CLIP retrieval with dino_cm's queue weights (`cm_clipret`)
  keeps 71–107% of $G$ there. **EuroSAT is the exception.** `dino_search` gives +3.09 (72% of $G$) and `cm_clipret` only 50%,
  so on EuroSAT the DINOv2 retrieval inside a queue is part of the gain.
- **The image's own entry.** Hiding it (`cm_noself`) keeps 98–116% of $G$.
- **Concentration as such.** The same weight on a random queue does nothing (M3), and permuted weights (`ctrl_perm`) hurt.

**Why the mean cosine with $g^{CE}$ did not show it.** On zero-shot-wrong images, where the gain is, dino_cm's mean
$\cos(\operatorname{sign}\hat g, g^{CE})$ is no higher than Ramen's. On ImageNet-V2 it is lower: −0.070 vs −0.004. The reason
is that its step is **concentrated**:
- **Spread.** The standard deviation of the cosine is 0.021 → 0.140 on ImageNet-V2, 0.021 → 0.095 on ImageNet-R/A/Sketch,
  0.044 → 0.080 on ImageNet-C and 0.044 → 0.058 on DomainNet.
- **Effective entries.** Ramen averages hundreds of entries spread evenly over all active queues: about 550 per image on
  ImageNet-V2 and 1,220 on DomainNet. That step is small and generic: its cosine is near 0 for nearly every image.
- **Two groups.** dino_cm averages 15–230 entries and leans on one or two queues, so its images split in two:

| Dataset | zero-shot-wrong images, true queue holds > 0.5 of dino_cm's weight | Ramen right | dino_cm right | zero-shot queue holds > 0.5 | Ramen right | dino_cm right |
|---|---|---|---|---|---|---|
| ImageNet-V2 | 510 of 3,772 (13.5%) | 19.4% | 60.0% | 1,673 (44.4%) | 6.6% | 3.9% |
| EuroSAT | 307 of 14,023 (2.2%) | 63.5% | 98.4% | 402 (2.9%) | 8.5% | 1.2% |
| ImageNet-C 5K | 5,155 of 54,534 (9.5%) | 34.0% | 66.1% | 4,263 (7.8%) | 9.8% | 3.7% |
| ImageNet-R/A/Sketch | 5,114 of 43,455 (11.8%) | 21.2% | 64.9% | 5,791 (13.3%) | 4.3% | 2.9% |
| CIFAR-100-C | 5,143 of 94,376 (5.4%) | 49.6% | 84.7% | 2,842 (3.0%) | 8.3% | 3.9% |
| DomainNet | 15,432 of 281,180 (5.5%) | 21.5% | 74.4% | 17,740 (6.3%) | 2.5% | 0.7% |

Reading the two groups:
- **True queue holds most of the weight.** The step is aligned with $g^{CE}$, and these images supply most of the net
  gain on zero-shot-wrong images: 8,163 of 10,535 on DomainNet and 1,656 of 2,610 on ImageNet-C.
- **Zero-shot (wrong) queue holds most of the weight.** The step pushes toward the wrong class, so the mean cosine
  drops. These images cost little accuracy because Ramen almost never gets them right either.

Averaged together, the two groups cancel in the mean cosine. The gain lives in the upper tail: the 99th percentile is
0.046 → 0.223 on ImageNet-V2 and 0.085 → 0.111 on DomainNet.

**Along the stream** the effect builds up as the queues fill. On zero-shot-wrong ImageNet-C images:
- dino_cm's true-queue weight goes from 0.04 in the first decile to 0.14 in the last;
- its label purity goes from 0.06 to 0.19, while Ramen's stays at 0.001–0.004;
- its accuracy gap over Ramen goes from +0.6 to +7.2 points.

**What this does not show:**
- It is **one seed**. The verdict margins are wide, but the descriptive numbers carry no error bars.
- It does not say *why* DINOv2 class means find the true queue more often than CLIP. That is the 12-12 finding, not tested here.
- **Removing the zero-shot queue** (`cm_nozsq`) roughly doubles the fixes on zero-shot-wrong images, but it breaks many
  zero-shot-right images: −0.74 to −10.2 points on ImageNet-V2, EuroSAT and DomainNet, positive but below $G$ elsewhere.
  The pull toward the zero-shot class is what protects images zero-shot already gets right.

**Next.** The lever is the true-queue weight. Selecting the true queue more often, or downweighting the zero-shot queue
*only when it is likely wrong*, is where any further gain lies. "Cleaner caches" or "better neighbours within a queue" are not.
