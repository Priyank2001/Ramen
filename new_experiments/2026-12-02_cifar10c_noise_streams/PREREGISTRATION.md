# Pre-registration — CIFAR-10-C noise corruptions under different stream protocols (2026-12-02)

Written before any noise-stream result.

## What the paper does
Ramen (Bao et al., CVPR 2026, arXiv 2604.21728), Table 1 / Table 5: "Mean accuracy (%) on corruption benchmarks
under mixture of 15 corruptions". Sec. 5: "test samples from multiple domains are fully interleaved during adaptation
rather than evaluated separately … we report the accuracy for each domain individually and then average them".
So the Gauss./Shot/Impul. columns are **one mixed 15-corruption stream, broken down by corruption**: neither
independent runs nor sequential. Error bars are mean (s.d.) over repeated runs; the number of seeds is not stated.
The paper's "single-domain" setting (Fig. 2, App. C.3: "tested on each domain separately without mixing")
reports only the 15-corruption average, as a bar. No sequential (continual) protocol is run.
Our cached harness run reproduces Table 1 (seed 0 Gauss/Shot/Impul. 60.84/63.14/56.27 vs paper 61.0/63.3/56.0).

## Question
How does Ramen's accuracy on the three noise corruptions change with the stream protocol?

## Runs (CIFAR-10-C sev. 5, ViT-B/32, B = 100, paper config K = 7,500, k = 50, β = 5, lr 0.01, seeds 0–4)
| Name | Stream | Images |
|---|---|---|
| independent | each noise corruption alone, method reset between | 3 × 10,000 |
| seq_GSI | gaussian → shot → impulse, each shuffled, never reset | 30,000 |
| seq_ISG | impulse → shot → gaussian (order control) | 30,000 |
| mixed_noise | one shuffled stream over the 30,000 noise images | 30,000 |
| mixed_15 (cached) | paper protocol: all 15 corruptions mixed; noise columns read out | 150,000 |
| *_fp32 (seed 0) | fp32 eviction priorities; the bird queue fills (10,561 of 30,000 zero-shot predictions are bird > K) | |

A seed sets the shuffle order inside each stream. NoAdapt is per-image deterministic (one run).

## Hypotheses (directional, with reasons)
- H1: mixed_noise ≥ mixed_15 on the noise average. The memory holds only noise images, so retrieved supports share the
  query's domain more often.
- H2: seq_GSI ≈ independent on gaussian (the first corruption sees the same memory in both: empty at start, only
  gaussian), within the floor.
- H3: on the 2nd/3rd corruption, seq_GSI ≥ independent: capacity 7,500/class exceeds one corruption's volume, so the
  memory keeps earlier noise types, which are similar to the current one (more support, related domain).
  This is the opposite of the stale-memory loss seen on ImageNet-C (Ramen-reset +0.82 over sequential), and the
  reason it might differ is that the three noise types are close to each other.

## Decision rule
Difference between protocols = paired per-seed difference of noise-average accuracy (and per corruption).
Real if |mean| > noise floor = 2 × (max − min) over seeds 0–4 of the reference protocol (independent for H2/H3,
mixed_15 for H1); report mean ± s.d. and k of 5 seeds with the same sign.
