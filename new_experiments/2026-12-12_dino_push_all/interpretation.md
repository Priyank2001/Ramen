## 8. Interpretation

**Verdicts on the pre-registered hypotheses**

| | Pre-registered bar | Result | Verdict |
|---|---|---|---|
| **H1** seeds | > floor on ≥ 5 of 7, none < −floor | **6 of 7** pass. All six pass 5 of 5 seeds; Aircraft is null. None is negative. | **PASS** |
| **H2** held-out | ≥ 3 of 4 held-out pass | ImageNet-V2 +2.74, DomainNet +2.20, CIFAR-100-C +5.31 pass; Aircraft +0.32 null | **PASS (3 of 4)** |
| **H3** cost | time ≤ 1.5× and memory ≤ 1.15× Ramen on **every** dataset | time 1.27–1.34× on 6 of 7, but **DomainNet 1.82×**; memory 1.02–1.03× everywhere | **FAIL (time, DomainNet only)** |

**What the numbers say**
- **`dino_cm` gain over Ramen, seeds 0–4 (mean ± std):**

  | Dataset | Gain | Floor |
  |---|---|---|
  | ImageNet-C 5K | **+4.60 ± 0.12** | 0.54 |
  | ImageNet-R/A/Sketch | **+4.01 ± 0.09** | 0.55 |
  | ImageNet-V2 | **+2.74 ± 0.22** | 0.52 |
  | DomainNet | **+2.20 ± 0.03** | 0.11 |
  | EuroSAT | **+4.21 ± 0.16** | 1.65 |
  | CIFAR-100-C | **+5.31 ± 0.10** | 0.21 |

  The per-seed spread is 0.03–0.22, far below the gains.
- **Size of the gains:** they are 2–20× the floor. They are also 4–8× the best earlier label-free gain in this repo: T3 at +0.6 on ImageNet-C, and `dist_keep` at +0.71 on ImageNet-C and +0.17 on DomainNet.
- **The information comes from DINOv2.** The matched random control `ctrl_perm_dino` has the same weight sharpness and is negative on all 7 datasets at seed 0, from −0.15 to −2.85.
- **Per domain (section 4b), the gain is broad:**
  - ImageNet-R +3.16, ImageNet-A +3.92, ImageNet-Sketch +4.96.
  - All 15 ImageNet-C corruptions are positive (+1.70 to +7.63), as are 14 of 15 CIFAR-100-C corruptions and 5 of 6 DomainNet domains.
- **Two consistent losses, 5 of 5 seeds each:**
  - DomainNet **quickdraw**: −1.24, −2,338 of 172,500 images at seed 0.
  - CIFAR-100-C **pixelate**: −1.12.
- **Aircraft is the exception at dataset level:**
  - The gain is +0.32 ± 0.28 (4 of 5 seeds positive), under the 0.54 floor.
  - The seed-0 offline readouts show why: the DINOv2 class-mean classifier alone gets 18.69% and DINOv2 16-NN gets 14.52%, both below CLIP zero-shot at 24.96%.
  - With 100 near-identical aircraft variants and about 33 images per class, DINOv2's generic visual geometry does not separate the classes. The weights then carry little class information.
- **Same pattern on other datasets.** Where the offline `dino_cm_top1` classifier is weak relative to zero-shot, the gain is smaller: DomainNet 50.32 vs 55.37, and ImageNet-V2 65.41 vs 62.25. This is a measured correlation across 7 datasets, not a tested mechanism.

**Speed: what it costs and why**
- **Every adaptive method shares a fixed cost.** With CLIP ViT-B/16 (all datasets except DomainNet):

  | Stage | ms per batch |
  |---|---|
  | CLIP forward + backward + per-sample gradients | ~251 |
  | Step + adapted forward | ~100 |
  | Cache write | 19–24 |

- **What `dino_cm` adds:**
  - DINOv2 ViT-B/14 encoding, a flat ~88 ms per batch.
  - A bigger push vector: +30–75 ms per batch (Ramen 41–289 ms → `dino_cm` 75–363 ms), and +258 ms on DomainNet (see below).
- **End-to-end ratio to Ramen, from the clean pass:**

  | Dataset | `dino_cm` / Ramen time |
  |---|---|
  | ImageNet-C | 1.28× |
  | ImageNet-R/A/Sketch | 1.27× |
  | ImageNet-V2 | 1.28× |
  | EuroSAT | 1.34× |
  | Aircraft | 1.30× |
  | CIFAR-100-C | 1.34× |
  | DomainNet | 1.82× |

- **Throughput:** 121 vs 156 img/s on ImageNet-C, and 127 vs 232 img/s on DomainNet.
- **The per-stage benchmark predicted these ratios within 0.04** (1.24–1.32×, DomainNet 1.78×).
- **Why DomainNet fails H3:**
  - It uses CLIP ViT-B/32, whose forward/backward is only 72 ms. The 88 ms DINOv2 encoder now costs more than CLIP itself.
  - DomainNet's push vector also gathers the top-10 entries from each of 345 queues: 578 ms for `dino_cm` vs 320 ms for Ramen.
  - That extra cost is the fp32 aggregation, not the DINOv2 search. `zs_prob` uses Ramen's CLIP search with the same fp32 gather as `dino_cm`, and it costs 562 ms. Ramen's own query aggregates in fp16.
  - With top-$k$ = 10, the gathered gradients are 100 × 10 × 39,936 per queue, so the upcast matters. On ImageNet, top-$k$ = 1, so it hardly does.
- **Not tested here:**
  - A smaller DINOv2 (ViT-S/14).
  - An fp16 gather.
  - One batched retrieval over all queues.
- **Peak GPU memory** is 1.02–1.03× Ramen: +0.28–0.30 GB for the DINOv2 weights and the 768-d keys.

**What it does not show / caveats**
- **One configuration only:** $T$ = 3 and $\beta_{\text{DINO}}$ = 0.5β were frozen from earlier work and not tuned. Better settings may exist. Aircraft's cache settings are copied from CIFAR-100-C, untuned.
- **Single-domain streams carry more risk on the floor.** ImageNet-V2 and Aircraft use this server's floor only, with no 3090 cross-check.
- **One sanity gate missed by one image:** the timing-pass Ramen differs from cached Ramen on 1 of 88,389 ImageNet-R/A/Sketch images. That is GPU nondeterminism in a fresh Ramen run, and it affects the timing only. All other gates are 100.00%.
- **DINOv2 is an extra pretrained model.** It is self-supervised (LVD-142M, no labels), but a comparison with Ramen should state that it uses a second encoder.

**Next steps**
1. The DomainNet cost: try DINOv2 ViT-S/14 and an fp16 gather. Both are cheap to test with the stand-alone method.
2. Find out why quickdraw and pixelate lose. A per-domain gate on the offline DINOv2 vs zero-shot agreement is one option, but it would need its own pre-registration.
3. Fine-grained sets (Aircraft; Flowers102 is already wired up in `2026-11-20_aircraft_flowers`): blending CLIP's zero-shot weights back in (`dino_blend`, +0.90 at seed 0 on Aircraft) may be the safer default.
