"""Interpretation cell of 01_dino_keys_domainnet.ipynb, written after reading the results (kept out of make_notebook.py)."""
INTERPRETATION = r"""## 6. Interpretation

**What the numbers say (DomainNet, seed 0, domain-averaged; noise floor 0.11).**
- **The distance weight in DINOv2 space helps; the neighbour choice does not.** CLIP neighbours with the DINOv2
  weight (`dk_dino_weight`) gain **+0.58** (+3,564 images; 7,531 fixed / 3,967 broken vs Ramen). Switching both
  (`dk_dino`, the requested run) gains **+0.53** (+3,273; 10,100 fixed / 6,827 broken): about the same net, with
  more churn. DINOv2 neighbours with the CLIP weight (`dk_dino_search`) are **null, −0.10** (−286 images), with
  sketch −0.42 and painting −0.26.
- **It is not just a sharper weight.** CLIP-only Ramen at the same sharpness (β = 6.861) gains +0.06 (+366
  images, null), and at β = 10 gains +0.14 (+806 images, just above the floor). Both are below the pre-registered
  +0.47, so by the rule fixed before they ran, **DINOv2 space adds something**: about +0.5 of the +0.58.
- Both DINOv2-weight runs gain on all six domains; quickdraw (+0.74 / +0.86) and clipart (+0.76 / +0.69) most.
  The CLIP controls gain little anywhere (largest: sketch +0.35 at β = 10).
- **It is not self-retrieval.** Only 168,423 of 596,006 images (28.3%) are ever written to memory (fp16 priority
  freeze), so the rest cannot retrieve themselves. Almost all of the DINOv2 gain is on images that were never
  written: +3,256 of +3,273 (`dk_dino`), +3,506 of +3,564 (`dk_dino_weight`).

**What the mechanism log does and doesn't explain.** The DINOv2 weight raises the share of retrieval weight on other
images of the right class from 2.1% (Ramen) to 6.3–7.2% (uses true labels; diagnostic). But CLIP at β = 10 raises it
even further, to 7.9%, and gains only +0.14. So "more weight on the right class" does not explain the DINOv2 gain
on its own: which right-class images (and which wrong-class ones) get the weight matters, and these logs don't
show that. A hypothesis to test, not a finding: DINOv2 distance down-weights entries that look alike in CLIP only
because they share a domain (CLIP neighbours on DomainNet are 62–100% same-domain).

**Caveats.**
- One seed. The floor is Ramen's seed spread, not the variant's. Seed 1 of `dk_dino_weight` is running; seeds 2–4
  are still needed.
- One dataset. β = 5 and k = 10 were tuned for CLIP on DomainNet; ImageNet-C uses k = 1, β = 0, where the weight does
  nothing and this change cannot matter.
- Cost: the DINOv2 forward adds ~1.9× run time (~73 vs ~39 min for the full stream) and 768-d keys per entry
  (+0.16 GB on DomainNet).
- The self weight of `dk_dino`, `dk_dino_weight` and `dk_dino_bmatch` is reconstructed (exact up to fp16 entropy
  rounding); the other runs log it.

**Next step.**
1. `dk_dino_weight` seeds 2–4 (seed 1 running), against Ramen's cached seeds.
2. Whether the gain survives `priority_fp32: true` (memory keeps updating; most of the gain is on never-written images).
3. Log the domain of the retrieved entries to test the same-domain hypothesis above.
4. A held-out dataset that uses β > 0, settings fixed in advance.
"""
