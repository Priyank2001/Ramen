# Sink anatomy: layers and heatmaps (pre-registered 2026-12-06, before any result)

**Goal (user's words): find something Ramen could act on.** This follows `../2026-12-06_imagenet_hubness/`. That analysis found that ImageNet-C
sink images (wrongly predicted into a corruption's concept class, e.g. noise → CRT monitor) keep little class evidence at the
final layer. True class median rank 68–100, against 16–23 for other errors.

**Data.**
- ImageNet-C 5K, severity 5: 15 corruptions × the same 5,000 val images, CLIP ViT-B/16, seed-0 stream order of the cached NoAdapt run.
- Each image is paired with its own clean ImageNet val image. The ImageNet-C file names are `ILSVRC2012_val_*.JPEG`, and the HF parquet keeps the original names.
- Clean val: all 50,000 images. The 45,000 not in ImageNet-C are used only to fit the linear probes; the 5,000 pairs are used for comparison.
- Groups (zero-shot, per corruption, as in the hubness analysis): correct / sink error / other error. Hubs = the 10 most-predicted classes of the corruption.

## Measurements

Write $x^{(l)}$ for the token after residual block $l = 1..12$. Logit lens: $u^{(l)} = \mathrm{norm}(\mathrm{ln\_post}(x^{(l)}_{\text{CLS}})\,P)$, scored against the text head $W$.
The same map applied to the mean of the patch tokens gives $v^{(l)}$.

- **M1, logit lens.** Per layer: zero-shot accuracy, and the median rank of the true class and of the final prediction, per group.
- **M2, clean/corrupted divergence.** Per layer: $\cos(u^{(l)}_{\text{corr}}, u^{(l)}_{\text{clean}})$, per group.
- **M3, retrieval keys.** Per layer: the share of each image's 10 nearest neighbours (cosine, among the other 74,999 images, the same pool for every layer) that share its true class, and the share that share its corruption. This is the quantity Ramen's retrieval depends on. The final layer gives the current keys.
- **M4, linear probe (information present).** Per layer: a multinomial logistic regression fitted on the 45,000 clean val images not in ImageNet-C, then applied to the 75,000 corrupted images. Probe top-1 per group. *Uses labels (clean-train labels): this measures whether the information is there, it is not a method.*
- **M5, heatmaps** (all 75,000 + their 5,000 clean pairs). Gradient-weighted attention relevance (Chefer et al. 2021, rule for ViT) for the predicted class and for the true class, on a 14×14 grid. Per image:
  - concentration of the map: share of mass in the top 10% of patches. Uniform = 0.10.
  - overlap with the clean image's true-class map: share of the corrupted map's mass inside the clean map's top-20% patches. Uniform = 0.20.
- **M6, patch dropping** (label-free candidate, decided before any result). Drop the 20% of patch tokens most relevant to the zero-shot predicted class (attention-masked) and re-classify. Control: drop 20% of patches at random (same count, 1 draw, fixed seed). Fixed / broken counts against zero-shot.

## Hypotheses (each tied to what Ramen could do)

- **H1, intermediate layers keep the class.** For sink errors, the true class has median rank at least 2× better at some layer $l < 12$ than at layer 12 (logit lens).
  → Ramen could predict with, or take its loss from, that layer.
- **H2, better retrieval keys.** Some layer $l < 12$ has a higher 10-NN same-class share than layer 12 on ImageNet-C (pooled), by at least 2 points, without losing more than 2 points on clean val.
  → Ramen's retrieval keys could come from that layer, like the DINO-key result on DomainNet.
- **H3, the evidence is in the feature, not the head.** The layer-12 probe's top-1 on sink errors is at least 2× the hub-removed zero-shot top-1 (4–5% on noise).
  → Ramen's error on sinks is a text-head problem, and a head-side fix could pay. If H3 fails, the information is destroyed at the input (for noise this would be expected).
- **H4, sink evidence is diffuse.** Under noise and contrast, the predicted-class (sink) map of sink errors is less concentrated than the true-class map of correct images in the same corruption. Under frost and snow, where Ramen leaves the sinks, it is more concentrated.
  → Explains which sinks a global norm-layer step can remove.
- **H5, patch dropping.** Relevance-guided dropping gains over the random-drop control by more than the 0.53 ImageNet-C floor (pooled, zero-shot level).
  → A cheap label-free pre-step for Ramen.

## Sanity checks (stop if they fail)

- The manual ViT forward (which exposes per-layer tokens and attention) gives the same image feature as `model.visual`, to within fp16 rounding.
- Layer-12 $u^{(12)}$ argmax agrees with the cached NoAdapt predictions up to fp16 ties (top-2 gap < 0.05 logit units), as in the earlier addendum.
- Clean pairing: every ImageNet-C file name maps to exactly one clean image, with the same label.
- The relevance map for the predicted class sums to a positive value. The "drop 0 patches" setting reproduces the zero-shot prediction exactly.

## What is post-hoc

Anything beyond H1–H5, for example which layer is best and the galleries, is description and labelled as such. H2 picks the best layer on ImageNet-C itself, so a positive H2 is a screen. It needs a held-out check (DomainNet or R/A/Sketch) before any Ramen run.
