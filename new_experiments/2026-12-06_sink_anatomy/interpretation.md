## 8. Interpretation

**Verdicts** (pre-registered thresholds; one model, nothing seed-dependent):

| | hypothesis | measured | verdict |
|---|---|---|---|
| H1 | sink errors' true class ranks ≥ 2× better at some layer < 12 | median rank 58 at layer 12, 332 at layer 11, ≥ 391 before; per-image best layer (an oracle min) 40 = 1.45× | **fails** (logit lens is blind before layer 11, so the probe is the fair test) |
| H2 | some layer < 12 has 10-NN same-class share ≥ 2 pts above layer 12 (IN-C), ≤ 2 pts lost on clean | layer 12 is best: 8.40%; layer 11 4.20%, earlier ≤ 2.50% (same photo excluded) | **fails** |
| H3 | layer-12 clean-trained probe on sink errors ≥ 2× hub-removed zero-shot (3–5%) | 334 of 12,824 (2.60%); lower at every earlier layer | **fails** (below even hub-removed zero-shot) |
| H4 | sink maps diffuse under noise/contrast, concentrated under frost/snow | concentration 0.27–0.33 everywhere, sink ≈ correct; maps are not class-specific (corr 0.90) | **fails / untestable with this map** |
| H5 | relevance-guided patch drop beats random by > 0.53 | −14.09 vs −3.99 pts pooled (−10.10); worse than random in all 15 corruptions and on clean (−18.03) | **fails, opposite sign** |

**What falls into the sinks.** 12,824 of the 54,537 zero-shot errors (23.5%) are sink errors, most under noise (gaussian 1,937, impulse 1,703,
shot 1,687), contrast (1,550) and elastic (1,254). They come from everywhere: CRT monitor absorbs 1,173 gaussian-noise errors from 625 different
true classes, at most 6 from any one. Only the smaller hubs pull in semantic neighbours (Brittany ← spaniels, nematode ← worm snake / slug / flatworm).
They are not hard images: the clean partner is right for 8,028 of 12,824 (62.6%), close to the 3,406 of 5,000 (68.1%) for all ImageNet-C photos and
above "other" errors (58.9%). Low-level statistics of the clean photo barely tell sink from other errors (AUROC 0.39–0.59); the largest effects are
noise sinks being less colourful (0.39–0.41) and snow / fog sinks having less fine detail (0.39–0.40). So a sink error is mostly *not* about what the
photo shows; at most, dull or smooth photos are a little easier for the corruption to overwrite.

**Where in the image.** The relevance maps answer a different question from the one asked. For the same sink image, the sink-class map and the
true-class map correlate at 0.90 (random image pairs: 0.01): they mark where the image is *salient to the encoder*, not where each class's evidence is.
The gallery shows why: relevance sits on a few isolated, often background patches. Those are largely high-norm "artifact" tokens: they appear at layer 6
(3–4 per image), every image has 8–14 of them at layers 8–12, they receive 40–60% of the CLS token's attention at layers 8–12, and 32% of the top-20 relevance patches are such tokens
(5.6× their share of patches). So concentration and object overlap cannot separate sink errors from correct images, and H4 is not testable with this
method. Patch dropping removes those salient tokens, which plausibly carry global information, so it damages every image: on clean val it breaks
12,205 of 34,396 correct predictions. That mechanism is a hypothesis: we measured the overlap with artifact tokens, not the effect of dropping them alone.
On sink errors it does not help either: 203 of 12,824 (1.6%) reach the true class (random drop 151, 1.2%), and 8,777 (68%) stay in a hub.

**Where in the network.** The logit lens reads nothing before layer 11, even on clean images (top-1 6.9% at layer 11, < 1% before), because CLIP's
intermediate CLS tokens are not in the output space. The clean-trained probes are the fair test: they reach 74.1% on the 5,000 clean partners at
layer 12, 52.5% on correctly classified corrupted images, and **2.60% on sink errors, lower at every earlier layer**. The true class of a sink image is
gone from the feature at every depth: not a head problem, and not recoverable by reading an intermediate layer. Two more observations:
- Corruption moves *intermediate* representations even further from the clean ones than the final one: the layer-9 probe gets 35.0% on clean partners
  but 4.1% even on correctly classified corrupted images. Layer 12 is the most corruption-robust layer.
- Sink images were hit harder at the input. Their centred cosine to the clean partner is lower from layer 1 (0.25 vs 0.44 for correct images), and
  they never recover, while correct images move back towards their clean version over layers 9–12 (0.15 → 0.49). The sink class already ranks
  350–400 at layer 1 (other images' final class: about 500): the corruption concept is visible from the first block.

**Retrieval keys.** Layer-12 CLS gives the best keys of all 12 layers, but only 8.40% of an image's 10 neighbours share its class once the same photo
is excluded (2.08% for sink images), while 78.7% share its corruption. 13.0% of the layer-12 neighbours are *the same photo under another corruption*
(33.9% for the mean patch token). The mean patch token's apparent advantage (39.2% vs 19.7%) was mostly this leak; without it, 10.37% vs 8.40%
(+1.97, below the +2 bar and post-hoc) at a cost of 11.2 pts on clean.

**What Ramen could act on.**
1. *Stop looking inside CLIP for sink errors.* No layer, token, attention map or patch subset holds a label-free handle on them: the evidence is gone
   at every layer (probe 2.6%), and relevance-guided masking or dropping hurts. Sink errors can only gain from *new* information about the image
   (test-time augmentation views, another encoder such as DINO, which helped as a distance on DomainNet), not from re-reading CLIP's.
2. *Check Ramen's ImageNet-C gain for the same-photo artefact.* 13% of layer-12 neighbours in the 75,000-image stream are the same photo, so a cache
   can pass a photo's own label information between its 15 corruptions. That cannot happen in streams without repeats. A replay of Ramen on ImageNet-C
   with same-photo entries hidden from retrieval (the `exclude_groups` mechanism of the label-value work) measures how much of Ramen's +5.8 is this.
3. *Weak lead (post-hoc, oracle corruption id):* closeness to the corruption's mean feature at layer 12 flags zero-shot errors a little beyond
   confidence (AUROC 0.574 within confidence deciles; 0.78 for sink vs correct, where confidence alone gives 0.84). Early layers carry nothing (0.50–0.52). Down-weighting cache entries
   near their cluster centre is cheap to screen by offline replay, but earlier centring / CSLS results (hubness notes) make a gain unlikely.
4. *Not a lead:* corrupted images have more artifact tokens (13.9 vs 10.0 per image at layer 8), but the count barely flags errors (AUROC 0.53–0.58)
   and correlates with confidence (−0.2).

**Limits.** One encoder (CLIP ViT-B/16) and severity 5 only. One attribution method (Chefer et al.); a register-aware or perturbation-based map might
localise class evidence where this one does not. The probes measure linear information only. Findings 2–4 are post-hoc.
