# Sink anatomy: what goes wrong into what, where in the image, at which layer (2026-12-06)

**Question.** The hubness analysis (`../2026-12-06_imagenet_hubness/`) found that a quarter of ImageNet-C zero-shot errors fall into each corruption's
"concept class" (noise → CRT monitor, contrast → website, frost → window screen). This folder opens the CLIP ViT-B/16 image encoder to find something
Ramen could act on:
- which images fall into the sinks
- where in the image the evidence sits (relevance heatmaps)
- at which layer the true class is lost (logit lens, clean-trained probes)
- whether intermediate layers give better retrieval keys

The hypotheses were pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before any result.

**Verdict.** All five pre-registered hypotheses fail.
- **Nothing in the encoder holds a label-free handle on sink errors.** A probe trained on clean images recovers 2.60% of them at layer 12, and fewer at every earlier layer, against 74.1% on their clean partners. Their true class is gone at every depth.
- **The relevance maps don't localise class evidence.** For the same image, the predicted-class and true-class maps correlate at 0.90. The maps sit on high-norm artifact tokens.
- **Relevance-guided patch dropping hurts:** −14.09 points, against −3.99 for random dropping.
- **Layer-12 CLS is already the best retrieval key** of all 12 layers.
- **Same-photo artefact.** On ImageNet-C, 13% of layer-12 nearest neighbours are the same photo under another corruption. That is worth checking for Ramen's ImageNet-C gain.

## Files

| File | Job |
|---|---|
| `PREREGISTRATION.md` | measurements M1–M6 and hypotheses H1–H5 with thresholds, written before the results |
| `pairs.py` | `corrupted_rows()` (75,000 ImageNet-C rows in the seed-0 NoAdapt stream order) and `clean_rows()` (50,000 val); exact clean ↔ corrupted pairing via the original file names in the HF parquet |
| `vit.py` | `ViTInspector`: manual forward of `model.visual` with attention exposed (checked against `model.visual`), logit lens per layer, Chefer relevance, patch dropping |
| `extract.py` | one GPU pass per image set → `../results/sink_anatomy/{inc,clean}_{cls,patch_mean,rel_pred,rel_true,drop_rel,drop_rand}.npy`; prints the sanity checks |
| `artifact_tokens.py` | post-hoc: high-norm patch tokens vs relevance on a random 2,000 + 2,000 images → `artifact_tokens.csv`, `artifact_counts_*.npz` |
| `analysis.py` | `Anatomy` (groups, logit lens, divergence, key quality, probes, heatmaps, patch drop, sink sources), `ImageStats`, `image_stats_by_group`, `map_specificity`, `corruption_alignment_screen`, `artifact_screen` |
| `plots.py` | one function per figure (repo palette) |
| `figure_titles.py` | figure titles that state each finding |
| `notebook_text.py`, `interpretation.md` | markdown of the notebook (header, formulation, glossary; interpretation and verdicts) |
| `make_notebook.py` | writes `01_sink_anatomy.ipynb` |
| `01_sink_anatomy.ipynb` | results notebook (executed) |
| `ramen_capture.py` | re-runs Ramen (seed 0) unchanged and reads out the per-image adapted LayerNorm parameters of 200 fixed / 200 broken / 200 unchanged images → `ramen_capture.npz` |
| `ramen_maps.py` | relevance maps with the zero-shot and with each image's adapted encoder (4 maps per image) → `ramen_maps.npz` |
| `make_notebook_ramen.py`, `interpretation_ramen.md` | write `02_ramen_fixed_broken_heatmaps.ipynb` (galleries of fixed / broken images, map change, class similarity) |
| `logs/` | extraction and notebook logs (sanity lines) |

Reproduce (about 17 min of GPU, then about 3 min for the notebook):
```
CUDA_VISIBLE_DEVICES=1 setsid nohup python extract.py inc   > logs/extract_inc.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 setsid nohup python extract.py clean > logs/extract_clean.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python artifact_tokens.py
python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace 01_sink_anatomy.ipynb
```
`clean_pair_stats.csv` (low-level statistics of the 5,000 clean partners) was written by `ImageStats(paths).table()` with a `clean_idx` column.

## Data and sanity

- CLIP ViT-B/16 (`clip` package). Features and patch dropping run in fp16, as in Ramen NoAdapt. Relevance runs on an fp32 copy.
- Text head: ImageNet class names × the default template ensemble (the cached hubness head).
- ImageNet-C 5K at severity 5: 15 corruptions × the same 5,000 val photos = 75,000 rows. Clean ImageNet val: 50,000 images. The 45,000 clean images outside ImageNet-C are used only to fit the probes.
- Groups per corruption, with H_d = the 10 most-predicted classes:

  | group | definition | images |
  |---|---|---|
  | correct | | 20,463 (27.28%) |
  | sink | wrong, predicted into H_d, true class not in H_d | 12,824 |
  | other | wrong, predicted outside H_d | 41,603 |
  | hub-to-hub | wrong, both in H_d; left out | 110 |

- Sanity checks:
  - The manual forward matches `model.visual` to within 1.1e-3.
  - Dropping zero patches reproduces zero-shot exactly.
  - Layer-12 argmax agrees with the cached NoAdapt predictions on 99.40% of ImageNet-C and 99.80% of clean rows. Every disagreement is an fp16 near-tie (top-2 gap ≤ 0.04 logit units).
- Nothing depends on a seed. Zero-shot is seed-free, the probes and random drops use fixed seed 0, and no Ramen run is involved.

## Math

Encoder tokens after block $l$: $x^{(l)}\in\mathbb R^{197\times768}$. Attention of block $l$: $A^{(l)}$. Image feature: $z=\mathrm{norm}(\mathrm{ln\_post}(x^{(12)}_{\rm CLS})P)$. Text head rows: $w_c$. Zero-shot prediction: $\hat y=\arg\max_c 100\,z^\top w_c$.

- **M1, logit lens.** $u^{(l)}=\mathrm{norm}(\mathrm{ln\_post}(x^{(l)}_{\rm CLS})P)$, so $u^{(12)} = z$. $v^{(l)}$ is the same read-out of the mean patch token. Rank $r^{(l)}_c = 1+|\{c': u^{(l)\top}w_{c'} > u^{(l)\top}w_c\}|$.
- **M2, divergence.** $\cos(u^{(l)}(x_{\rm corr}), u^{(l)}(x_{\rm clean}))$. The centred version first subtracts the layer's mean clean-partner feature.
- **M3, retrieval keys.** Share of the 10 cosine nearest neighbours $\mathcal N^{(l)}_{10}(i)$ with $y_j=y_i$. Neighbours exclude the image itself and every row made from the same photo. Ramen retrieves with $\lVert z_i-z_j\rVert$, i.e. the $l=12$ keys.
- **M4, probe** *(uses clean labels; it measures information and is not a method).* $\arg\max_c(Vu^{(l)}+b)_c$, with $V,b$ fitted by cross-entropy on the 45,000 held-out clean images (AdamW, lr 1e-2, weight decay 1e-4, 300 epochs, inputs ×10).
- **M5, relevance** (Chefer et al. 2021). $R\leftarrow I$, then $R\leftarrow R+\mathbb E_h[(\nabla A^{(l)}\odot A^{(l)})^+]R$ for $l=1..12$, and $m_c=R_{\rm CLS,1:}$ for $s_c=100z^\top w_c$.
  - Concentration: share of the map in the top 10% of patches.
  - Object overlap: share of the map inside the top 20% of the clean image's true-class map.
- **M6, patch drop** *(label-free).* Remove the 39 patches (20%) with the largest $m_{\hat y}$ from the token sequence and re-encode. Control: 39 random patches.

## Results

| measure | result |
|---|---|
| sink errors | 12,824 of 54,537 errors (23.5%). CRT monitor absorbs 1,173 gaussian-noise errors from 625 classes (≤ 6 each). Clean partner right for 62.6% (all ImageNet-C photos: 68.1%) |
| low-level stats, sink vs other | AUROC 0.39–0.59 (noise sinks less colourful 0.39–0.41; snow/fog sinks less detailed 0.39–0.40) |
| H1 logit lens | sink true rank 58 at layer 12, 332 at layer 11, ≥ 391 before. Clean val top-1 at layer 11 is 6.9% (the lens is blind before layer 11) |
| H3 probe on sink errors | 2.60% at layer 12 (clean partners 74.1%, correct corrupted 52.5%), lower at every earlier layer. Layer-9 probe: 35.0% on clean, 4.1% on correct corrupted |
| divergence (centred cos, sink vs correct) | 0.25 vs 0.44 at layer 1; 0.17 vs 0.49 at layer 12 |
| H2 key quality, CLS | layer 12 8.40% same class (layer 11 4.20%, ≤ 2.50% before); clean 50.03%; 78.7% same corruption; 13.0% same photo if allowed |
| key quality, mean patch (post-hoc) | layer 12 10.37% (+1.97), clean 38.85% (−11.18); 33.9% same photo if allowed (39.2% with the leak) |
| map class-specificity | corr(predicted map, true map) 0.90 sink / 0.93 other; random pairs 0.01 |
| artifact tokens (post-hoc) | 8–14 per image at layers 8–12; 40–60% of CLS attention; 32% of the top-20 relevance patches (5.6× base rate) |
| H4 concentration | 0.27–0.33 in every corruption, sink ≈ correct |
| H5 patch drop | relevance −14.09 vs random −3.99 (pooled); worse in 15 of 15 corruptions; clean −19.99 vs −1.96. Sink errors fixed: 203 relevance vs 151 random |
| post-hoc reliability screen | cos to corruption mean, layer 12: AUROC 0.70 for errors, 0.574 within confidence deciles; layers 1–6: 0.49–0.52 |

## Why each result makes sense or not

- **H1 (logit lens).**
  - *Why it should help:* if the corruption only redirects the read-out late, earlier layers would still rank the true class high.
  - *What happened:* CLIP's intermediate CLS tokens are not in the output space; even clean images read at < 7% top-1 before layer 12. The test is weak, and the probes replace it.
  - *Verdict:* fails.
- **H3 (probe).**
  - *Why it should help:* a head trained on clean features could find class information the text head misses.
  - *What happened:* 2.60% on sink errors, below even hub-removed zero-shot (3–5%). The same probe gets 74.1% on the clean partners, so the probe works and the information is gone. Intermediate layers are *less* robust to corruption than layer 12 (layer 9: 35.0% → 4.1% even on correct images).
  - *Verdict:* fails; the evidence was lost in the feature, not in the head.
- **H2 (keys).**
  - *Why it should help:* earlier layers might be less dominated by the corruption.
  - *What happened:* the reverse. Layers 3–9 put 92–98% of neighbours in the same corruption, against 78.7% at layer 12.
  - *The leak:* the first run allowed same-photo neighbours, which inflated every number (CLS 19.66%, mean patch 39.23%). Ramen's ImageNet-C stream does contain those repeats, so this matters for interpreting Ramen there.
  - *Verdict:* fails.
- **H4, H5 (heatmaps, patch drop).**
  - *Why they should help:* if the sink evidence sits in identifiable patches (frost texture, snowflakes), removing them would free the true class.
  - *What happened:* the Chefer maps are not class-specific on CLIP (0.90 correlation). They follow salient, often background patches that overlap the high-norm artifact tokens, which hold global information. Dropping those damages every image, clean ones included.
  - *Hypothesis, not measured:* the damage comes from removing the artifact tokens themselves. Only their overlap with the top relevance patches was measured.
  - *Verdict:* H4 untestable with this map; H5 fails with the opposite sign.
- **What kind of images.** Sink errors come from almost every class, and their clean versions are as easy as average. They started further from their clean version at layer 1 (centred cos 0.25 vs 0.44) and never recovered. Read together: images the corruption hit harder at the pixel level, with weak low-level preference (slightly duller or smoother photos).

## What Ramen could act on

1. Don't pursue intermediate-layer keys, layer swapping, relevance masking or patch dropping for sink errors. Gains there need new information about the image (augmented views, another encoder), not a re-reading of CLIP's.
2. Replay Ramen on ImageNet-C with same-photo cache entries hidden from retrieval (`exclude_groups`), to measure how much of its +5.8 comes from the 15 repeats of each photo.
3. Weak, post-hoc: closeness to the corruption centre at layer 12 adds a little beyond confidence (0.574 within confidence deciles). Low odds, given that earlier centring and CSLS failed.

## Follow-up: heatmaps of Ramen's fixed and broken images (`02_ramen_fixed_broken_heatmaps.ipynb`)

- **What Ramen changes.** For each image Ramen takes one signSGD step on the encoder's 26 LayerNorm vectors, $\phi_i = \phi_0 - 0.01\,\mathrm{sign}(\hat g_i)$. So its heatmap is computed with that image's adapted encoder.
- **Sanity.** The re-run is 100.00% identical to the cached run (75,000 images). The rebuilt fp32 adapted encoder gives Ramen's prediction for 594 of 600 images; the 6 misses are ties ≤ 0.03.
- **The maps barely move, and equally for every outcome.** Median correlation between the zero-shot and Ramen maps is 0.79 for fixed, 0.80 for broken and 0.86 for unchanged images.
  - The encoder step alone gives 0.86 in all three categories.
  - The share of the map on the object changes by ≤ 0.006.
- **What differs is the class.** Ramen switches between near neighbours. Broken images: text cosine between true and Ramen class 0.756 (median), against 0.626 for random pairs. Fixed images: zero-shot class to true class 0.731.
- **Sink errors.** 1,443 of the 7,205 fixed images were sink errors (11.3% of all sink errors).
- **Verdict.** Ramen acts on the feature, not on where the encoder looks, as far as Chefer maps can show. Those maps are largely class-agnostic on CLIP.

## Limits

One encoder (ViT-B/16), severity 5 only, one attribution method (Chefer). The probes are linear. The artifact-token analysis and the reliability screen are post-hoc.
