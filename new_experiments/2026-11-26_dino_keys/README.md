# DINO keys: Ramen retrieval distances in DINOv2 space (2026-11-26)

**Question.** Ramen decides how close a cached entry is to the query by the Euclidean distance between their
CLIP image features. That distance does two jobs: it picks the k nearest entries of each class queue (search),
and it weights each retrieved gradient by exp(−β·d) (weight). Does measuring that distance in the embedding space of
a self-supervised vision model (DINOv2 ViT-B/14) instead of CLIP improve DomainNet accuracy?

**Pre-registered (before any full run)**: DomainNet, seed 0 screen, domain-averaged accuracy. A variant helps if
accuracy − Ramen > 0.11 (noise floor, 2 × range of Ramen over seeds 0–4), hurts if < −0.11, null otherwise.
β-matching rule: β_dino = 5 · median CLIP retrieved distance / median DINO retrieved distance on the smoke runs
→ 5 · 0.9771 / 1.3408 = **3.644** (`beta_matched.json`).

## Math

Baseline (Ramen, notation of the shared reference): $z_i$ = normalised CLIP feature of $x_i$, $g_i$ = its entropy
gradient, $H_i$ its entropy, filed into queue $\mathcal M_{\hat y_i}$ by its CLIP zero-shot prediction. Then

$$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}\,e^{-\beta\, d_{ij}}\,g_j,\qquad
\mathcal N_k^c(z_i)=\operatorname{top}k_{j\in\mathcal M_c}\big(-\lVert z_i-z_j\rVert\big),\quad d_{ij}=\lVert z_i-z_j\rVert$$

Variant: let $u_i = \phi(x_i)/\lVert\phi(x_i)\rVert$ with $\phi$ the frozen DINOv2 ViT-B/14 CLS token (same 224 crop,
ImageNet normalisation). Each entry stores both $z_j$ and $u_j$. Two switches:

| run | search $\mathcal N_k^c$ by | weight distance $d_{ij}$ | β |
|---|---|---|---|
| `dk_off` (== Ramen) | $\lVert z_i-z_j\rVert$ | $\lVert z_i-z_j\rVert$ | 5 |
| `dk_dino` (**the requested run**) | $\lVert u_i-u_j\rVert$ | $\lVert u_i-u_j\rVert$ | 5 |
| `dk_dino_search` | $\lVert u_i-u_j\rVert$ | $\lVert z_i-z_j\rVert$ | 5 |
| `dk_dino_weight` | $\lVert z_i-z_j\rVert$ | $\lVert u_i-u_j\rVert$ | 5 |
| `dk_dino_bmatch` | $\lVert u_i-u_j\rVert$ | $\lVert u_i-u_j\rVert$ | 3.644 |

Values $g_j$, entropies, filing, SignSGD step (η = 0.01), prediction and reset are Ramen's. DomainNet config:
K = 300, k = 10, fp16 priorities (default). Config keys: `search_space`, `weight_space` ∈ {clip, dino}, `beta`.

**Logged with true labels (diagnostic only, never used to predict)**: `true_share` = share of a sample's total
retrieval weight $\sum e^{-H_j}e^{-\beta d_{ij}}$ that sits on entries whose true label equals the sample's.

## Files

| file | job |
|---|---|
| `dk_spaces.py` | `ClipKeySpace`, `DinoV2KeySpace`: batch → unit-norm key vectors |
| `dk_cache.py` | `TwoSpaceCache(PriorityCache)`: search in one space, weight distance in another; stores true-label tags for logging |
| `dk_methods.py` | `RamenDinoKeys(Ramen)`: Ramen.forward with keys from the chosen spaces + per-sample retrieval log |
| `dk_registry.py` | local method lookup, falls back to `src/methods` |
| `dk_configs.py` | datasets, variants, pre-registration |
| `dk_experiment.py` | `DinoKeysExperiment`: run/load, sanity check, results table (harness subclass) |
| `run_dino_keys.py` | CLI runner (`--smoke`, `--runs`) |
| `beta_matched.json` | β-matching constants from the smoke runs |
| `test_cache.py` | CPU check: `TwoSpaceCache` (one space) == `PriorityCache` on random insert/evict/query sequences |
| `analysis.py` | tables from cached runs: per domain, weight shares, self/written decomposition, flips |
| `plots.py` | one function per figure |
| `make_notebook.py`, `interpretation.py` | write `01_dino_keys_domainnet.ipynb` (interpretation kept in its own file) |
| `01_dino_keys_domainnet.ipynb` | the report (executed) |
| `smoke/` | 200-per-domain smoke results |
| `logs/` | run logs (not in git) |

## Run

```bash
conda activate RAMEN; cd new_experiments/2026-11-26_dino_keys
CUDA_VISIBLE_DEVICES=0 python run_dino_keys.py DomainNet 0 --smoke smoke      # dk_off == Ramen, writes beta_matched.json
CUDA_VISIBLE_DEVICES=0 setsid nohup python run_dino_keys.py DomainNet 0 --runs dk_dino > logs/DomainNet_s0_gpu0.log 2>&1 < /dev/null &
```

## Results (DomainNet, seed 0, domain-averaged; floor 0.11)

| run | accuracy | vs Ramen | images vs Ramen | fixed / broken vs Ramen | weight on other right-class images | verdict |
|---|---|---|---|---|---|---|
| Ramen / `dk_off` | 56.80 | — | — | — | 2.1% | `dk_off` == Ramen on 596,006 of 596,006 |
| `dk_dino` | 57.33 | **+0.53** | +3,273 | 10,100 / 6,827 | 7.2% | helps |
| `dk_dino_search` | 56.70 | −0.10 | −286 | 6,107 / 6,393 | 3.0% | null |
| `dk_dino_weight` | 57.38 | **+0.58** | +3,564 | 7,531 / 3,967 | 6.3% | helps |
| `dk_dino_bmatch` | 57.04 | +0.24 | +1,615 | 7,949 / 6,334 | 3.9% | helps |
| `dk_clip_bsharp` (control, CLIP β 6.861) | 56.86 | +0.06 | +366 | 2,925 / 2,559 | 3.5% | null |
| `dk_clip_b10` (control, CLIP β 10) | 56.94 | +0.14 | +806 | 6,609 / 5,803 | 7.9% | helps (barely) |

The weight share column uses true labels (diagnostic). Both weight-space runs gain on all 6 domains.

## Why it makes sense or not

- **Why it should help:** the exp(−β d) weight decides how much each of the up-to 3,450 retrieved gradients counts;
  if DINOv2 distance tracks "same object" better than CLIP distance, more weight goes to gradients from images of the
  query's class.
- **What happened:** the weight space carries the whole effect (`dk_dino_weight` +0.58, `dk_dino_search` −0.10).
  Weight on other right-class images rises from 2.1% to 6.3–7.2%, and the gain sits on images that were never
  written to memory (+3,256 of +3,273 for `dk_dino`; only 168,423 of 596,006 images are written because of the fp16
  priority freeze), so it is not self-retrieval.
- **Sharpness control (pre-registered reading: DINO adds something if both CLIP runs stay below +0.47):** CLIP-only
  at the same sharpness gives +0.06 and at β = 10 +0.14, so about +0.5 of the +0.58 is DINOv2 space, not sharpening.
- **Not explained yet:** CLIP β = 10 puts even more weight on other right-class images (7.9% vs 6.3%) but gains only
  +0.14, so the right-class share alone does not explain the DINOv2 gain. Hypothesis (untested): DINOv2 down-weights
  CLIP neighbours that are close only because they share a domain.
- **Verdicts:** `dk_dino_weight` helps, `dk_dino` helps, `dk_dino_bmatch` helps (smaller), `dk_dino_search` null,
  CLIP β 6.861 null, CLIP β 10 +0.14. Seed 0 only (seed 1 of `dk_dino_weight` running 2026-11-27).

## History

- Smoke (1,200 images): `dk_off` == Ramen 100.00%; β-matching constants written.
- Full runs launched 2026-11-26 17:14 (`dk_dino`, `dk_dino_weight`, `dk_dino_bmatch`), then `dk_off` and
  `dk_dino_search` (these two log the self weight exactly; added mid-run, logging only). All finished by 19:48.
- Sharpness controls `dk_clip_bsharp`, `dk_clip_b10` launched 23:42 (reading fixed in `dk_configs.py` first),
  finished 00:22. `dk_dino_weight` seed 1 + NoAdapt seed 1 launched 23:42.
