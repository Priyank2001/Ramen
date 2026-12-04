# Ramen on the standard VLM test-time-adaptation benchmark

**Question.** How does Ramen compare with the published VLM-TTA methods (TPT, TDA, DPE, BoostAdapter, PTA, DLAE, ...) on
the benchmark they all report? The Ramen paper (arXiv 2604.21728) evaluates only mixed corruption streams and DomainNet at
batch 100. This folder runs it on the literature's protocol instead.

**Protocol (as in the literature).**
- CLIP ViT-B/16.
- One stream per test set, shuffled by the seed.
- Batch size 1 is the comparable setting. Batch 100 is also run, to measure how much Ramen relies on retrieving batch-mates.
- 15 test sets:
  - ImageNet family: ImageNet val, -A, -V2, -R, -Sketch. A and R use their own 200-class heads.
  - 10 cross-domain datasets, using CoOp's test splits.
- Nothing under `src/` or `cfg/` is edited.

| File | Job |
|---|---|
| `benchmark_data.py` | Loaders returning the harness's single-domain interface. Covers CoOp split json, extracted parquet (Cars, SUN397), Aircraft official split, ImageNet val / V2 / wnid folders (A, R, Sketch) |
| `benchmark_specs.py` | `BENCHMARK`: per dataset loader, expected test size, #classes, prompt, literature zero-shot. `ramen_settings(C)`: the cache-settings rule |
| `benchmark_experiment.py` | `make_benchmark(name, seed, batch_size)`: harness subclass. Configs are built in Python. `build_method` works around the batch-1 bug (below) |
| `run_benchmark.py` | `--check-data` (no GPU), `--smoke` (drift guard + 200 images per dataset at bs 1 and 100, timing), or `<dataset> <seed> <run> --bs N` |
| `logs/` | run logs |

Data and provenance: `/data/priyank1/data/VLM_BENCH_README.md`. Run in conda env `RAMEN`:
`CUDA_VISIBLE_DEVICES=0 setsid nohup ~/miniconda3/envs/RAMEN/bin/python run_benchmark.py DTD 0 Ramen --bs 1 > logs/DTD_s0_bs1_Ramen.log 2>&1 < /dev/null &`

Cache files are named `VLMB_<dataset>_clip_vitbase16_mixed_nall_bs<bs>_s<seed>_<run>.pkl`, in `new_experiments/results/`. The `VLMB_` prefix keeps them apart from the earlier Food101 / Flowers102 / EuroSAT runs, which used other test splits.

## Fixed before any result (2026-11-27)

**Ramen cache settings: one rule, not tuned per dataset.**
- The paper's three corruption configs all hold capacity × classes = 75,000 entries: 7,500×10, 750×100 and 75×1,000.
- So `max_capacity = 75,000 // C`.
- (`topk`, `beta`) come from the paper setting nearest in log(#classes): CIFAR-10-C (50, 5), CIFAR-100-C (5, 5) or ImageNet-C (1, 0).
- Result per dataset:
  - EuroSAT: 7,500 / 50 / 5.
  - 37–200 classes (Pets, DTD, Caltech, Aircraft, Food, UCF, Flowers, Cars, A, R): 75,000 // C, topk 5, beta 5.
  - SUN397: 188 / 1 / 0.
  - ImageNet, V2, Sketch: 75 / 1 / 0.

**Other fixed settings.**
- SignSGD, lr 0.01, fp16 priorities (the repo default). Every stream is shorter than 65,520, so the fp16 freeze never triggers.
- **Prompts** are the per-dataset CoOp / TPT / TDA prompts (`benchmark_specs.py`). The ImageNet family uses the 7-template ensemble, as TDA / DPE do.
- **Not used:** no test-time augmentation (TPT / TDA / DPE / DLAE classify 63 augmented views on ImageNet sets). Any augmented run is a separate, labelled variant.

**Method (unchanged Ramen; notation as in the other experiment READMEs).** Per test image $x_i$:
- $z_i$: normalised CLIP feature. $p_i = \mathrm{softmax}(100\,z_i^\top W)$, with $\hat y_i = \arg\max p_i$.
- $g_i = \nabla_\theta H(p_i)$, where $\theta$ = all LayerNorm affine weights (39,936 for ViT-B/16).
- Write $(z_i, g_i, H_i)$ to queue $\mathcal M_{\hat y_i}$, which keeps its $K$ newest entries.
- Retrieve: $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$.
- Update: $\theta_i = \theta_0 - \eta\,\mathrm{sign}(\hat g_i)$.
- Predict with $\theta_i$, then reset to $\theta_0$.
- At batch 1, $C_i$ only ever holds earlier images plus $x_i$ itself, never batch-mates.

## Bug found: Ramen at batch size 1 (shared code, not fixed there)

In `src/models/ModelForBySampleTTA.py` lines 26–27 (LayerNorm) and 85–86 (BatchNorm), the per-sample parameters are
`self.weight.expand(max_batch_size, -1).contiguous()`. When `max_batch_size == 1` the expanded view is already contiguous,
so `.contiguous()` returns **the pretrained weight's own storage**.
- Every SignSGD step then overwrites the pretrained norm weights.
- `reset_parameters()` copies the damaged weights back, so the model drifts with every image.
- The harness sets `max_batch_size = batch_size`, so every batch-1 run is hit.

Measured effect: Ramen at batch 1 collapsed to 6.0% on a 200-image ImageNet subset (zero-shot 66.5%) and 7.5% on DTD (zero-shot 42.0%).
- **Fixed in src on 2026-11-27 at the user's request**: `.clone(memory_format=torch.contiguous_format)` instead of `.contiguous()` in both places.
  - Re-check, same DTD 40 images, model built directly without the workaround: `max_batch_size` 1 / 2 / 100 all give 37.5% with bit-identical logits.
  - 0 of 26 pretrained norm layers changed.
  - For `max_batch_size >= 2` the values and layout are unchanged, so batch-100 results are unaffected.
- No existing result is affected: every earlier run used batch 100.
- The official Ramen code likely has the same line; to check.

**Workaround here:** `BenchmarkExperiment.build_method` passes `max_batch_size = max(batch_size, 2)`; batches still hold one image.
- Check (DTD, 40 images, one at a time): built for 1, 10.0%; built for 2, 37.5%; built for 100, 37.5%. The 2 and 100 predictions are identical, and both match one batch of 40 (37.5%).
- `run_benchmark.py --smoke` starts with a drift guard: 10 single-image steps must leave all 26 norm layers' pretrained weights bit-identical.

## Smoke test (200 images per dataset, seed 0)
From `logs/smoke_gpu0.log` and `logs/smoke_gpu1.log` (2026-11-27). The drift guard passed on both GPUs. 200 images is far too few to compare methods: one image is 0.5 points.

| Dataset | Zero-shot bs1 | Ramen bs1 | Zero-shot bs100 | Ramen bs100 | Same zero-shot pred bs1 vs bs100 | Ramen bs1 s/img | Projected full bs1 (h) |
|---|---|---|---|---|---|---|---|
| ImageNet | 66.5 | 66.5 | 66.5 | 66.0 | 200/200 | 0.124 | 1.72 |
| ImageNet-A | 47.0 | 47.0 | 47.0 | 47.0 | 200/200 | 0.087 | 0.18 |
| ImageNet-V2 | 64.0 | 65.0 | 64.0 | 64.0 | 200/200 | 0.131 | 0.36 |
| ImageNet-R | 80.5 | 81.5 | 80.5 | 81.0 | 200/200 | 0.089 | 0.74 |
| ImageNet-Sketch | 56.0 | 56.5 | 56.0 | 55.5 | 200/200 | 0.127 | 1.80 |
| SUN397 | 61.0 | 63.5 | 61.5 | 62.0 | 199/200 | 0.097 | 0.54 |
| Stanford Cars | 60.0 | 60.5 | 59.5 | 62.5 | 199/200 | 0.087 | 0.19 |
| Flowers102 | 69.0 | 67.5 | 69.0 | 68.0 | 200/200 | 0.076 | 0.05 |
| DTD | 42.0 | 43.5 | 42.0 | 42.0 | 200/200 | 0.064 | 0.03 |
| Oxford Pets | 92.5 | 92.5 | 92.5 | 92.5 | 200/200 | 0.067 | 0.07 |
| UCF101 | 68.5 | 67.0 | 68.0 | 67.5 | 199/200 | 0.074 | 0.08 |
| Caltech101 | 94.5 | 96.0 | 94.5 | 96.0 | 200/200 | 0.076 | 0.05 |
| Food101 | 87.0 | 86.0 | 87.0 | 86.0 | 200/200 | 0.079 | 0.67 |
| Aircraft | 24.5 | 22.5 | 24.5 | 23.0 | 198/200 | 0.077 | 0.07 |
| EuroSAT | 45.5 | 54.5 | 45.0 | 55.5 | 199/200 | 0.054 | 0.12 |

- Every run completes at both batch sizes, and zero-shot is batch-size independent: 99–100% identical predictions, with the 1–2 flips per 200 coming from fp16 numerics.
- One seed of all 15 at batch 1 projects to about 6.7 GPU-hours. That is a lower bound for the 1,000-class sets: with 200 images most class queues are still empty, and every non-empty queue is searched for each image.
- Zero-shot on these subsets is in the range of the literature's CLIP rows. Full runs will check this properly.

## Post-hoc runs (decided after seeing results; labelled as such everywhere)
- **SUN397Ensemble** (added 2026-11-27): SUN397 with the 7-template ensemble instead of the pre-registered `a photo of a {}.`.
  - Why: our zero-shot was 62.27 vs PTA's CLIP baseline 66.31.
  - Re-scoring the saved zero-shot features shows the gap is the prompt: `a photo of the {}.` 64.81, CLIP's 2 SUN397 templates 65.10, 7-template ensemble 65.93, ensemble with mirror-style names 66.59.
  - Same cache settings as SUN397; cache files `VLMB_SUN397Ensemble_*`.
  - Runs on GPU 1 after its seed-0 queues finish (`run_sun397_ensemble.sh`).
  - Not part of the pre-registered 10-dataset average.

## Results (seed 0 only, full test sets, 2026-11-27)
Produced by `run_queue.sh` / `run_benchmark.py`; table printed by `python results_table.py`. All 45 runs (zero-shot bs 100, Ramen bs 1, Ramen bs 100) exited 0, and no log has a traceback or OOM. Zero-shot = NoAdapt bs 100.

| | ImageNet | A | V2 | R | Sketch | Flowers | DTD | Pets | Cars | UCF | Caltech | Food | SUN397 | Aircraft | EuroSAT | OOD avg (4) | Cross avg (10) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Zero-shot (ours) | 68.81 | 50.68 | 62.33 | 77.81 | 48.43 | 70.69 | 44.15 | 89.10 | 65.55 | 67.54 | 93.31 | 85.88 | 62.27 | 24.72 | 48.33 | 59.81 | 65.15 |
| Ramen bs 1 | 68.94 | 53.11 | 62.34 | 79.59 | 49.73 | 70.52 | 44.50 | 89.02 | 65.22 | 68.60 | 93.59 | 86.18 | 64.09 | 23.94 | 64.58 | 61.19 | 67.02 |
| Ramen bs 100 | 68.93 | 53.17 | 62.50 | 79.61 | 49.70 | 71.34 | 44.56 | 89.04 | 65.12 | 68.65 | 93.39 | 86.20 | 64.22 | 23.76 | 64.78 | 61.25 | 67.10 |
| Gain bs 1 | +0.13 | +2.43 | +0.01 | +1.78 | +1.30 | −0.16 | +0.35 | −0.08 | −0.34 | +1.06 | +0.28 | +0.29 | +1.82 | −0.78 | +16.25 | +1.38 | +1.87 |
| TDA (lit.) | 69.51 | 60.11 | 64.67 | 80.24 | 50.54 | 71.50 | 45.09 | 89.37 | 67.03 | 70.82 | 94.08 | 86.27 | 67.81 | 25.32 | 62.51 | 63.89 | 67.98 |
| DPE (lit.) | 71.91 | 59.63 | 65.44 | 80.40 | 52.26 | 75.07 | 54.20 | 91.14 | 67.31 | 70.44 | 94.81 | 86.17 | 70.07 | 28.95 | 55.79 | 64.43 | 69.40 |
| PTA (lit.) | 70.28 | 61.15 | 64.85 | 80.79 | 51.00 | 75.23 | 47.70 | 91.06 | 68.55 | 73.12 | 94.81 | 86.44 | 69.21 | 26.10 | 61.57 | 64.45 | 69.38 |

Post-hoc SUN397Ensemble: zero-shot 65.95, Ramen bs 1 66.26 (+0.31), bs 100 66.19 (+0.24). Literature CLIP baseline 66.31.

**Reading (single seed, no noise floor yet).**
- **Batch size does not matter.** bs 1 and bs 100 differ by at most 0.82 (Flowers), and the averages by 0.06–0.08. Ramen's gain does not come from retrieving batch-mates.
- **Gain over own zero-shot, cross-domain average: Ramen +1.87, TDA +2.34, BoostAdapter +3.03, PTA +3.74, DPE +3.75** (literature gains are over their "CLIP dagger" row).
  - EuroSAT (+16.25) carries most of it. Without EuroSAT, the other 9 average **+0.27**.
  - Ramen hurts the fine-grained sets: Aircraft −0.78, Cars −0.34, Flowers −0.16, Pets −0.08.
- **SUN397's +1.82 is mostly repairing the weak single prompt.** With the ensemble prompt, the gain falls to +0.31, and Ramen ends at the literature's plain-CLIP number (66.26 vs 66.31).
- **ImageNet family.** Ramen helps where the style shifts: A +2.43, R +1.78, Sketch +1.30. It gives nothing on ImageNet (+0.13) or V2 (+0.01).
  - The literature's gains are over a single-prompt CLIP baseline about 2.6 below our ensemble, so they are not directly comparable.
  - In absolute terms Ramen is behind TDA, DPE and PTA on every ImageNet set. The largest gap is A: 53.1 vs 60–61, where those methods classify 63 augmented views.
- **Absolute standing.** The cross-domain average of 67.02 sits between GS-Bias (67.03) and MTA/BCA (65.9). It is below TDA (67.98), BoostAdapter (68.68), PTA (69.38) and DPE (69.40). It is above them only on EuroSAT (64.58 vs PTA 61.57, TDA 62.51, but below TCA 70.43).

**Verdict (seed 0 screen).** On this benchmark Ramen is a mid-table method. It is clearly competitive on EuroSAT and on style-shifted ImageNet variants, null on near-ImageNet and most cross-domain sets, and slightly harmful on fine-grained ones. Needs seeds 1–4 for noise floors before any claim.
