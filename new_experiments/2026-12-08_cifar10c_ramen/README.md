# 2026-12-08 — Ramen baseline on CIFAR-10-C, reproduced on the A5000 server

**Question.** Does the baseline Ramen run on this server (2 × RTX A5000, torch 2.6, `tta` conda env) reproduce the
cached CIFAR-10-C results from 2026-10-05/06 (3090 machine)?

**Setup.** CIFAR-10-C, severity 5, 15 corruptions × 10,000 images = 150,000; 10 classes; CLIP ViT-B/32; mixed stream,
batch 100, `num_workers=4`; config `cfg/CIFAR10C/Ramen.yaml` (K = 7500, k = 50, β = 5, SignSGD lr 0.01). Seeds 0–4
(a seed sets the stream order); NoAdapt is seed-independent, so it was run for seed 0 only.

| File | Job |
|---|---|
| `run_ramen.py` | runs NoAdapt/Ramen through the `ramen_analysis` harness, writes to `./results` (shared cache untouched) |
| `compare.py` | compares `./results` with `new_experiments/results` per seed, per sample, per corruption |
| `logs/` | run logs |

**How to run (this server).**
```bash
export HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen
PY=/home/liyana/anaconda3/envs/tta/bin/python
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_ramen.py 0 2 4 --noadapt > logs/gpu0_s0_s2_s4.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 setsid nohup $PY run_ramen.py 1 3 > logs/gpu1_s1_s3.log 2>&1 < /dev/null &
$PY compare.py
```

## Results (domain-averaged accuracy, %)

| Seed | Method | This server | Cached (Oct) | Diff | Same prediction |
|---|---|---|---|---|---|
| 0 | NoAdapt | 61.32 | 61.36 | −0.04 | 149,310 of 150,000 (99.54%) |
| 0 | Ramen | 72.56 | 72.61 | −0.05 | 148,132 of 150,000 (98.75%) |
| 1 | Ramen | 72.68 | 72.68 | −0.01 | 148,206 of 150,000 (98.80%) |
| 2 | Ramen | 72.67 | 72.65 | +0.01 | 148,217 of 150,000 (98.81%) |
| 3 | Ramen | 72.55 | 72.53 | +0.02 | 148,135 of 150,000 (98.76%) |
| 4 | Ramen | 72.65 | 72.64 | +0.01 | 148,127 of 150,000 (98.75%) |

Ramen, seeds 0–4: mean 72.62 (range 72.55–72.68) on both machines. Noise floor 2·(max − min) = 0.26 here and 0.30 in
the cache. Ramen − NoAdapt = +11.24 (seed 0).

## Interpretation

- **Reproduced.** Every seed is within 0.05 of the cached value, well under the 0.30 floor, and the seed-mean is identical.
- **Not bitwise.** The stream order is identical (150,000 of 150,000 positions), but NoAdapt already disagrees on 690
  images (0.46%). Zero-shot has no adaptation and no randomness, so the differences come from numerics (GPU, torch/CUDA
  version) and not from Ramen. Ramen amplifies them to about 1.2% of predictions.
- **Consequence.** A variant run on this server must be compared against the baseline from `./results` (same
  machine), not against the October cache. Otherwise the "off = baseline, 100.00% identical" sanity check cannot pass.
