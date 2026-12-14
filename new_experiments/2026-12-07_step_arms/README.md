# 2026-12-07 · Where and how Ramen's step is applied (step-arm sweep)

**Question.** Ramen keeps a good push vector $\hat g$ (its sign step fixes images even at small cosine with the
true-label gradient), but it moves *every* LayerNorm parameter of the CLIP visual encoder by $\pm\eta$, once.
Does moving only part of the encoder, or re-querying the memory after the step and stepping again, do better?

**Pre-registered (2026-12-07, before any result; seed-0 screen per dataset, domain-averaged):**
- **H1 (late-only step):** `late − ramen` > floor **and** `late − rand_9of26` > floor.
  Motivation: early CLIP layers are less corruption-robust than late ones (`2026-12-06_sink_anatomy`: layer-9 probe
  35% clean → 4% on correctly classified corrupted images), so moving them may cause breaks.
- **H2 (re-query):** `requery_2step − ramen` > floor **and** `requery_2step − double_step` > floor
  (the second test rules out "just a larger step").
- Every other arm is descriptive (where Ramen's gain lives). A dataset that passes H1 or H2 gets seeds 1–4 with the
  same rule plus 5/5 seeds positive.
- Floors (2 × range of Ramen over seeds 0–4): ImageNet-C 5K 0.54, DomainNet 0.11.

## Files

| File | Job |
|---|---|
| `sa_configs.py` | `DATASETS` (model, workers, floor), the 18 `ARMS`, the pre-registered tests (comment) |
| `sa_methods.py` | `LayerNormLayout` (flat gradient ↔ LayerNorm names), step arms (`MaskStepArm`, `RandomMaskStepArm`, `RequeryStepArm`, `RepeatStepArm`), `RamenStepSweep(Ramen)` |
| `sa_registry.py` | Local method lookup (`RamenStepSweep` → base config `Ramen.yaml`); `src/methods/` untouched |
| `sa_experiment.py` | `StepSweepExperiment`: run/load, `sanity_check()`, `table()`, `verdicts()`, `requery_diagnostics()`, `per_domain()` |
| `run_step_sweep.py` | CLI runner (`--smoke <dir> --capacity N` for a small-memory smoke test) |
| `gpu_queue.sh` | Launches the queued jobs (this sweep + DINO-weight seeds 2–4) when a shared GPU has enough free memory |
| `logs/`, `smoke/` | Run logs and smoke artifacts |

## How to run

```bash
cd new_experiments/2026-12-07_step_arms
PY=~/miniconda3/envs/RAMEN/bin/python
CUDA_VISIBLE_DEVICES=0 $PY run_step_sweep.py ImageNetC5K 0 --smoke smoke --capacity 10    # asserts == Ramen
CUDA_VISIBLE_DEVICES=1 setsid nohup $PY run_step_sweep.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &
setsid nohup bash gpu_queue.sh > logs/gpu_queue.log 2>&1 < /dev/null &                    # or: wait for free GPUs
```

## Math

Baseline Ramen (per test image $i$, one batch at a time; values are entropy gradients at $\theta_0$):

$$\hat g_i=\frac{1}{|\mathcal C_i|}\sum_{c\in\mathcal C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}\,e^{-\beta d_{ij}}\,g_j,
\qquad \theta_i=\theta_0-\eta\,\operatorname{sign}(\hat g_i),\qquad \hat y_i=\arg\max_c\, s_c\big(f(x_i;\theta_i)\big)$$

- $\theta\in\mathbb R^{D}$: the affine parameters of the 26 LayerNorms of the CLIP ViT visual encoder
  ($D = 26 \times 2 \times 768 = 39{,}936$), per sample; $\theta_0$ = pretrained values.
- $z_i = f(x_i;\theta_0)$ normalised image feature; $\mathcal N_k^c(z)$ = the $k$ nearest entries of queue $c$
  (queues filed by zero-shot prediction); $\mathcal C_i$ = non-empty queues; $H_j$ entropy, $d_{ij}$ distance.
- $\eta$ = `lr` 0.01 (SignSGD); ImageNet-C: $k=1,\ \beta=0$, 75 per queue; DomainNet: $k=10,\ \beta=5$, 300 per queue.

Step arms (each starts from $\theta_0$ and uses the same $\hat g_i$, memory and retrieval as Ramen):

| Arm | Adapted parameters | Code |
|---|---|---|
| `ramen` | $\theta_0-\eta\,s(\hat g_i)$, $s=\operatorname{sign}$ | `MaskStepArm` (all coordinates) |
| mask arm $S$ | $\theta_0-\eta\,s(\hat g_i)\odot m_S$, $m_S\in\{0,1\}^D$ = 1 on the LayerNorms in $S$ | `MaskStepArm(blocks, kinds, parts)` |
| `rand_<n>of26` (control) | $\theta_0-\eta\,s(\hat g_i)\odot m_R$, $m_R$ a fixed random coordinate mask with $\lVert m_R\rVert_0=\tfrac{n}{26}D$ (drawn once per run, `ctrl_seed` = seed) | `RandomMaskStepArm(frac)` |
| `requery_2step` | $\theta^{(1)}_i=\theta_0-\eta\,s(\hat g_i)$; $z'_i=f(x_i;\theta^{(1)}_i)$; $\hat g'_i$ = the Ramen sum above with $z'_i$ in place of $z_i$; $\theta_i=\theta^{(1)}_i-\eta\,s(\hat g'_i)$ | `RequeryStepArm(keep_first=True)` |
| `requery_only` | $\theta_0-\eta\,s(\hat g'_i)$ | `RequeryStepArm(keep_first=False)` |
| `double_step` (control) | $\theta_0-2\eta\,s(\hat g_i)$ | `RepeatStepArm(n=2)` |

Mask sets $S$ (block index: `ln_pre` = −1, `resblocks.b` = $b$, `ln_post` = 12): `early` = $\{-1,\dots,3\}$ (9 LNs),
`mid` = $\{4,\dots,7\}$ (8), `late` = $\{8,\dots,12\}$ (9), `no_early` / `no_late` = complements (17 each),
`ln_attn` = all `ln_1` (12, before attention), `ln_mlp` = all `ln_2` (12, before the MLP), `ln_post` (1),
`weight_only` = all scales $\gamma$ (13 LN-equivalents), `bias_only` = all shifts $\beta$ (13).
The re-query values $g_j$ stay the stored $\theta_0$ gradients; only retrieval uses the adapted feature $z'_i$.

**ORACLE (logging only, never used by an arm):** $g^{CE}_i=\nabla_\theta\,\mathrm{CE}(f(x_i;\theta_0),y_i)$ and
$\cos(-(\theta_i-\theta_0),\,g^{CE}_i)$ per arm: does the arm's total update point down the true-label loss.

Re-query diagnostics (label-free): $\cos(\hat g_i,\hat g'_i)$, the fraction of coordinates where
$s(\hat g_i)=s(\hat g'_i)$, and the feature drift $1-\cos(z_i,z'_i)$.

## Sanity checks
- Every batch in the smoke run re-aggregates $\hat g$ from Ramen's own query and asserts it equals Ramen's
  gradient exactly (`check_agg`), so `requery_*` use exactly Ramen's aggregation.
- `run == cached Ramen` and `ramen == cached Ramen` must be 100.00% (smoke and full).
- The smoke test shrinks the memory (`--capacity`) for **both** Ramen and the sweep because the shared GPUs have
  ~7 GB free; full runs use `cfg/<dataset>/Ramen.yaml` unchanged.
- CPU check of the masks: `early`/`late` 13,824 coordinates (9 LNs), `mid` 12,288, `ln_attn`/`ln_mlp` 18,432,
  `ln_post` 1,536, `weight_only`/`bias_only` 19,968; each random control matches its size.

## Status
- 2026-12-07: GPUs shared with other users' servers (16.9 / 21.7 / 21.7 GB used). The first smoke attempt and
  the DINO seed-2 launch hit CUDA OOM. `gpu_queue.sh` now waits for ≥ 14–15 GB free and launches, in order:
  ImageNet-C smoke → full s0, DINO-weight DomainNet s2, DomainNet smoke → full s0, DINO s3, DINO s4.

## Results
Pending.
