# 2026-11-29 · Raw-gradient (SGD) update instead of SignSGD, step-size sweep

**Question.** Ramen adapts each image with one SignSGD step, $\theta_i = \theta_0 - 0.01\,\operatorname{sign}(\hat g_i)$.
If the step follows the aggregated gradient itself, $\theta_i = \theta_0 - \eta\,\hat g_i$, does some $\eta$ match or
beat Ramen? Sweep: 15 values, $\eta \in \{1,2,5\}\times10^{-3\ldots1}$ ($10^{-3}$ to 50), on five datasets, seed 0.

**Verdict: hurts everywhere.** The best $\eta$ (picked with labels, so optimistic) is 1.3–6.0 points below Ramen,
3.8× to 28× the noise floor. Sign is the right update for Ramen's aggregated gradient. Close this direction.

## Results (seed 0, full streams, domain-averaged accuracy)

| Dataset | Zero-shot | Ramen | best $\eta$ | best raw-grad | vs Ramen (images) | floor | share of Ramen's gain | verdict |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10-C (150,000) | 61.36 | 72.61 | 0.05 | 67.96 | −4.66 (−6,983) | 0.31 | 59% | hurts |
| CIFAR-100-C (150,000) | 37.10 | 46.10 | 1 | 40.11 | −5.98 (−8,976) | 0.21 | 33% | hurts |
| ImageNet-C 5K (75,000) | 27.29 | 33.08 | 0.5 | 28.32 | −4.76 (−3,572) | 0.54 | 18% | hurts |
| DomainNet (596,006) | 55.37 | 56.80 | 0.5 | 55.48 | −1.31 (−9,127) | 0.11 | 8% | hurts |
| EuroSAT (27,000) | 48.07 | 62.63 | 0.1 | 56.84 | −5.79 (−1,563) | 1.51 | 60% | hurts |

No single corruption or domain (52 in total) has a best $\eta$ that beats Ramen. Full per-$\eta$ tables, the
per-domain breakdown and the figures are in `01_sgd_step_sweep.ipynb`.

Sanity check: in every dataset the run's own prediction and the arm `sign_0.01` equal the cached Ramen run on
100.00% of images (150,000 / 150,000 / 75,000 / 596,006 / 27,000).

## Method

**Ramen (baseline).** $\theta_0$ = LayerNorm affine weights and biases of the CLIP image encoder ($D = 39{,}936$).
$g_i = \nabla_\theta H_i|_{\theta_0}$ (entropy gradient) is written with key $z_i$ into the queue of the zero-shot
class $\hat y_i$. Retrieval takes the $k$ nearest entries of every non-empty queue $c \in C_i$, and
$$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}}\, g_j,\qquad
\theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i),\ \eta = 0.01,$$
then predict with $\theta_i$ and reset.

**Variant `grad_<η>`.** Only the update changes: $\theta_i(\eta) = \theta_0 - \eta\,\hat g_i$. Coordinate $d$ moves
$\eta|\hat g_{i,d}|$ instead of $\eta$. No true labels are used. Reference step sizes logged per image:
$\eta_{L2} = 0.01\sqrt D/\lVert\hat g_i\rVert_2$ (same L2 length as sign) and
$\eta_{\text{mean}} = 0.01/\operatorname{mean}_d|\hat g_{i,d}|$ (same mean move per coordinate).

**Why one pass is exact.** The memory stores zero-shot features and gradients filed by the zero-shot prediction. The
step never feeds back into it, so $\hat g_i$ is the same for every arm. `RamenUpdateSweep` wraps the model's
`step_and_zero_grad` (called by `Ramen.forward` right after $\hat g$ is set), predicts each arm from $\theta_0$, then
takes Ramen's own step. No Ramen code is copied.

| Symbol | Code | Config key | Value |
|---|---|---|---|
| $\eta$, rule | `Arm`, `SignRule`, `GradientRule` (`sweep_methods.py`) | `arms` | `('sign', 0.01)` + `('grad', η)` × 15 |
| $K$, $k$, $\beta$ | `cfg/<dataset>/Ramen.yaml` (unchanged) | `max_capacity`, `topk`, `beta` | C10 7,500/50/5 · C100 750/5/5 · IN-C 75/1/0 · DN 300/10/5 · EuroSAT 7,500/50/5 |

## Why it fails (from the logged $\hat g$ statistics)

**Why it could have helped.** Sign throws away magnitude. A raw step would move coordinates with strong, consistent
neighbour evidence further and leave weak ones alone.

**What actually happened.**
- **$\hat g$ is heavy-tailed.** For the median image the largest coordinate is 225× (CIFAR-10-C) to 807× (DomainNet)
  the mean coordinate. To move the typical coordinate as far as sign does, $\eta_{\text{mean}}$ would be 1.6
  (C10), 3.0 (EuroSAT), 44 (C100, IN-C) or 189 (DomainNet). At those steps the largest coordinates move by order 1
  and accuracy collapses, e.g. ImageNet-C 0.74% at $\eta = 10$, CIFAR-10-C 20.0% at $\eta = 1$.
- **The best $\eta$ is where the single largest coordinate moves about 0.02–0.1** ($\eta \times$ median max$|\hat g_d|$:
  C10 0.068, C100 0.054, IN-C 0.045, DN 0.022, EuroSAT 0.10). There the mean coordinate moves 0.00003–0.0003, i.e.
  30–400× less than Ramen's 0.01. A few large coordinates cap the step, and almost all of the 39,936 numbers barely
  move.
- **Worse on large label spaces.** $\hat g$ is averaged over all non-empty queues ($1/|C_i|$), so with 345–1,000
  classes it is small and dominated by its peaks. On DomainNet, $\eta = 0.1$ fixes 977 and breaks 863 of 596,006
  zero-shot predictions, so the step does almost nothing until it starts breaking images. The 10-class sets recover
  ~60% of Ramen's gain, DomainNet 8%.
- **Consistent with NSGD (2026-10, −3.8 / −5.8 on CIFAR-10/100-C).** Normalising to sign's L2 length lands in the
  collapse region, which is why NSGD failed too.
- Mechanism caveat: "the largest coordinates break the LayerNorms" is inferred from the max-coordinate statistics and
  where the collapse starts. Which layers' coordinates dominate was not logged (hypothesis).

**Not tested.** Intermediate rules between sign ($p = 0$) and raw ($p = 1$): $\operatorname{sign}(\hat g)|\hat g|^p$,
per-coordinate clipping, Adam-style normalisation. They can be added as arms without new method code (add a rule
class). Seeds 1–4 were not run: the gaps are 3.8–28× the floor.

## Files

| File | Job |
|---|---|
| `sweep_configs.py` | datasets (model, num_workers, floor), the $\eta$ grid, arms, pre-registered decision rule |
| `sweep_methods.py` | `UpdateRule` strategies (`SignRule`, `GradientRule`), `Arm`, `RamenUpdateSweep` (Ramen + per-arm predictions + $\hat g$ statistics, saved by `save_log`) |
| `sweep_registry.py` | local method lookup, falls back to the repo's `get_method_class` |
| `sweep_experiment.py` | `SweepExperiment`: run or load, align with cached NoAdapt/Ramen, sanity check, tables, $\hat g$ statistics |
| `run_sweep.py` | CLI runner (`--smoke <dir>` = 200 images per domain) |
| `plots.py` | accuracy vs $\eta$ per dataset, best-$\eta$ gap vs noise floor |
| `interpretation.py` | interpretation cell text |
| `make_notebook.py` | writes `01_sgd_step_sweep.ipynb` |
| `01_sgd_step_sweep.ipynb` | executed report |
| `logs/` | run logs, incl. the smoke/probe runs that set the grid (`smoke_*.log`, half-decade grid $10^{-3}$–$10^4$) |
| `smoke/` | smoke-run caches (200 images per domain) |

**Outputs** in `new_experiments/results/`: `<dataset>_<model>_mixed_nall_bs100_s0_sgdsweep.pkl` (the run's per-image
table; its `pred` is Ramen's) and `..._sgdsweep_sweep.npz` (per-arm `pred`/`conf` in run order, `g_l2`,
`g_absmean`, `g_absmax`, per-batch `moved_frac`).

**Reproduce.**
```bash
cd new_experiments/2026-11-29_sgd_step_sweep
CUDA_VISIBLE_DEVICES=0 python run_sweep.py ImageNetC5K 0 --smoke smoke      # sanity: 100.00% == Ramen
CUDA_VISIBLE_DEVICES=0 setsid nohup python run_sweep.py DomainNet,EuroSAT 0 > logs/gpu0.log 2>&1 < /dev/null &
python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace 01_sgd_step_sweep.ipynb
```
Run time per dataset (16 arms, RTX 3090): CIFAR-10-C 19 min, CIFAR-100-C 63 min, ImageNet-C 30 min,
DomainNet 95 min, EuroSAT 10 min.
