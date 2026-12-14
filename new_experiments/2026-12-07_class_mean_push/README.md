# 2026-12-07 · Aligning Ramen's active-set push vector with causal visual class means

**Question.** Ramen weights all non-empty class queues equally ($1/|C_i|$), drowning out the true-class queue on
100–1,000 classes (`2026-11-18_grad_alignment`: median $\cos(\hat g_i, g^{CE}_i) \approx 0$ on zero-shot-wrong images).
`RamenActive` (`prob`, $T=3$) improves on ImageNet-C (+0.62) and DomainNet (+0.24) by weighting queues with zero-shot
text probabilities $\operatorname{softmax}(s_i / 3)$, which still inherit CLIP's modality gap and corruption/sink bias,
and still admit misfiled ("Trojan-horse") entries inside each queue $c$ that sit close to query $z_i$ but far from queue
$c$'s visual class mean $\mu_c$. Can **causal visual class means** $\mu_c$ maintained from Ramen's own memory queues
align $\hat g_i$ closer to the ORACLE true-label gradient $g^{CE}_i$ and beat Ramen (and `zs_prob`) by more than the
noise floor?

**Design.** Single-pass multi-arm sweep (`RamenClassMeanSweep`) on Ramen's exact unchanged memory: one GPU pass evaluates
10 arms (2 baselines, 5 class-mean proposals, 1 matched random control, 2 ORACLE upper bounds) while logging per-image
ORACLE $\cos(\hat g_i, g^{CE}_i)$, true-class queue weight $w_{i, y_i}$, effective queue count $N_{\text{eff}}$, and
offline causal class-mean classifier accuracy. Nothing in `src/`, `cfg/`, or shared `new_experiments/*.py` is edited.

## Files

| File | Job |
|---|---|
| `cm_configs.py` | `DATASETS` (model, `num_workers`, noise floors), `RUN_NAME`, and the 10-arm `ARMS` specification |
| `cm_methods.py` | `MeanCache(PriorityCache)` ($O(1)$ running visual class mean), 10 strategy arms (`PushArm`), and `RamenClassMeanSweep(Ramen)` |
| `cm_registry.py` | Local method lookup (`RamenClassMeanSweep` -> base config `Ramen.yaml`), leaving `src/methods/` untouched |
| `cm_experiment.py` | `ClassMeanExperiment`: `LocalMethodsMixin`, `sanity_check()`, `frame()`, `table()`, `offline_proto_table()`, `per_domain()` |
| `run_class_mean.py` | CLI runner: `--smoke <dir>` (200/domain, asserts 100.00% match with cached Ramen) and full seed runs |
| `plots.py` | Dot plot vs noise floor, ORACLE $\cos(\hat g, g^{CE})$ alignment bars, fixed-vs-broken diverging bars |
| `make_notebook.py` | Generates numbered notebooks following `.claude/skills/ramen-experiment/references/notebook.md` |
| `03_class_mean_push_eurosat.ipynb` | Executed EuroSAT seed-0 notebook (27,000 images) |
| `logs/`, `smoke/` | Run logs (`EuroSAT_s0.log`, `ImageNetC5K_s0.log`) and 3,000-image CIFAR-100-C smoke artifacts |

## How to run

```bash
cd new_experiments/2026-12-07_class_mean_push
PY=~/miniconda3/envs/RAMEN/bin/python
CUDA_VISIBLE_DEVICES=2 $PY run_class_mean.py CIFAR100C 0 --smoke smoke
CUDA_VISIBLE_DEVICES=2 setsid nohup $PY run_class_mean.py EuroSAT 0 > logs/EuroSAT_s0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=2 setsid nohup $PY run_class_mean.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES= $PY make_notebook.py ImageNetC5K 0 && CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_class_mean_push_imagenetc.ipynb
CUDA_VISIBLE_DEVICES= $PY make_notebook.py EuroSAT 0 && CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 03_class_mean_push_eurosat.ipynb
```

## Math

**Ramen baseline** (`references/ramen.md` notation): $z_i = f_{\theta_0}(x_i)/\lVert f_{\theta_0}(x_i)\rVert_2$,
$s_i = 100\,z_i^\top W$, $p_i = \operatorname{softmax}(s_i)$, $\hat y_i = \arg\max_c p_{ic}$,
$H_i = -\sum_c p_{ic}\log p_{ic}$, $g_i = \nabla_\theta H_i|_{\theta_0}$. Write $(z_i, g_i, H_i, \pi_i)$ into
$\mathcal M_{\hat y_i}$ before retrieval; retrieve $k$ nearest entries $\mathcal N_k^c(z_i)$ per non-empty queue
$c \in C_i$ ($d_{ij} = \lVert z_i - z_j\rVert_2$); aggregate
$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$; step
$\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$ ($\eta = 0.01$), predict, reset.

**Variants** keep filing and $\mathcal N_k^c(z_i)$ identical to Ramen and change only queue weight $w_{ic}$ and/or
entry-purity factor $u_{ij}$:
$$\hat g_i^{(a)} = \sum_{c\in C_i} w_{ic}^{(a)} \sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} u_{ij}^{(a)}\, g_j$$

- **Causal global visual class mean** (per-query std-matched to $s_i$ so image-image and image-text cosines share temperature $T$):
  $$\mu_c = \operatorname{norm}\!\left(\sum_{m\in\mathcal M_c} e^{-H_m} z_m\right),\quad
  \bar\mu = \frac{1}{|C_i|}\sum_{c\in C_i}\mu_c,\quad
  \tilde s_{ic}^{\text{cm}} = \operatorname{norm}(z_i - \bar\mu)^\top \operatorname{norm}(\mu_c - \bar\mu),\quad
  s_{ic}^{\text{cm}} = \frac{\tilde s_{ic}^{\text{cm}} - \operatorname{mean}(\tilde s_i^{\text{cm}})}{\operatorname{std}(\tilde s_i^{\text{cm}})}\operatorname{std}(s_i)$$
- **Query-local active-set class mean** $\mu_c^{\text{loc}}(z_i) = \operatorname{norm}(\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} z_j)$, centered and std-matched identically to form $s_{ic}^{\text{loc}}$.
- `ramen`: $w_{ic} = 1/|C_i|$, $u_{ij} = 1$ (exact baseline).
- `zs_prob`: $w_{ic} = \operatorname{softmax}(s_i / 3)_c$, $u_{ij} = 1$ (`RamenActive` `prob`, $T=3$).
- `cm_global` / `cm_local`: $w_{ic} = \operatorname{softmax}(s_i^{\text{cm}} / 3)_c$ or $\operatorname{softmax}(s_i^{\text{loc}} / 3)_c$, $u_{ij} = 1$.
- `cm_blend`: $w_{ic} = \operatorname{softmax}((0.5\,s_i + 0.5\,s_i^{\text{cm}})/3)_c$, $u_{ij} = 1$.
- `cm_trojan`: $w_{ic} = 1/|C_i|$, $u_{ij} = \exp(\gamma(z_j^\top \mu_c - 1))$ ($\gamma = 5.0$).
- `cm_blend_trojan`: `cm_blend` queue weights + `cm_trojan` entry factor.
- `ctrl_perm` (**matched random control**): per-query random permutation of `cm_global` weights across $C_i$ (exact same $N_{\text{eff}}$).
- `oracle_cm_true` (**ORACLE**, uses true labels $y$): `cm_global` with $\mu_c^{\text{true}} = \operatorname{norm}(\sum_{m: y_m=c} e^{-H_m} z_m)$.
- `oracle_true_q` (**ORACLE**, uses true labels $y$): $w_{ic} = \mathbb 1[c = y_i]$ if $y_i \in C_i$, else $1/|C_i|$.

## Sanity checks

- `CIFAR100C` smoke (3,000 images): `run == cached Ramen` on **3,000 of 3,000 (100.00%)**; `ramen == cached Ramen` on **3,000 of 3,000 (100.00%)**.
- `EuroSAT` full seed 0 (27,000 images): `run == cached Ramen` on **27,000 of 27,000 (100.00%)**; `ramen == cached Ramen` on **27,000 of 27,000 (100.00%)**.
- `ImageNetC5K` full seed 0 (75,000 images): `run == cached Ramen` on **75,000 of 75,000 (100.00%)**; `ramen == cached Ramen` on **75,000 of 75,000 (100.00%)**.

## Results (seed 0, domain-averaged accuracy)

### ImageNet-C 5K (75,000 images, 1,000 classes, ViT-B/16, $k=1$; NoAdapt 27.29%, Ramen 33.08%, noise floor 0.54 pts)

| Arm | Acc (%) | vs Ramen (pts) | vs Ramen (img) | Fixed / Broken vs ZS | $\cos(\hat g, g^{CE})$ ZS-wrong | $\cos(\hat g, g^{CE})$ ZS-right | $N_{\text{eff}}$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ramen` | 33.08 | 0.00 | 0 | 7,205 / 2,864 | +0.0384 | +0.1891 | 996.0 | baseline |
| `zs_prob` ($T=3$) | 33.59 | +0.51 | +384 | 7,005 / 2,280 | +0.0314 | +0.4371 | 485.1 | null (< 0.54 on s0) |
| **`cm_global`** | **33.77** | **+0.69** | **+517** | **7,109 / 2,251** | +0.0337 | +0.4029 | 408.6 | **works (> 0.54)** |
| **`cm_local`** | **33.67** | **+0.59** | **+443** | **6,561 / 1,777** | +0.0328 | +0.6769 | 149.9 | **works (> 0.54)** |
| **`cm_blend`** | **33.79** | **+0.71** | **+536** | **7,093 / 2,216** | +0.0327 | +0.4386 | 505.4 | **works (> 0.54, best)** |
| `cm_trojan` | 33.01 | −0.07 | −49 | 7,124 / 2,832 | +0.0375 | +0.1888 | 996.0 | null ($k=1$) |
| **`cm_blend_trojan`** | **33.67** | **+0.59** | **+444** | **7,063 / 2,278** | +0.0324 | +0.4227 | 505.4 | **works (> 0.54)** |
| `ctrl_perm` (control) | 32.58 | −0.50 | −376 | 6,840 / 2,875 | +0.0374 | +0.1731 | 408.6 | null/neg (valid control) |
| `oracle_cm_true` (ORACLE) | 34.49 | +1.41 | +1,058 | 7,590 / 2,191 | +0.0352 | +0.3593 | 509.7 | ORACLE ceiling |
| `oracle_true_q` (ORACLE) | 47.25 | +14.17 | +10,631 | 16,330 / 1,358 | +0.0633 | +0.9590 | 1.0 | ORACLE ceiling |

Causal class-mean classifiers alone (no gradient step) on ImageNet-C 5K: `zero_shot` 27.29% (20,468) vs `cm_global_top1` 21.73% (16,296), `cm_local_top1` 27.31% (20,486), `cm_blend_top1` 26.25% (19,688), `oracle_cm_top1` 30.67% (23,003).

### EuroSAT (27,000 images, 10 classes, ViT-B/16, $k=50$; NoAdapt 48.07%, Ramen 62.63%, noise floor 1.51 pts)

| Arm | Acc (%) | vs Ramen (pts) | vs Ramen (img) | Fixed / Broken vs ZS | $\cos(\hat g, g^{CE})$ ZS-wrong | $\cos(\hat g, g^{CE})$ ZS-right | $N_{\text{eff}}$ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ramen` | 62.63 | 0.00 | 0 | 5,007 / 1,075 | +0.1003 | +0.4906 | 10.0 | baseline |
| `zs_prob` ($T=3$) | 59.53 | −3.10 | −836 | 4,158 / 1,062 | +0.0622 | +0.5823 | 8.1 | hurts |
| `cm_global` | 63.19 | +0.56 | +152 | 4,955 / 871 | +0.1120 | +0.5803 | 7.5 | null (< floor) |
| `cm_local` | 60.84 | −1.79 | −484 | 4,409 / 961 | +0.0756 | +0.5895 | 7.2 | hurts |
| `cm_blend` | 61.27 | −1.36 | −366 | 4,520 / 954 | +0.0879 | +0.5850 | 8.0 | null |
| **`cm_trojan`** | **64.93** | **+2.30** | **+622** | **5,564 / 1,010** | **+0.1302** | **+0.4893** | **10.0** | **works (> 1.51)** |
| `cm_blend_trojan` | 63.42 | +0.79 | +214 | 5,067 / 921 | +0.1219 | +0.5814 | 8.0 | null (< floor) |
| `ctrl_perm` (control) | 59.79 | −2.84 | −768 | 4,945 / 1,781 | +0.0953 | +0.4306 | 7.5 | hurts (valid control) |
| `oracle_cm_true` (ORACLE) | 64.50 | +1.87 | +504 | 5,210 / 774 | +0.1222 | +0.5910 | 7.2 | ORACLE ceiling |
| `oracle_true_q` (ORACLE) | 89.51 | +26.89 | +7,259 | 11,549 / 358 | +0.3663 | +0.6599 | 1.0 | ORACLE ceiling |

Causal class-mean classifiers alone (no gradient step) on EuroSAT: `zero_shot` 48.07% (12,978) vs `cm_global_top1` **61.07%** (16,488, +13.00 pts), `cm_local_top1` 48.79%, `cm_blend_top1` 55.16%, `oracle_cm_top1` 58.42%.

## Why it makes sense or not (per method, tied to measured numbers)

- **`cm_global` (+0.69 IN-C, +0.56 EuroSAT) and `cm_blend` (+0.71 IN-C, −1.36 EuroSAT):**
  - *Why it should help:* Weighting queues by centered visual class means $\operatorname{norm}(z_i - \bar\mu)^\top \operatorname{norm}(\mu_c - \bar\mu)$ removes the shared corruption/modality offset $\bar\mu$ and concentrates the push vector on visually plausible queues instead of diluting across all 1,000 queues ($1/|C|$).
  - *What happened:* On **ImageNet-C 5K** (1,000 classes), `cm_blend` (**+0.71 pts / +536 img**) and `cm_global` (**+0.69 pts / +517 img**) both cleared the 0.54 noise floor, beat `zs_prob` ($T=3$, +0.51 pts) by +0.20 / +0.18 pts, and beat the matched random control `ctrl_perm` (−0.50 pts) by **+1.22 / +1.19 pts**—capturing ~50% of the `oracle_cm_true` ceiling (+1.41 pts). Crucially, the gain comes primarily from **protecting zero-shot-right images** (`cm_blend` breaks 2,216 vs Ramen's 2,864, **−648 fewer breaks**; `cos_u_right` rises from +0.189 to +0.439) while keeping fixes nearly intact (7,093 vs 7,205). Notice that `cm_global` is the **only** queue-weighting arm that stays positive on **both** ImageNet-C (+0.69) and EuroSAT (+0.56), whereas `zs_prob` collapses by −3.10 pts on EuroSAT.
  - *What did NOT happen:* On ImageNet-C zero-shot-wrong images, median `cos_u_wrong` stayed ~0.033 (slightly *below* Ramen's 0.0384, though above `zs_prob`'s 0.0314)—because even `oracle_cm_true` only reaches `0.0352` at $N_{\text{eff}} \approx 510$. Most of the accuracy gain from soft queue reweighting ($T=3$) is variance reduction and right-image protection, not flipping wrong-image gradient direction.
- **`cm_local` (+0.59 IN-C, −1.79 EuroSAT):**
  - *Why it should help:* Same-domain active-set centroids $\mu_c^{\text{loc}}(z_i)$ adapt to the query's corruption.
  - *What happened:* Cleared the floor on ImageNet-C (+0.59 pts) with the fewest broken images of any label-free arm (**1,777 vs 2,864**, `cos_u_right` = **+0.677**), but sharper concentration ($N_{\text{eff}} = 149.9$) also fixed 644 fewer wrong images than Ramen (6,561 vs 7,205), and hurt on EuroSAT (−1.79 pts).
- **`cm_trojan` (−0.07 IN-C, +2.30 EuroSAT):**
  - *Why it should help:* Downweighting retrieved entries far from their queue's class mean $\mu_c$ suppresses misfiled outliers within each queue's $k$-NN sum.
  - *What happened:* **Regime-dependent on $k$**: on EuroSAT ($k = 50$ neighbors per queue), `cm_trojan` cleared the 1.51 floor (**+2.30 pts / +622 img**, beating `oracle_cm_true`), lifted `cos_u_wrong` from +0.100 to +0.130, and fixed +557 more images while breaking 65 fewer. On ImageNet-C ($k = 1$), there is only one neighbor per queue so intra-queue outlier filtering cannot operate (`−0.07 pts`, null).
- **ORACLE upper bounds (`oracle_cm_true` +1.41 IN-C / +1.87 EuroSAT; `oracle_true_q` +14.17 IN-C / +26.89 EuroSAT):**
  - Confirm that Ramen's existing zero-shot-filed memory already contains a strong true-class gradient in the true-class queue; `cm_global` / `cm_blend` recover ~50% of the soft class-mean oracle on ImageNet-C, while reaching `oracle_true_q` requires sharper, much more accurate class identification than zero-shot or single-pass class means currently provide.

## Next steps

1. Screen **`cm_global`** and **`cm_blend`** on full **CIFAR-100-C** (seed 0, floor 0.21) and **DomainNet** (seed 0, floor 0.11).
2. Run **seeds 1–4** for `cm_global` and `cm_blend` on **ImageNet-C 5K** (and **ImageNet-R/A/Sketch** held-out) to verify whether the +0.69 / +0.71 gain over Ramen (and +0.18–0.20 over `zs_prob`) holds across all 5 seeds.
3. Run **seeds 1–4** for `cm_trojan` on **EuroSAT** (and test on CIFAR-10-C where $k=50$) to confirm the large-$k$ entry-purity effect.

## Seeds 0–4 confirmation: ImageNet-C 5K (`--seeds-set`, run `cm_push_seeds`; seed 0 from `cm_push_sweep_v2`)

Sanity: `run == cached Ramen` and `ramen == cached Ramen` on **75,000 of 75,000 (100.00%)** for each of seeds 1–4.
Pre-registered before seeds 1–4 (comment in `cm_configs.ARMS_SEEDS`; floor 0.54):
(a) `cm_local − ramen` > floor on the mean and positive on 5/5 seeds; (b) `cm_local − zs_prob` > floor.

| Arm | vs Ramen mean ± std (pts) | min | positive | vs `zs_prob` mean ± std | positive |
|---|---:|---:|---:|---:|---:|
| `zs_prob` ($T=3$) | +0.62 ± 0.11 | +0.51 | 5/5 | 0 | — |
| `cm_blend` | **+0.82 ± 0.09** | +0.72 | 5/5 | +0.19 ± 0.04 | 5/5 |
| `cm_global` | +0.75 ± 0.11 | +0.64 | 5/5 | +0.13 ± 0.04 | 5/5 |
| `cm_local` | +0.55 ± 0.12 | +0.37 | 5/5 | −0.07 ± 0.09 | 1/5 |
| `ctrl_perm_local` (control, s1–4) | −0.74 ± 0.07 | −0.82 | 0/4 | −1.39 ± 0.09 | 0/4 |

Verdicts: **(a) passes only at the margin** (+0.549 vs floor 0.54, 5/5 positive). **(b) fails** (−0.07, 1/5).
`cm_local` is no better than `zs_prob` on ImageNet-C; its gain over Ramen is the known soft-concentration effect.
`cm_blend` / `cm_global` beat `zs_prob` on 5/5 seeds, but by +0.19 / +0.13, below the floor (not pre-registered tests; seed-paired std is small, 0.04).
`python seed_summary.py ImageNetC5K` reproduces this.
