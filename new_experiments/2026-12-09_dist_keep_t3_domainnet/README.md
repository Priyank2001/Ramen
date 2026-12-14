# 2026-12-09 — Does `dist_keep` stack with T3 on DomainNet?

**Question.** Two label-free changes to which class queues feed a query's update each beat Ramen on DomainNet:
- `dist_keep` (keep the query's 31.3% nearest class queues): +0.17 ± 0.02, 5/5 seeds, floor 0.08 on this A5000 server (`../2026-12-09_dist_keep_domainnet/`).
- T3 (weight each class queue by the query's zero-shot probability at temperature 3): +0.24 on the 3090 server (`../2026-10-25_stacking/`). It has not been run on this server.

Both act on the same per-queue weight $a_{ic}$, one by image distance and one by zero-shot probability. Does applying both beat each of them alone?

## Pre-registered (2026-12-09, written before any run of this folder)

**Method, applied unchanged.** Every setting is frozen from earlier work; nothing is tuned here.
- **`dist_keep`:** q = 0.31267502, frozen on ImageNet-C seed 0. Queue-level rule as in `../2026-12-09_dist_keep_domainnet/`: a kept queue contributes all k of its entries.
- **T3:** `active_set: prob`, `temperature: 3`, exactly as `active_prob_T3` in `../2026-10-25_stacking/run_probs.py`. T = 3 was set on ImageNet-C seed 0.
- **Stack `dk_t3`:** $a_{ic} = w_{ic}\,\mathbb 1[\delta_{ic}\le r_i]$. The keep radius $r_i$ is computed over all non-empty queues, as in `dist_keep`. T3's weights then scale the kept queues.
- **Everything else** comes from `cfg/DomainNet/Ramen.yaml`: capacity 300, k = 10, β = 5, SignSGD lr 0.01.

**Runs.** DomainNet, all 596,006 images, CLIP ViT-B/32, mixed stream, batch 100, this A5000 server:
- New here: `T3` and `dk_t3`, seeds 0–4.
- Reused from `../2026-12-09_dist_keep_domainnet/results/` (same server, same stream): `Ramen` and `dist_keep`, seeds 0–4; `NoAdapt`, seed 0.
- Smoke only: `dkt3_off` (`RamenNearestQueues` with T3 weights and `keep_nearest_queues` unset). It must equal `T3` on 100.00% of images.

**Screen, then seeds.** Seed 0 runs first. Seeds 1–4 run only if, at seed 0, `dk_t3` beats both `T3` and `dist_keep`. `queue.sh` applies this gate automatically through `st_analyse.py --gate`.

**Floor.** F = max(2 × (max − min) of `T3` over seeds 0–4, 2 × (max − min) of `dist_keep` over seeds 0–4, 0.08), using domain-averaged accuracy on this server. Here 0.08 is the Ramen floor on this server.

**Tests (both must pass for "the stack works").** Both use domain-averaged accuracy, paired by seed, over seeds 0–4.
- **S1:** $G_1 = \text{dk\_t3} - \text{T3}$. Passes if mean $G_1$ > F and 5/5 seeds are positive. This asks whether `dist_keep` adds to T3.
- **S2:** $G_2 = \text{dk\_t3} - \text{dist\_keep}$. Passes if mean $G_2$ > F and 5/5 seeds are positive. This asks whether T3 adds to `dist_keep`.
- If either mean is below −F, that comparison **hurts**. Otherwise it is **null**.

**Reported, not tests:**
- T3 − Ramen on this server, for comparison with the 3090's +0.24.
- `dk_t3` − Ramen, and additivity: (`dk_t3` − Ramen) against (T3 − Ramen) + (`dist_keep` − Ramen).
- Per-domain gains.
- Sample-weighted gains.
- Kept queues per query.
- Agreement between the arms, and fixed/broken counts against T3.

**Prediction (not a test): sub-additive.** I expect `dk_t3` to beat T3 by less than `dist_keep` beats Ramen (+0.17), because T3 already puts little weight on far-off, low-probability queues. I expect S2 to pass and S1 to be borderline.

## Math

Ramen (shared notation; DomainNet: k = 10, β = 5). For query $i$ with feature $z_i$ and non-empty class queues $Q_c$, $c\in C_i$:

$$\hat g_i = \frac{\sum_{c\in C_i} a_{ic} \sum_{j\in N_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j}{\sum_{c\in C_i} a_{ic}},\qquad \text{Ramen: } a_{ic}=1,$$

where $N_k^c(z_i)$ is the k entries of $Q_c$ nearest $z_i$ and $d_{ij}=\lVert z_i - z_j\rVert_2$.

The three variants change only $a_{ic}$:

$$w_{ic} = \operatorname{softmax}_c\!\big(\ell_i / T\big),\ T=3 \qquad(\ell_i = \text{zero-shot logits } 100\,z_i^\top t_c)$$
$$\delta_{ic} = \min_{j\in Q_c} d_{ij},\qquad r_i = \text{the } \lceil q\,|C_i|\rceil\text{-th smallest of } \{\delta_{ic}\}_{c\in C_i}$$

| arm | $a_{ic}$ |
|---|---|
| Ramen | $1$ |
| T3 | $w_{ic}$ |
| `dist_keep` | $\mathbb 1[\delta_{ic}\le r_i]$ |
| `dk_t3` | $w_{ic}\,\mathbb 1[\delta_{ic}\le r_i]$ |

No arm uses labels.

| Symbol | Code | Config key / value |
|---|---|---|
| $w_{ic}$, $T$ | `RamenActive` selector `ZeroShotProb` | `active_set: prob`, `temperature: 3.0` |
| $q$, $\delta_{ic}$, $r_i$ | `RamenNearestQueues` (`../2026-12-09_dist_keep_domainnet/dk_methods.py`) | `keep_nearest_queues: 0.31267502` |
| $k$, $\beta$ | `cfg['topk']`, `self.beta` | 10, 5 |

## Files

| File | Job |
|---|---|
| `st_configs.py` | runs (`T3`, `dkt3_off`, `dk_t3`), seeds; imports the frozen q from the dist_keep folder |
| `st_experiment.py` | `StackExperiment(DistKeepExperiment)`: same harness, this folder's runs and results dir; `parts(seed)` gives the cached Ramen / `dist_keep` runs |
| `run_stack.py` | CLI: `run_stack.py DomainNet <seeds> [--smoke] [--names=a,b]` |
| `st_analyse.py` | floor, S1, S2, reported quantities; `--gate 0` exits 0 only if seed 0 passes the screen |
| `queue.sh` | seed 0 on both GPUs → gate → seeds 1–4 (one process per GPU) |
| `results/`, `smoke/`, `logs/` | caches and logs |

No new method class: `RamenNearestQueues` already multiplies its keep mask into RamenActive's class weights. The stack is that class with the T3 selector switched on.

## Results

(pending)
