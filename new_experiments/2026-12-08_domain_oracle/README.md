# 2026-12-08 · Idea 2 ceiling: does a PERFECT domain signature help Ramen's support? (true-domain oracle)

**Question.** Idea 2 proposes weighting support entry $j$ for query $i$ by how well their domains match, with the
domain read off CLIP by projecting $z$ onto a bank of style prompts ("a blurry photo", "a snowy image", …):
$w^{\text{dom}}_{ij} = \exp(-\beta_d\, D_{\text{JS}}(u(x_i) \Vert u(x_j)))$. Any real $u(x)$ is at best as good as the true
corruption label. So first ask: if the true domain of every query and entry were known, would matching it beat
Ramen? If not, no prompt bank can help through this mechanism.

Nothing in `src/`, `cfg/` or the shared `new_experiments/*.py` is edited. The method subclasses `RamenActive`
(read-only import), whose `active_set: all` reproduces Ramen.

## Files

| File | Job |
|---|---|
| `do_methods.py` | `RamenDomainOracle(RamenActive)`: support masks `none` / `retrieve` / `weight` (true or shuffled corruption), `keep_random` (size-matched control), `keep_nearest` (label-free nearest-queue filter); per-batch alignment assert; `stats['domain']` log |
| `do_registry.py` | local method lookup before the repo's; base config `cfg/<ds>/Ramen.yaml` |
| `do_configs.py` | data root, datasets, `RUNS` (oracle arms, controls, β sweep, `dist_keep`), pre-registered tests |
| `do_experiment.py` | `DomainOracleExperiment`: harness subclass writing to `./results` / `./smoke`; `same_predictions`, `kept_share`, `domain_log`, `support` |
| `run_domain_oracle.py` | CLI runner (`--smoke` checks: off == Ramen 100%, oracle support 100% same corruption) |
| `run_seeds.py` | pre-registered seeds 1–4 for Ramen, NoAdapt, `beta5`, `dist_keep`, with q frozen at seed 0's 0.31267502 (`dom_weight` is not run for these seeds). Launched 2026-12-09; logs `logs/seeds_gpu{0,1}.log` |
| `do_analysis.py` | `OracleReport`: main table, D1 / D2 / B1 / B2 verdicts, per corruption, Ramen's nearest-entry match share, flips |
| `do_plots.py` | figures for notebook 01 |
| `make_notebook.py`, `notebook_text.py` | write `01_domain_oracle_imagenetc.ipynb` |
| `pb_banks.py` | prompt banks (`paste5`, `generic20`, `named`) and their cached CLIP text embeddings |
| `pb_replay.py` | `MemoryReplay`: exact offline replay of Ramen's memory (fp16 priority rule) → Ramen's entry per (query, queue) |
| `pb_screen.py` | `PromptBankScreen`: precision@q and AUROC of each score on the replayed pairs |
| `run_prompt_screen.py` | runs the screen, writes `pb_tables/` and `pb_tables/verdict_G2.json` |
| `pb_check.py` | replay vs the GPU run's logged support (99.33% identical) |
| `pb_plots.py`, `make_notebook_pb.py`, `pb_notebook_text.py` | figures and generator for `02_prompt_bank_screen.ipynb` |
| `01_domain_oracle_imagenetc.ipynb`, `02_prompt_bank_screen.ipynb` | the reports (executed) |
| `results/`, `smoke/`, `pb_tables/`, `logs/` | full-run caches (this server), smoke caches, screen tables, logs |

## How to run

```bash
cd new_experiments/2026-12-08_domain_oracle
export PYTHONPATH=/home/liyana/priyank/pylibs_ramen PY=~/anaconda3/envs/tta/bin/python
CUDA_VISIBLE_DEVICES=1 $PY run_domain_oracle.py ImageNetC5K 0 --smoke                         # ~4 min
CUDA_VISIBLE_DEVICES=1 setsid nohup $PY run_domain_oracle.py ImageNetC5K 0 Ramen NoAdapt dom_retrieve rand_retrieve \
    dom_weight size_weight rand_weight dom_off > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &          # ~95 min
CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_domain_oracle.py ImageNetC5K 0 beta5 beta10 dist_keep beta2.5 beta20 \
    > logs/ImageNetC5K_s0_beta.log 2>&1 < /dev/null &                                               # needs dom_weight
CUDA_VISIBLE_DEVICES=0 $PY run_prompt_screen.py ImageNetC5K ImageNetVariants                   # ~1 min, needs dom_weight
CUDA_VISIBLE_DEVICES=0 $PY pb_check.py
$PY make_notebook.py && $PY make_notebook_pb.py
for nb in 01_domain_oracle_imagenetc 02_prompt_bank_screen; do ~/anaconda3/envs/tta/bin/jupyter nbconvert --to notebook --execute --inplace $nb.ipynb; done
```

## Pre-registered (2026-12-08, written before any run)

ImageNet-C 5K, ViT-B/16, mixed stream, seed 0, domain-averaged accuracy. Baseline = Ramen **re-run in this
environment** (`tta` env, RTX A5000; a same-env CIFAR-10-C check today gave 98.75% identical predictions to the
cache from the other server, so the cached ImageNet-C Ramen is not used as the baseline). Noise floor 0.54 (2 × range
of Ramen over seeds 0–4, measured on the other server).

- **D1 (domain-matched retrieval).** `dom_retrieve − ramen > 0.54` **and** `dom_retrieve − rand_retrieve > 0.54`.
- **D2 (domain-match weighting, idea 2 with a perfect $u$ and $\beta_d \to \infty$).** `dom_weight − ramen > 0.54`
  **and** `dom_weight − rand_weight > 0.54`.
- Neither passes → idea 2 is a dead end, and no prompt bank is built. One passes → offline screen of a real
  prompt-bank signature (15-way corruption identification, class leakage), then a GPU run with it, then seeds 1–4.
- **Descriptive prediction (not a test):** in Ramen, the nearest entry of a queue already has the query's corruption
  well above the 1/15 chance rate, because CLIP image features cluster by corruption (`2026-11-18_gmm_labels`).

**Amendment (2026-12-08, after the 3,000-image smoke run, before any full-run result).** `rand_weight` is not
size-matched to `dom_weight`: Ramen's nearest entries share the query's corruption above chance, so `dom_weight`
keeps 55.9 of 468.3 queues per query on the smoke run and `rand_weight` only 31.9. D2's control is therefore changed
to `size_weight`, which keeps each retrieved entry at random with probability $p$ = the mean kept share of `dom_weight`
(0.114 on the smoke run; 53.2 queues kept). `rand_weight` is still run and reported. D1's control `rand_retrieve` is
already size-matched (84.7 vs 82.4 queues) and is unchanged.

(Results, math and verdicts: see the sections at the end.)

## Follow-up: offline prompt-bank screen (pre-registered 2026-12-08, written before any number was computed)

**Question.** The oracle above uses the true corruption $s$. Idea 2 would use a text-prompt signature
$u(x) = \operatorname{softmax}(z^\top D_{\text{text}} / \tau_d)$ and $w^{\text{dom}}_{ij} = \exp(-\beta_d D_{\text{JS}}(u_i \Vert u_j))$.
How close does a real $u$ come to the oracle on the entries Ramen actually retrieves?

**How (offline, no Ramen run).** Replay Ramen's memory exactly from the cached zero-shot features and predictions
(seed-0 stream order; per-class queues of capacity $K$ with Ramen's fp16 priority rule, written before retrieval).
For each query $i$ and each non-empty queue $c$, take Ramen's entry $j^*_c$ (nearest in $z$, self excluded).
These (query, entry) pairs are exactly what `dom_weight` filters. Label a pair positive if $s_{j^*} = s_i$.

**Scores** (higher = "same domain"): $-D_{\text{JS}}(u_i \Vert u_j)$ for each prompt bank and
$\tau_d \in \{0.0025, 0.005, 0.01, 0.02, 0.05\}$; cosine of the stream-centred projections $z^\top D_{\text{text}}$
(descriptive); $-\lVert z_i - z_j \rVert$ (image distance, what Ramen's $\beta$ already uses); random.

**Banks.**
- `paste5`: the five prompts of the proposal ("a blurry photo", "a sketch", "a snowy image", "a painting",
  "a low-contrast photo").
- `generic20`: 20 generic degradation / style prompts. They were written knowing ImageNet-C's corruption types, so
  this bank is optimistic.
- `named`: one prompt per test domain name (e.g. "a photo with gaussian noise"). It uses the test set's domain list, so
  it is a semi-oracle: reported, not eligible for G2.

**Metric.** precision@q: per query, keep the top $\lceil q \cdot n_i \rceil$ of its $n_i$ pairs by the score, and
take the share of kept pairs that are truly same-corruption (pooled over queries). $q$ = the kept share of
`dom_weight` on the full run (fallback: 0.114 from the smoke run). Also pooled AUROC (same-corruption vs not).

**G2 (go to a GPU run with a real $u$).** Bank and $\tau_d$ are picked on ImageNet-C among `paste5` / `generic20`.
The best must reach precision@q ≥ 0.50 **and** ≥ precision@q of image distance + 0.10. The GPU run only happens if
the oracle (D1 or D2) also passes. If image distance alone reaches ≥ 0.50, the cheaper next step is Ramen with
$\beta > 0$ instead of a prompt bank. ImageNet-R/A/Sketch is reported as held out (named bank = its 3 domain names).

## Follow-up 2: Ramen with β > 0 on ImageNet-C (pre-registered 2026-12-08, before any run)

**Why.** G2's rule: image distance alone keeps 52.0% same-corruption entries (≥ 0.50), so the cheaper next step
is to weight or filter by image distance, which Ramen already supports through $\beta$ (ImageNet-C config: $\beta = 0$;
never swept on ImageNet-C; the 2026-11-26 DINO-keys sweep was DomainNet only).

**Arms** (all `RamenDomainOracle` with `domain_oracle: none` = Ramen's code path, except `dist_keep`; no labels used
except the per-batch alignment assert):
- `beta2.5`, `beta5`, `beta10`, `beta20`: Ramen with $\beta$ set. Measured on the replay (self excluded), a query's
  retrieved distances have median 0.657 and 10th–90th percentile 0.565–0.745 (spread 0.17), so the near/far weight
  ratio is $e^{0.17\beta}$ = 1.5×, 2.3×, 5.5×, 30×. The own entry ($d = 0$) gains $e^{0.657\beta}$ against a median
  entry, so at $\beta \ge 10$ it carries a large share of the update. Self-domination is a recorded dead end.
- `dist_keep`: Ramen's entries, keeping per query the $\lceil q\, n_i \rceil$ queues whose entry is **nearest**
  ($q$ = 0.3127, `dom_weight`'s kept share). This is the label-free counterpart of `dom_weight` (oracle: precision 1)
  and `size_weight` (random: precision 0.317); on the replay it keeps 52.0% same-corruption entries. The own queue
  ($d = 0$) is always kept, as in `dom_weight`.

**Tests** (seed 0, domain-averaged, floor 0.54; baseline = this server's Ramen, 33.11):
- **B1.** The best $\beta$ beats Ramen by > 0.54. The best of 4 is a selection, so a pass only leads to seeds 1–4
  for that $\beta$ (5/5 positive and mean > 0.54 to call it).
- **B2.** `dist_keep` − Ramen > 0.54 **and** `dist_keep` − `size_weight` > 0.54.
- Prediction (not a test): `dist_keep` lands between `size_weight` and `dom_weight`; $\beta = 20$ hurts.

## Math

Ramen (shared notation): $\hat g_i = \frac{1}{|C_i|}\sum_{c \in C_i}\sum_{j \in \mathcal{N}_k^c(z_i)} e^{-H_j} e^{-\beta d_{ij}} g_j$,
ImageNet-C $k = 1$, $\beta = 0$; $j^*_c(i)$ = the entry of queue $c$ nearest $z_i$. Every variant changes only which
$(c, j)$ contribute, and $C_i' \subseteq C_i$ = the queues still contributing (the normaliser only scales; the step
uses the sign). $s_j$ = true corruption (**oracle**); $\tilde s$ = a random permutation of $s$ over stream positions.

| run | contributing entry of queue $c$ | labels |
|---|---|---|
| `dom_retrieve` | $\arg\min_{j \in \mathcal{M}_c,\ s_j = s_i} d_{ij}$ (none if no such $j$) | **oracle** |
| `rand_retrieve` | same with $\tilde s$ | control |
| `dom_weight` | $j^*_c(i)$ if $s_{j^*} = s_i$, else none | **oracle**; idea 2 with perfect $u$, $\beta_d \to \infty$ |
| `rand_weight` | same with $\tilde s$ | control |
| `size_weight` | $j^*_c(i)$ with probability $q$, else none | control, $q = 0.3127$ |
| `dist_keep` | $j^*_c(i)$ if $d_{i j^*_c}$ is among the $\lceil q\,|C_i|\rceil$ smallest of query $i$, else none | none ($q$ read from `dom_weight`) |
| `beta<b>` | Ramen with $\beta = b$ | none |

Prompt-bank screen: $u_i = \operatorname{softmax}(z_i^\top D_{\text{text}}^\top/\tau_d)$, score $-D_{\text{JS}}(u_i\Vert u_j)$
on the pairs $(i, j^*_c(i))$, precision@q = share of the top $\lceil q\, n_i\rceil$ pairs with $s_j = s_i$.

## Results (ImageNet-C 5K, seed 0, domain-averaged; this server; floor 0.54)

Sanity:
- `dom_off` == Ramen on 75,000 of 75,000 images (100.00%).
- Oracle supports are 100% same-corruption (599,863 of 599,863 logged entries).
- The replay matches the entries the GPU run used on 589,906 of 593,888 (99.33%).
- This server's Ramen / NoAdapt are 33.11 / 27.30 (October cache: 33.08 / 27.29).

| run | correct | accuracy | vs Ramen | fixed / broken vs Ramen | queues used of 973.9 | verdict |
|---|---|---|---|---|---|---|
| NoAdapt | 20,472 | 27.30 | −5.81 | — | — | — |
| Ramen | 24,832 | 33.11 | — | — | 973.9 | baseline |
| `dom_retrieve` (oracle) | 25,559 | 34.08 | **+0.97** (+727 img) | 2,881 / 2,154 | 615.1 | D1 **pass** (+2.96 vs control) |
| `rand_retrieve` | 23,339 | 31.12 | −1.99 | 2,343 / 3,836 | 699.6 | control |
| `dom_weight` (oracle) | 25,364 | 33.82 | **+0.71** (+532 img) | 2,508 / 1,976 | 309.1 | D2 **pass** (+1.49 vs `size_weight`) |
| `size_weight` | 24,251 | 32.33 | −0.77 | 1,848 / 2,429 | 304.6 | control |
| `rand_weight` | 23,489 | 31.32 | −1.79 | 2,767 / 4,110 | 65.8 | control |
| `dist_keep` | 25,272 | 33.70 | **+0.59** (+440 img) | 2,609 / 2,169 | 306.5 | B2 **pass** (+1.37 vs `size_weight`) |
| `beta2.5` | — | 33.64 | +0.53 | 1,121 / 720 | 973.9 | below floor |
| `beta5` | 25,276 | 33.70 | **+0.59** (+444 img) | 2,322 / 1,878 | 973.9 | B1 **pass** (best of 4: selection) |
| `beta10` | — | 32.30 | −0.81 | 3,736 / 4,343 | 973.9 | hurts |
| `beta20` | — | 30.22 | −2.89 | 3,730 / 5,894 | 973.9 | hurts |

Prompt-bank screen (G2): precision@q (q = 0.3127) on 73,043,056 replayed pairs. Random 31.7%, `paste5` ≤ 43.5%,
`named` (semi-oracle) ≤ 55.0%, image distance 52.0%, `generic20` (τ 0.05) 57.9% < bar 62.0% → **G2 fail**.

## Why it makes sense or not

- **Oracle, why it should help:** an entry from the query's own corruption carries an entropy gradient computed
  under the same shift, so it should push the LayerNorm parameters the way this query needs.
  **What happened:** it does help (+0.97 / +0.71), and the size-matched and random-label controls lose (−0.77 to
  −1.99). So the gain is about *which* entries remain, not fewer entries. Ramen's support is already 31.3%
  same-corruption (4.7× chance). The gain is largest on elastic / frost, where that share is lowest, but the
  link across corruptions is weak (Spearman −0.24, n = 15).
- **Prompt bank, why it should help:** a class-agnostic text signature of the corruption.
  **What happened:** it is class-agnostic (same-class AUROC about 0.52), but it identifies the corruption only
  partly: 57.9% precision vs 52.0% for plain image distance and 100% for the oracle. The proposal's own 5 prompts
  reach 43.5%.
- **Image distance, why it should help:** image features cluster by corruption, so near entries are more often
  same-corruption.
  **What happened:** `dist_keep` (52% pure) gets +0.59, against +0.71 for the 100%-pure oracle and −0.77 for 31.7%
  random. Accuracy against purity is steep, then flat: most of the oracle's gain is reached by 52%, leaving a prompt
  bank at most ~+0.1 over `dist_keep`. Hypothesis, not measured: part of `dist_keep`'s gain is class similarity,
  not domain (image distance's same-class AUROC is 0.70).
- **β, why it should help:** a soft version of the same preference for near entries.
  **What happened:** β 2.5 / 5 help (+0.53 / +0.59). β 10 / 20 hurt as predicted: the own entry (distance 0)
  takes over, and agreement with Ramen falls to 50.8%. β 5 and `dist_keep` tie at 33.70 but agree on only 74.6%
  of predictions, and their per-corruption gains barely correlate (0.19). They are different routes, so they may
  stack (untested).

## Verdicts (seed 0)

- True-corruption oracle: **works** (D1 +0.97, D2 +0.71; both > floor and > controls). Ceiling for idea 2.
- Idea 2 as a prompt bank: **dead end** (G2 fail; no GPU run).
- `dist_keep` (label-free nearest-queue filter, q = 0.3127): **works on ImageNet-C, seeds 0–4** (+0.71 ± 0.16, 5/5; see below).
- Ramen β = 5 on ImageNet-C: **works on ImageNet-C, seeds 0–4** (+0.59 ± 0.03, 5/5; see below).
- Ramen β ≥ 10 on ImageNet-C: **hurts** (self-domination).
- Pre-registered next step: seeds 1–4 on this server for Ramen, `beta5`, `dist_keep` (β = 5 and q = 0.3127 frozen).
  A method needs mean gain > floor and 5 of 5 seeds positive; this server's own floor comes from the same Ramen seeds.

## Seeds 0–4 (pre-registered test, run 2026-12-09, `run_seeds.py`, `seed_summary.py`)

ImageNet-C 5K, domain-averaged accuracy, this A5000 server. NoAdapt is 27.30 on every seed.
- **Floor:** this server's floor is 0.46 (Ramen 32.93–33.16), so the larger one, 0.54, is used.
- **Same stream:** every run on a seed saw the same images in the same order (checked for all 5 seeds).

| seed | Ramen | `beta5` | `dist_keep` |
|---|---:|---:|---:|
| 0 | 33.11 | 33.70 (+0.59) | 33.70 (+0.59) |
| 1 | 33.16 | 33.70 (+0.54) | 33.66 (+0.50) |
| 2 | 33.03 | 33.67 (+0.63) | 33.82 (+0.78) |
| 3 | 32.94 | 33.54 (+0.60) | 33.82 (+0.87) |
| 4 | 32.93 | 33.51 (+0.58) | 33.73 (+0.80) |
| mean gain | | **+0.59 ± 0.03, 5/5** | **+0.71 ± 0.16, 5/5** |

- **Result:** both pass the pre-registered rule (mean > 0.54 and 5/5 seeds positive), by a small margin. `beta5` beats the floor by 0.05 and `dist_keep` by 0.17, so `dist_keep`'s margin is larger but varies more between seeds.
- **Agreement:** the two agree on only 74.6–75.5% of predictions per seed, so they are not the same correction.
- **Nature of `beta5`:** it is a config change (DomainNet already uses β = 5), not a new method.
- **Not yet checked:**
  - Whether the gain comes from same-photo entries (the same base image under another corruption) being weighted up. This is a hypothesis, not measured.
  - Held-out data (ImageNet-R/A/Sketch, DomainNet).
  - Stacking with T3.
