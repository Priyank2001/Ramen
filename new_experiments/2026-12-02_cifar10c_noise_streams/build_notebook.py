"""Writes and executes 01_noise_streams.ipynb: python build_notebook.py. Needs the cached runs (run_queue.sh)."""
import os

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

HEADER = r"""# CIFAR-10-C noise corruptions: independent vs sequential vs mixed streams

**Question.** In the Ramen paper (Bao et al., CVPR 2026, arXiv 2604.21728), are the CIFAR-10-C per-corruption numbers
(Gauss./Shot/Impul. …) from independent runs, or from a sequential stream? And how does Ramen's noise accuracy change
if the three noise corruptions are run independently, sequentially or as a mixed stream?

**What the paper does (read from the PDF).** Table 1 / Table 5: *"Mean accuracy (%) on corruption benchmarks under
mixture of 15 corruptions"*; Sec. 5: *"test samples from multiple domains are fully interleaved during adaptation rather
than evaluated separately … we report the accuracy for each domain individually and then average them"*.
So each column is **one mixed 15-corruption stream (150,000 images), broken down by corruption**. It is neither an
independent run nor a sequential run. The paper's "single-domain" setting (Fig. 2, App. C.3, reset per corruption) is
reported only as a 15-corruption average bar, and no sequential (continual) protocol is run.

**Hypotheses (`PREREGISTRATION.md`, written before any result).** H1 mixed_noise ≥ mixed_15 on the noise average;
H2 seq_GSI = independent on gaussian; H3 seq_GSI ≥ independent on shot and impulse.

**Runs** (CIFAR-10-C severity 5, CLIP ViT-B/32, B = 100, paper config `cfg/CIFAR10C/Ramen.yaml`: K = 7,500, k = 50,
β = 5, SignSGD lr 0.01, fp16 priorities):

| Protocol | Stream | Images | Memory reset |
|---|---|---|---|
| independent | gaussian, shot, impulse each alone | 3 × 10,000 | at every corruption |
| seq_GSI | gaussian → shot → impulse, each shuffled | 30,000 | never |
| seq_ISG | impulse → shot → gaussian (order control) | 30,000 | never |
| mixed_noise | one shuffled stream of the 30,000 noise images | 30,000 | never |
| mixed_15 | **paper protocol**: all 15 corruptions shuffled, noise columns read out (cached harness run) | 150,000 | never |
| *_fp32 | seed 0 check with fp32 eviction priorities | | |

**Seeds** 0–4 set the shuffle order inside each stream. Inside one corruption, the harness uses the same seeded
permutation in single and sequential mode, so images pair one-to-one across those protocols.
NoAdapt (zero-shot CLIP, 7-template ensemble) is per-image deterministic.

**How produced.** `bash run_queue.sh` (detached, GPUs 1–2) → `run_noise_streams.py <seed> <run>` →
`CorruptionSubsetExperiment` (`noise_streams.py`, subclass of the harness's `CIFAR10CExperiment`, keeps only the listed
corruptions, in order). Smoke check: with all 15 corruptions the subclass gives 3,000 of 3,000 identical predictions to
the harness (NoAdapt and Ramen, 200 per corruption). `analysis.py` → `results/*.csv`.

**What counts as a result.** Paired per-seed difference; real if |mean| > noise floor = 2 × (max − min) of the reference
protocol over seeds 0–4 (deliberately strict). Reported with mean ± s.d., k of 5 seeds positive, and the per-image
fixed/broken counts out of 10,000."""

MATH = r"""## Formulation

Baseline Ramen (shared notation). Batch $t$ holds $x_1,\dots,x_B$ ($B=100$); $\theta_0$ = LayerNorm affine parameters of
the CLIP image encoder; $w_c$ = text embedding of class $c$.

$$z_i = \frac{f_{\theta_0}(x_i)}{\lVert f_{\theta_0}(x_i)\rVert_2},\quad p_i=\operatorname{softmax}(100\,z_i^\top W),\quad
\hat y_i=\arg\max_c p_{ic},\quad H_i=-\textstyle\sum_c p_{ic}\log p_{ic},\quad g_i=\nabla_\theta H_i|_{\theta_0}$$

1. **Write** $(z_i,g_i,H_i,\pi_i)$ into queue $\mathcal M_{\hat y_i}$ (capacity $K$; a full queue replaces its lowest priority $\pi$).
2. **Retrieve** $\mathcal N_k^c(z_i)$, the $k$ nearest entries of every non-empty queue.
3. **Aggregate** $\hat g_i=\frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}}g_j$.
4. **Update** $\theta_i=\theta_0-\eta\,\mathrm{sign}(\hat g_i)$, predict, reset $\theta_i\leftarrow\theta_0$.

**Nothing in the method changes here; only the stream $\mathcal S$ and the memory state change.** Let
$\mathcal M^{(t)}$ be the memory when batch $t$ arrives, and $D_1, D_2, D_3$ the three noise corruptions.

| Protocol | Stream $\mathcal S$ | $\mathcal M^{(t)}$ for a batch from $D_m$ |
|---|---|---|
| independent | $\pi(D_1)$; reset; $\pi(D_2)$; reset; $\pi(D_3)$ | earlier batches of $D_m$ only |
| sequential | $\pi(D_{\sigma(1)})\,\|\,\pi(D_{\sigma(2)})\,\|\,\pi(D_{\sigma(3)})$, $\sigma$ = GSI or ISG | all of $D_{\sigma(1..m-1)}$ + earlier batches of $D_m$ |
| mixed_noise | $\pi(D_1\cup D_2\cup D_3)$ | earlier batches of the shuffled union |
| mixed_15 | $\pi(D_1\cup\dots\cup D_{15})$ | earlier batches of all 15 corruptions |

$\pi(\cdot)$ = seeded random permutation; $\|$ = concatenation. With $K=7{,}500$ per class and 10 classes (75,000 slots),
no queue fills in a noise stream except bird, which zero-shot predicts for 10,561 of the 30,000 noise images.
So in the sequential stream $\mathcal M^{(t)}$ holds essentially every earlier image (no staleness by eviction).

| Symbol | Code | Config key | Value |
|---|---|---|---|
| $K$ | `PriorityCache.max_capacity` | `max_capacity` | 7,500 |
| $k$ | `query(topk)` | `topk` | 50 |
| $\beta$ | `Ramen.beta` | `beta` | 5.0 |
| $\eta$ | SignSGD | `lr` | 0.01 |
| $\pi_i$ | `Ramen.counter` | `priority_fp32` | fp16 (fp32 in the `*_fp32` check) |
| stream | `RamenExperiment.run` | `tta_mode` ∈ mixed / single / sequential; corruption list + order in `CorruptionSubsetExperiment` | |"""

SETUP = r"""import sys, os
sys.path.insert(0, '.')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from analysis import load_all, paired, floor, _path, PROTOCOLS, NOISE
pd.set_option('display.width', 200)
tab = load_all()
MAIN = ['independent', 'seq_GSI', 'seq_ISG', 'mixed_noise', 'mixed_15']
def load(p, s):
    m, n = PROTOCOLS[p]
    d = pd.read_pickle(_path(m, n, s))
    return d[d.domain.isin(NOISE)].set_index(['domain', 'sample_idx']).sort_index()"""

DATA = r"""## Data
CIFAR-10-C severity 5, 10 classes, 10,000 test images per corruption (the same 10,000 CIFAR-10 test images under each
corruption). Noise subset: gaussian_noise, shot_noise, impulse_noise = 30,000 images. The paper stream adds 12 more
corruptions (150,000 in total). Zero-shot CLIP errors and the bird sink on the noise subset:"""

DATA_CODE = r"""na = load('mixed_15', 0)  # noise rows of NoAdapt are identical in every protocol; use the cached NoAdapt
na = pd.read_pickle(_path('mixed', 'NoAdapt', 0)); na = na[na.domain.isin(NOISE)]
g = na.groupby('domain', observed=True)
print(pd.DataFrame({'images': g.size(), 'zero-shot errors': g.size() - g.correct.sum(),
                    'zero-shot acc %': (g.correct.mean() * 100).round(2)}).reindex(NOISE).to_string())
classes = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
vc = na.pred.value_counts()
print('\nzero-shot predictions per class on the 30,000 noise images (queue capacity K = 7,500):')
print(', '.join(f'{classes[c]} {n:,} ({n / len(na) * 100:.1f}%)' for c, n in vc.items()))"""

SANITY = r"""## Sanity checks
- Subclass smoke check (all 15 corruptions, 200 per corruption): 3,000 of 3,000 identical predictions (NoAdapt and Ramen).
- NoAdapt noise accuracies equal the cached 15-corruption NoAdapt (38.66 / 42.59 / 42.75).
- The first corruption of a sequential stream sees the same memory as its independent run, so it must be identical:"""

SANITY_CODE = r"""for s in range(5):
    a, b = load('seq_GSI', s).loc['gaussian_noise'], load('independent', s).loc['gaussian_noise']
    c, d = load('seq_ISG', s).loc['impulse_noise'], load('independent', s).loc['impulse_noise']
    print(f'seed {s}: seq_GSI vs independent gaussian {(a.pred == b.pred).sum():,} of {len(a):,} identical; '
          f'seq_ISG vs independent impulse {(c.pred == d.pred).sum():,} of {len(c):,} identical')
for p in ['independent', 'seq_GSI', 'mixed_noise']:
    a = tab[(tab.protocol == p + '_fp32')].iloc[0]; b = tab[(tab.protocol == p) & (tab.seed == 0)].iloc[0]
    print(f'fp32 − fp16 priorities, {p}, seed 0: noise avg {a.noise_avg - b.noise_avg:+.2f}')"""

RESULTS = r"""## Results: accuracy per protocol (mean ± s.d. over seeds 0–4)"""

RESULTS_CODE = r"""t = tab[tab.protocol.isin(['NoAdapt'] + MAIN)]
summ = t.groupby('protocol')[NOISE + ['noise_avg']].agg(['mean', 'std']).round(2).reindex(['NoAdapt'] + MAIN)
summ['floor (noise avg)'] = [round(floor(tab, p), 2) if p != 'NoAdapt' else np.nan for p in summ.index]
summ"""

PAIRED_MD = r"""## Paired differences between protocols
Dot = mean over 5 seeds, bar = ± s.d., grey band = ± noise floor of the reference protocol. Label = seeds positive and
net images per seed (fixed − broken, of 10,000)."""

PAIRED_CODE = r"""comps = [('seq_GSI', 'independent'), ('seq_ISG', 'independent'), ('mixed_noise', 'independent'),
         ('mixed_15', 'independent'), ('mixed_noise', 'mixed_15'), ('seq_GSI', 'mixed_noise')]
pr = pd.concat([paired(tab, a, b) for a, b in comps], ignore_index=True)
def fixed_broken(a, b, c):
    fx = br = 0
    for s in range(5):
        A, B = load(a, s).loc[c], load(b, s).loc[c]
        fx += (A.correct & ~B.correct).sum(); br += (~A.correct & B.correct).sum()
    return fx / 5, br / 5
rows = []
for a, b in comps:
    for c in NOISE:
        fx, br = fixed_broken(a, b, c)
        rows.append({'comparison': f'{a} − {b}', 'column': c, 'fixed/seed': round(fx), 'broken/seed': round(br),
                     'net/seed': round(fx - br)})
fb = pd.DataFrame(rows)
pr = pr.merge(fb, on=['comparison', 'column'], how='left')
pr['floor'] = pr.filter(like='floor(').bfill(axis=1).iloc[:, 0]
pr = pr.drop(columns=[c for c in pr.columns if c.startswith('floor(')])
display(pr.round(2))

fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
for ax, col in zip(axes, NOISE + ['noise_avg']):
    d = pr[pr.column == col].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.fill_betweenx([yi - .35, yi + .35], -r.floor, r.floor, color='0.88', lw=0)
        ax.errorbar(r['mean'], yi, xerr=r.sd, fmt='o', color='C0' if abs(r['mean']) > r.floor else 'C7', capsize=3)
        lab = f"{r.n_positive}/5" + (f", net {r['net/seed']:+.0f}" if col != 'noise_avg' else '')
        ax.annotate(lab, (r['mean'], yi), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
    ax.axvline(0, color='k', lw=.8); ax.set_title(col); ax.set_xlabel('accuracy difference (pts)')
axes[0].set_yticks(np.arange(len(comps))[::-1], [f'{a} − {b}' for a, b in comps])
fig.suptitle('Shot noise gains when gaussian images are in memory (seq_GSI +1.90, mixed_noise +1.34 vs independent: '
             'above floor, blue); noise averages differ by ≤ 0.8')
plt.tight_layout(); plt.show()"""

ONLINE_MD = r"""## Where in the stream the shot-noise gain appears
Rolling accuracy over the 10,000 shot-noise images (same order in both protocols). Independent starts shot noise with an
empty memory; seq_GSI starts it with ~10,000 gaussian entries already stored."""

ONLINE_CODE = r"""fig, ax = plt.subplots(figsize=(9, 3.5))
w = 1000
for p, col in [('independent', 'C7'), ('seq_GSI', 'C0'), ('seq_ISG', 'C1')]:
    curves = []
    for s in range(5):
        d = pd.read_pickle(_path(*PROTOCOLS[p], s)); d = d[d.domain == 'shot_noise'].sort_values('position')
        curves.append(d.correct.rolling(w).mean().values * 100)
    ax.plot(np.nanmean(curves, 0), color=col, label=p)
ax.set_xlabel('shot-noise image index in its segment'); ax.set_ylabel(f'accuracy %, rolling {w}')
ax.set_title('After gaussian, shot noise is +2.6 pts in its first 2,000 images, narrowing to +1.0 in the last 2,000')
ax.legend(); plt.tight_layout(); plt.show()"""

INTERP = r"""## Interpretation

**Answer to the paper question.** The paper's CIFAR-10-C per-corruption numbers are from **one mixed stream of all 15
corruptions**, not from independent or sequential runs. Our cached reproduction of that protocol gives noise
60.78 / 63.11 / 56.03 (paper 61.0 / 63.3 / 56.0).

**What the protocols change.**
- **Noise average is stable across protocols**: 59.72 (seq_ISG) to 60.53 (seq_GSI), within ~0.8 points. No difference
  between protocols clears its noise floor on the noise average. The closest is seq_GSI − independent, +0.70 ± 0.09
  (5/5 seeds) against a floor of 0.71.
- **Per corruption the protocol matters more than the average suggests.** Shot noise after gaussian (seq_GSI) gains
  +1.90 ± 0.23 over independent (5/5, floor 1.14): 462 images fixed and 273 broken per seed, net +190 of 10,000.
  Mixed_noise also clears the floor on shot (+1.34 ± 0.39, 5/5, net +134 per seed).
  After impulse (seq_ISG) the gain is only +0.22 (net +22). Gaussian after impulse + shot (seq_ISG) is −0.55 ± 0.35
  (0/5, inside the floor of 1.48).
- **Mixed streams**: mixed_noise − mixed_15 = +0.35 ± 0.25 (4/5, floor 0.65), so restricting the mixture to noise does
  not reliably help (H1 not supported). Relative to independent, both mixed streams take ~0.75 from gaussian and give
  ~1.0–1.3 to shot.
- fp16 vs fp32 priorities: identical on seed 0 for every protocol (no effect on 30,000-image noise streams).

**Pre-registered hypotheses.** H2 (seq_GSI = independent on gaussian) holds exactly, by construction (10,000 of 10,000
predictions identical). H3 holds for shot (+1.90, above the floor), but impulse is only +0.21 (5/5 seeds, inside the
floor of 1.70). H1 is not supported (+0.35, inside the floor of 0.65).

**Why (hypothesis, not measured here).** Shot (Poisson) and Gaussian noise are visually close, so gaussian entries are
useful extra support for shot images. Per 2,000-image fifth of the shot segment, seq_GSI − independent is
+2.63 / +2.25 / +1.91 / +1.68 / +1.02 (mean of 5 seeds): the gain is largest when shot's own entries are few and
dilutes as they accumulate. Independent shows no warm-up dip (62.0 in the first fifth vs 62.1–63.1 later), so this is
extra support from a related corruption rather than a cold-start fix. Impulse (salt-and-pepper) noise is a different pattern, so it
gains little from either. Unlike ImageNet-C (Ramen-reset +0.82 over sequential, stale memory), the CIFAR-10-C noise
corruptions are similar enough that carrying memory across them does not hurt on average. A support-composition log
(RamenLog: share of retrieved entries per corruption) would test this directly; it was not run.

**Caveats.** One corruption order per direction (GSI, ISG), CIFAR-10-C only, 3 of 15 corruptions. The floors are wide
(1.1–1.7 per corruption) because per-corruption accuracy uses only 10,000 images. Sequential over all 15 corruptions was
not run (it would hit the fp16 priority freeze after 65,520 images; use `priority_fp32: true`).

## Glossary
- **independent / single-domain**: each corruption is its own stream; Ramen's memory is reset between them.
- **sequential (continual)**: corruptions arrive one after another, never reset; the memory carries over.
- **mixed**: all images of the listed corruptions are shuffled into one stream; per-corruption accuracy is read out
  afterwards.
- **noise floor**: 2 × (max − min) of the reference protocol's accuracy over seeds 0–4.
- **fixed / broken**: an image correct under protocol A but wrong under B / the reverse (same image, same seed).
- **GSI / ISG**: gaussian → shot → impulse / the reverse order.
- **fp16 priority freeze**: Ramen's arrival counter in fp16 stops increasing after 65,520 images, so full queues stop
  evicting."""


def build():
    nb = nbformat.v4.new_notebook()
    nb.cells = [md(HEADER), md(MATH), code(SETUP), md(DATA), code(DATA_CODE), md(SANITY), code(SANITY_CODE),
                md(RESULTS), code(RESULTS_CODE), md(PAIRED_MD), code(PAIRED_CODE), md(ONLINE_MD), code(ONLINE_CODE),
                md(INTERP)]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    ExecutePreprocessor(timeout=1200, kernel_name='python3').preprocess(nb, {'metadata': {'path': HERE}})
    path = os.path.join(HERE, '01_noise_streams.ipynb')
    nbformat.write(nb, path)
    print('wrote', path)


if __name__ == '__main__':
    build()
