"""Writes and executes 02_corruption_groups.ipynb: python build_groups_notebook.py.
Needs the cached runs of run_queue.sh (noise) and run_group_queue.sh (blur, weather, digital)."""
import os

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

HEADER = r"""# CIFAR-10-C corruption groups: independent vs sequential vs mixed streams

**Question.** The Ramen paper (Bao et al., CVPR 2026) reports CIFAR-10-C per corruption from **one shuffled stream of
all 15 corruptions** (Table 1: *"mixture of 15 corruptions"*), see `01_noise_streams.ipynb`. That notebook ran the three
noise corruptions independently, sequentially and as a noise-only mixed stream. This one does the same for the other
three standard CIFAR-10-C groups (**blur, weather, digital**) and puts all four groups side by side:
does a corruption's accuracy depend on which other corruptions share Ramen's memory, and does the paper's 15-mix
change any group's numbers compared with running each corruption alone?

**Hypotheses (`PREREGISTRATION_groups.md`, written before any blur/weather/digital result).**
G1 the first corruption of a sequential stream equals independent exactly;
G2 no protocol moves a group average by more than the floor;
G3 sequential gains above the floor appear only in blur (similar corruptions), not in weather or digital;
G4 mixed_15 − independent on each group average is within the floor.

**Groups and orders** (severity 5, 10,000 images per corruption, same 10,000 CIFAR-10 test images under each):

| Group | Corruptions, forward order (seq_fwd) | Images |
|---|---|---|
| noise | gaussian → shot → impulse | 30,000 |
| blur | defocus → glass → motion → zoom | 40,000 |
| weather | snow → frost → fog → brightness | 40,000 |
| digital | contrast → elastic → pixelate → jpeg | 40,000 |

seq_rev runs the same group in reversed order (order control).

**Protocols** (Ramen, CLIP ViT-B/32, B = 100, paper config `cfg/CIFAR10C/Ramen.yaml`: K = 7,500, k = 50, β = 5,
SignSGD lr 0.01, fp16 priorities):

| Protocol | Stream | Memory reset |
|---|---|---|
| independent | each corruption alone | at every corruption |
| seq_fwd / seq_rev | the group's corruptions one after another, each shuffled | never |
| mixed | one shuffled stream of the group's images | never |
| mixed_15 | **paper protocol**: all 15 corruptions shuffled (150,000 images), group's columns read out (cached harness run) | never |
| mixed_fp32 | seed-0 check of mixed with fp32 eviction priorities | never |

**Seeds** 0–4 set the shuffle order inside each stream. Inside one corruption the harness uses the same seeded
permutation in single and sequential mode, so images pair one-to-one across those protocols.
NoAdapt (zero-shot CLIP, 7-template ensemble) is per-image deterministic.

**How produced.** Noise: `run_queue.sh` → `run_noise_streams.py` (the runs of notebook 01, reused). Blur / weather /
digital: `setsid nohup bash run_group_queue.sh` (GPUs 1–2) → `run_group_streams.py <seed> <group> <protocol>` →
`CorruptionSubsetExperiment` (`noise_streams.py`, subclass of the harness's `CIFAR10CExperiment` that keeps the listed
corruptions in the listed order). Smoke check (`run_group_streams.py --smoke`, blur, 200 per corruption): first
corruption of seq_fwd and seq_rev 200 of 200 identical to independent. Tables: `group_analysis.py` →
`results/groups_*.csv`.

**What counts as a result.** Paired per-seed difference A − B; real if |mean| > noise floor = 2 × (max − min) of the
reference protocol B over seeds 0–4 (deliberately strict). Reported with mean ± s.d., k of 5 seeds positive, and the
per-image fixed/broken counts out of 10,000."""

MATH = r"""## Formulation

Baseline Ramen (shared notation). Batch $t$ holds $x_1,\dots,x_B$ ($B=100$); $\theta_0$ = LayerNorm affine parameters of
the CLIP image encoder; $w_c$ = text embedding of class $c$.

$$z_i = \frac{f_{\theta_0}(x_i)}{\lVert f_{\theta_0}(x_i)\rVert_2},\quad p_i=\operatorname{softmax}(100\,z_i^\top W),\quad
\hat y_i=\arg\max_c p_{ic},\quad H_i=-\textstyle\sum_c p_{ic}\log p_{ic},\quad g_i=\nabla_\theta H_i|_{\theta_0}$$

1. **Write** $(z_i,g_i,H_i,\pi_i)$ into queue $\mathcal M_{\hat y_i}$ (capacity $K$; a full queue replaces its lowest priority $\pi$).
2. **Retrieve** $\mathcal N_k^c(z_i)$, the $k$ nearest entries of every non-empty queue.
3. **Aggregate** $\hat g_i=\frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}}g_j$.
4. **Update** $\theta_i=\theta_0-\eta\,\mathrm{sign}(\hat g_i)$, predict, reset $\theta_i\leftarrow\theta_0$.

**Nothing in the method changes; only the stream $\mathcal S$ and therefore the memory state $\mathcal M^{(t)}$ change.**
For a group with corruptions $D_1,\dots,D_m$ (forward order):

| Protocol | Stream $\mathcal S$ | $\mathcal M^{(t)}$ for a batch from $D_j$ |
|---|---|---|
| independent | $\pi(D_1)$; reset; …; reset; $\pi(D_m)$ | earlier batches of $D_j$ only |
| seq_fwd | $\pi(D_1)\,\|\,\pi(D_2)\,\|\cdots\|\,\pi(D_m)$ | all of $D_1..D_{j-1}$ + earlier batches of $D_j$ |
| seq_rev | $\pi(D_m)\,\|\cdots\|\,\pi(D_1)$ | all of $D_{j+1}..D_m$ + earlier batches of $D_j$ |
| mixed | $\pi(D_1\cup\dots\cup D_m)$ | earlier batches of the shuffled group |
| mixed_15 | $\pi(D_1\cup\dots\cup D_{15})$ | earlier batches of all 15 corruptions |

$\pi(\cdot)$ = seeded random permutation; $\|$ = concatenation. "All of $D_1..D_{j-1}$" holds while no queue is full;
a class queue fills only if zero-shot predicts that class for more than $K$ images of the stream (counts in Data).

| Symbol | Code | Config key | Value |
|---|---|---|---|
| $K$ | `PriorityCache.max_capacity` | `max_capacity` | 7,500 |
| $k$ | `query(topk)` | `topk` | 50 |
| $\beta$ | `Ramen.beta` | `beta` | 5.0 |
| $\eta$ | SignSGD | `lr` | 0.01 |
| $\pi_i$ | `Ramen.counter` | `priority_fp32` | fp16 (fp32 in `mixed_fp32`) |
| stream | `RamenExperiment.run` | `tta_mode` ∈ mixed / single / sequential; corruption list + order in `CorruptionSubsetExperiment` | |"""

SETUP = r"""import sys, os
sys.path.insert(0, '.')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from group_analysis import GroupResults, GROUPS, MAIN, SHORT, COMPARISONS, all_paired
from ramen_analysis import BLUE, MUTED, GRID, SURFACE, TEXT_2
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
GR = {g: GroupResults(g) for g in GROUPS}
PR = all_paired()
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']"""

DATA = r"""## Data
CIFAR-10-C severity 5, 10 classes, 10,000 test images per corruption. Zero-shot errors per corruption, and how many
images zero-shot files into its largest class queue in each group stream (a queue fills and starts evicting only above
K = 7,500):"""

DATA_CODE = r"""rows = []
for g, gr in GR.items():
    na = gr.load('NoAdapt', 0)
    for c in gr.corruptions:
        d = na.loc[c]
        rows.append({'group': g, 'corruption': c, 'images': len(d), 'zero-shot errors': int((~d.correct).sum()),
                     'zero-shot acc %': round(d.correct.mean() * 100, 2)})
print(pd.DataFrame(rows).to_string(index=False))
print('\nzero-shot class queues per group stream (K = 7,500):')
for g, gr in GR.items():
    na = gr.load('NoAdapt', 0); vc = na.pred.value_counts(); n = len(na)
    full = [f'{CLASSES[c]} {v:,} ({v / n * 100:.1f}%)' for c, v in vc.items() if v > 7500]
    print(f'  {g:8s} {n:,} images; largest queue {CLASSES[vc.index[0]]} {vc.iloc[0]:,} ({vc.iloc[0] / n * 100:.1f}%); '
          f'over K: {", ".join(full) or "none"}')"""

SANITY = r"""## Sanity checks
- G1: the first corruption of a sequential stream sees the same memory as its independent run, so its predictions must
  be identical (forward: the first corruption; reversed: the last).
- fp32 vs fp16 eviction priorities on the mixed group stream, seed 0."""

SANITY_CODE = r"""for g, gr in GR.items():
    first, last = gr.corruptions[0], gr.corruptions[-1]
    same_f = sum((gr.load('seq_fwd', s).loc[first].pred == gr.load('independent', s).loc[first].pred).sum() for s in range(5))
    same_r = sum((gr.load('seq_rev', s).loc[last].pred == gr.load('independent', s).loc[last].pred).sum() for s in range(5))
    a, b = gr.load('mixed_fp32', 0), gr.load('mixed', 0)
    print(f'{g:8s} seq_fwd {first}: {same_f:,} of 50,000 identical (5 seeds); seq_rev {last}: {same_r:,} of 50,000; '
          f'fp32 − fp16 mixed s0: {(a.correct.mean() - b.correct.mean()) * 100:+.2f} pts, '
          f'{(a.pred == b.pred).sum():,} of {len(a):,} predictions identical')
# mixed_15 passes the fp16 freeze (150,000 > 65,520 images); a cached seed-0 fp32 15-mix run exists (harness, name fp32prio)
from group_analysis import RES, PREFIX
f32 = pd.read_pickle(f'{RES}/{PREFIX}_mixed_nall_bs100_s0_fp32prio.pkl').groupby('domain', observed=True).correct.mean() * 100
f16 = pd.read_pickle(f'{RES}/{PREFIX}_mixed_nall_bs100_s0_Ramen.pkl').groupby('domain', observed=True).correct.mean() * 100
print('\nmixed_15 fp32 − fp16 priorities, seed 0 (group avg; largest single column):')
for g, cs in GROUPS.items():
    d = (f32 - f16)[list(cs)]
    print(f'  {g:8s} {d.mean():+.2f}  (max |column| {d.abs().max():.2f}, {SHORT[d.abs().idxmax()]})')"""

RESULTS = r"""## Results: accuracy per protocol (mean ± s.d. over seeds 0–4)
One table per group. `floor avg` = 2 × (max − min) of that protocol's group average over the 5 seeds."""

RESULTS_CODE = r"""for g, gr in GR.items():
    s = gr.summary().rename(columns=SHORT, level=0)
    print(f'\n{g} ({len(gr.corruptions)} × 10,000 images)'); display(s)"""

HEAD_MD = r"""## Group averages: does the protocol matter?
Paired difference against **independent** (each corruption alone). Dot = mean over 5 seeds, bar = ± s.d., grey band =
± noise floor of independent; blue = above the floor. Label = seeds positive of 5."""

HEAD_CODE = r"""fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
comps = [c for c in COMPARISONS if c[1] == 'independent']
for ax, g in zip(axes, GROUPS):
    d = PR[(PR.group == g) & (PR.column == 'group_avg') & PR.comparison.isin([f'{a} − {b}' for a, b in comps])]
    d = d.set_index('comparison').reindex([f'{a} − {b}' for a, b in comps])
    y = np.arange(len(d))[::-1]
    for yi, (lab, r) in zip(y, d.iterrows()):
        ax.fill_betweenx([yi - .35, yi + .35], -r.floor, r.floor, color=GRID, lw=0)
        ax.errorbar(r['mean'], yi, xerr=r.sd, fmt='o', ms=8, mec=SURFACE, mew=1.5,
                    color=BLUE if r.real else MUTED, ecolor=BLUE if r.real else MUTED, capsize=3)
        ax.annotate(f'{r.n_positive}/5', (r['mean'], yi), xytext=(0, 8), textcoords='offset points', ha='center',
                    fontsize=8, color=TEXT_2)
    ax.axvline(0, color=TEXT_2, lw=.8); ax.set_title(g); ax.set_xlabel('group-average difference (pts)')
axes[0].set_yticks(np.arange(len(comps))[::-1], [f'{a} − {b}' for a, b in comps])
fig.suptitle(HEAD_TITLE, x=0.01, ha='left', fontweight='bold')
plt.tight_layout(); plt.show()"""

PER_MD = r"""## Per corruption: which corruptions does the stream help or hurt?
Rows = groups, columns = protocol − independent. Corruptions listed in forward order (top = first in seq_fwd).
Grey band = ± floor of independent for that corruption; blue = above the floor. Label = seeds positive, net images
per seed (fixed − broken, of 10,000). The `mixed_15 − independent` column answers, for every paper column, how much the
paper's 15-corruption mixture moves it compared with running that corruption alone."""

PER_CODE = r"""comps = [c for c in COMPARISONS if c[1] == 'independent']
fig, axes = plt.subplots(4, len(comps), figsize=(17, 13), sharex=True)
for i, g in enumerate(GROUPS):
    cs = GR[g].corruptions
    for j, (a, b) in enumerate(comps):
        ax = axes[i, j]
        d = PR[(PR.group == g) & (PR.comparison == f'{a} − {b}') & PR.column.isin(cs)].set_index('column').reindex(cs)
        y = np.arange(len(cs))[::-1]
        for yi, (c, r) in zip(y, d.iterrows()):
            ax.fill_betweenx([yi - .35, yi + .35], -r.floor, r.floor, color=GRID, lw=0)
            col = BLUE if r.real else MUTED
            ax.errorbar(r['mean'], yi, xerr=r.sd, fmt='o', ms=7, mec=SURFACE, mew=1.2, color=col, ecolor=col, capsize=3)
            ax.annotate(f"{r.n_positive}/5, {r['net/seed']:+.0f}", (r['mean'], yi), xytext=(0, 7),
                        textcoords='offset points', ha='center', fontsize=7.5, color=TEXT_2)
        ax.axvline(0, color=TEXT_2, lw=.8)
        ax.set_yticks(y, [SHORT[c] for c in cs]); ax.set_ylim(-.7, len(cs) - .3)
        if i == 0: ax.set_title(f'{a} − {b}', fontsize=10)
        if j == 0: ax.set_ylabel(g, fontsize=11, fontweight='bold')
        if i == 3: ax.set_xlabel('accuracy difference (pts)')
fig.suptitle(PER_TITLE, x=0.01, ha='left', fontweight='bold')
plt.tight_layout(); plt.show()"""

TABLE_MD = r"""## All paired differences above the floor
Full table (all groups × comparisons × columns) in `results/groups_paired.csv`."""

TABLE_CODE = r"""cols = ['group', 'comparison', 'column', 'mean', 'sd', 'n_positive', 'floor', 'fixed/seed', 'broken/seed', 'net/seed']
display(PR[PR.real][cols].round(2).reset_index(drop=True))
print(f'{int(PR.real.sum())} of {len(PR)} differences clear their floor; '
      f'group averages: {int(PR[PR.column == "group_avg"].real.sum())} of {int((PR.column == "group_avg").sum())}')"""

EXTRA_MD = r"""## Paper columns vs each corruption run alone (all 15)
mixed_15 (paper protocol) − independent, per corruption, sorted. This is how far each Table-1 column sits from the
single-corruption number."""

EXTRA_CODE = r"""d = PR[(PR.comparison == 'mixed_15 − independent') & (PR.column != 'group_avg')].copy()
ind = pd.concat([GR[g].table[GR[g].table.protocol == 'independent'][GR[g].corruptions].mean() for g in GROUPS])
m15 = pd.concat([GR[g].table[GR[g].table.protocol == 'mixed_15'][GR[g].corruptions].mean() for g in GROUPS])
d['independent'] = d.column.map(ind).values; d['mixed_15'] = d.column.map(m15).values
d = d.sort_values('mean')
fig, ax = plt.subplots(figsize=(9, 5.2))
y = np.arange(len(d))
for yi, (_, r) in zip(y, d.iterrows()):
    ax.fill_betweenx([yi - .35, yi + .35], -r.floor, r.floor, color=GRID, lw=0)
    col = BLUE if r.real else MUTED
    ax.errorbar(r['mean'], yi, xerr=r.sd, fmt='o', ms=8, mec=SURFACE, mew=1.5, color=col, ecolor=col, capsize=3)
    ax.annotate(f"{r.independent:.1f} → {r.mixed_15:.1f}  ({r.n_positive}/5)", (max(r['mean'] + r.sd, r.floor), yi),
                xytext=(6, -3), textcoords='offset points', fontsize=8, color=TEXT_2)
ax.set_yticks(y, [f'{SHORT[c]} ({g})' for c, g in zip(d.column, d.group)])
ax.axvline(0, color=TEXT_2, lw=.8); ax.set_xlabel('mixed_15 − independent (pts); label: independent → mixed_15 acc')
ax.set_title(EXTRA_TITLE, fontsize=11)
plt.tight_layout(); plt.show()
display(d[['group', 'column', 'independent', 'mixed_15', 'mean', 'sd', 'n_positive', 'floor', 'net/seed']].round(2))

# the paper's headline number: average over all 15 corruptions, per seed
avg15 = {}
for p in ['independent', 'mixed_15']:
    avg15[p] = np.array([np.mean([v for g in GROUPS for v in GR[g].table[(GR[g].table.protocol == p) &
                         (GR[g].table.seed == s)][GR[g].corruptions].iloc[0]]) for s in range(5)])
dd = avg15['mixed_15'] - avg15['independent']
fl = 2 * (avg15['independent'].max() - avg15['independent'].min())
print(f"15-corruption average: independent {avg15['independent'].mean():.2f} ± {avg15['independent'].std(ddof=1):.2f}, "
      f"mixed_15 {avg15['mixed_15'].mean():.2f} ± {avg15['mixed_15'].std(ddof=1):.2f}; "
      f"difference {dd.mean():+.2f} ± {dd.std(ddof=1):.2f} ({(dd > 0).sum()}/5 positive), floor {fl:.2f}")"""

TIME_MD = r"""## When in a segment the effect appears
For every per-corruption sequential effect above the floor (and noise→shot for comparison): protocol − independent
in each fifth (2,000 images) of that corruption's segment, mean over 5 seeds. Same images in the same order in both
protocols; the only difference is what the memory already holds when the segment starts."""

TIME_CODE = r"""cases = [('noise', 'seq_fwd', 'shot_noise'), ('blur', 'seq_fwd', 'motion_blur'), ('blur', 'seq_rev', 'defocus_blur'),
         ('weather', 'seq_fwd', 'frost'), ('weather', 'seq_rev', 'frost'), ('digital', 'seq_fwd', 'elastic_transform'),
         ('digital', 'seq_rev', 'elastic_transform'), ('digital', 'seq_fwd', 'pixelate'),
         ('digital', 'seq_fwd', 'jpeg_compression')]
rows = []
for g, p, c in cases:
    gr = GR[g]; diff, ind = [], []
    for s in range(5):
        A = gr.load(p, s).loc[c].sort_values('position'); B = gr.load('independent', s).loc[c].reindex(A.index)
        q = np.arange(len(A)) * 5 // len(A)
        diff.append([(A.correct.values[q == i].mean() - B.correct.values[q == i].mean()) * 100 for i in range(5)])
        ind.append([B.correct.values[q == i].mean() * 100 for i in range(5)])
    before = gr.corruptions[:gr.corruptions.index(c)] if p == 'seq_fwd' else gr.corruptions[gr.corruptions.index(c) + 1:][::-1]
    rows.append({'case': f'{SHORT[c]} after {" + ".join(SHORT[b] for b in before)}', **{f'fifth {i + 1}': v for i, v in enumerate(np.mean(diff, 0))},
                 'independent acc, fifths 1→5': ' / '.join(f'{v:.1f}' for v in np.mean(ind, 0))})
tm = pd.DataFrame(rows).set_index('case')
display(tm.round(2))
fig, ax = plt.subplots(figsize=(9, 4))
for (case, r), col in zip(tm.iterrows(), ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948', '#52514e']):
    ax.plot(range(1, 6), r[[f'fifth {i}' for i in range(1, 6)]].astype(float).values, lw=2, marker='o', ms=7,
            mec=SURFACE, mew=1.5, color=col, label=case)
ax.axhline(0, color=TEXT_2, lw=.8); ax.set_xticks(range(1, 6), [f'{i}\n(images {(i - 1) * 2}k–{i * 2}k)' for i in range(1, 6)])
ax.set_xlabel('fifth of the corruption segment'); ax.set_ylabel('sequential − independent (pts)')
ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
ax.set_title(TIME_TITLE, fontsize=11)
plt.tight_layout(); plt.show()"""

# Filled in after the results are in (finding in the title).
HEAD_TITLE = ('Group averages: only weather and digital move beyond the floor, and only downward '
              '(digital seq_fwd −0.80, mixed_15 −1.25; weather seq_rev −0.41, mixed_15 −0.64)')
PER_TITLE = ('Outside noise, memory from other corruptions mostly hurts: frost −1.4 to −1.8 in every shared protocol, '
             'pixelate −2.0 after contrast + elastic, motion −1.2 after defocus + glass')
EXTRA_TITLE = 'Paper protocol vs each corruption alone: 6 of 15 columns move beyond the floor (glass +2.1, pixelate −2.3)'
TIME_TITLE = ("Effects are largest at the start of a segment and fade as the corruption's own entries accumulate")
INTERP = r"""## Interpretation

**Pre-registered hypotheses.**
- **G1 holds exactly**: the first corruption of every sequential stream gives 50,000 of 50,000 identical predictions
  to independent (all groups, both orders).
- **G2 fails for two groups.** Blur and noise group averages stay within the floor under every protocol. Digital
  seq_fwd − independent = −0.80 ± 0.13 (0/5, floor 0.50) and weather seq_rev − independent = −0.41 ± 0.06 (0/5,
  floor 0.36) clear it, both downward.
- **G3 is refuted.** Blur shows no sequential gain above the floor: glass blur +0.83 / +0.87 (5/5 seeds, but the glass
  floor is 1.90). The real per-corruption sequential effects outside noise are all **losses**: motion −1.23 after
  defocus + glass, defocus −0.85 after zoom + motion + glass, frost −1.43 after snow and −1.63 after brightness + fog,
  elastic −0.81 / −0.99 in both orders, pixelate −1.99 and jpeg −0.40 after the digital corruptions before them.
  Only noise→shot (+1.90) is a real gain.
- **G4 fails for weather and digital.** mixed_15 − independent on the group average: noise +0.14, blur +0.41 (both
  within floor), weather −0.64 ± 0.15 (floor 0.36), digital −1.25 ± 0.08 (floor 0.50).

**What this means for the paper's numbers.**
- Every Table-1 column is read out of one 15-corruption stream, and 6 of the 15 columns sit beyond the floor from the
  single-corruption number: glass +2.08, defocus −0.71, frost −1.81, elastic −1.11, pixelate −2.30, jpeg −1.33
  (pts; net −71 to +208 images of 10,000 per seed).
- On the 15-corruption average, the paper protocol is **−0.36 ± 0.10 below** running each corruption alone (0/5 seeds,
  floor 0.25): 72.62 vs 72.99. Mixing helps noise and blur slightly and costs weather and digital more.
- The fp16 priority freeze (which the 150,000-image 15-mix passes) does not explain this: fp32 − fp16 on the 15-mix,
  seed 0, is −0.05 to +0.15 on the group averages.
- A group-only mixture is not uniformly better than the 15-mix either: digital +0.85 (5/5, floor 0.46) and weather
  +0.47 (5/5, at the floor) prefer their own mixture, blur prefers the 15-mix (−0.41, 0/5, floor 0.27; glass blur gets
  +0.86 more in the 15-mix).

**When the effect appears.** Every effect, gain or loss, is largest in the first 2,000 images of the segment and fades
as the corruption's own entries accumulate: pixelate after contrast + elastic −5.9 → −2.4 → −0.7 → −1.0 → 0.0;
frost after brightness + fog −2.8 → −0.8; shot after gaussian +2.6 → +1.0. Independent runs show no warm-up dip
(their per-fifth accuracy is flat within about 1 point), so **starting from an empty memory is fine; starting from a
memory full of another corruption's entries is what moves accuracy**, up when that corruption is close (gaussian for
shot) and down otherwise.

**Why (hypothesis, not measured here).** Early in a segment most retrieved neighbours $\mathcal N_k^c(z_i)$ come from
earlier corruptions, and their entropy gradients $g_j$ point in directions that suit those corruptions, not the
current one. As the corruption's own entries fill the queues they win the nearest-neighbour search and the effect
fades. A support-composition log (RamenLog: share of retrieved entries per corruption over the segment) would test this
directly; it was not run. No queue overflows in the blur, weather or digital streams (largest: bird 7,500 = K in blur),
so eviction does not explain it.

**Caveats.** One order per direction; CIFAR-10-C sev. 5 and ViT-B/32 only; per-corruption floors are wide where the
independent run is noisy (glass 1.90, pixelate 1.86, fog 1.02). Seeds change the shuffle only. The mixed_15 runs are
the cached harness runs (fp16); only seed 0 has an fp32 15-mix."""

GLOSSARY = r"""## Glossary
- **independent / single-domain**: each corruption is its own stream; Ramen's memory is reset between corruptions.
- **sequential (continual), seq_fwd / seq_rev**: a group's corruptions arrive one after another, never reset; the memory
  carries over. fwd = the order in the table above, rev = reversed.
- **mixed**: all images of the group are shuffled into one stream; per-corruption accuracy is read out afterwards.
- **mixed_15**: the paper protocol, one shuffled stream of all 15 corruptions (150,000 images).
- **noise floor**: 2 × (max − min) of the reference protocol's accuracy over seeds 0–4.
- **fixed / broken**: an image correct under protocol A but wrong under B / the reverse (same image, same seed).
- **queue**: Ramen's memory has one queue per zero-shot-predicted class, capacity K = 7,500.
- **fp16 priority freeze**: Ramen's arrival counter in fp16 stops increasing after 65,520 images, so full queues stop
  evicting by recency. Group streams (≤ 40,000 images) never reach it; mixed_15 (150,000) does."""


def build():
    nb = nbformat.v4.new_notebook()
    titles = (f'HEAD_TITLE = {HEAD_TITLE!r}\nPER_TITLE = {PER_TITLE!r}\nEXTRA_TITLE = {EXTRA_TITLE!r}\n'
              f'TIME_TITLE = {TIME_TITLE!r}')
    nb.cells = [md(HEADER), md(MATH), code(SETUP + '\n' + titles), md(DATA), code(DATA_CODE), md(SANITY),
                code(SANITY_CODE), md(RESULTS), code(RESULTS_CODE), md(HEAD_MD), code(HEAD_CODE), md(PER_MD),
                code(PER_CODE), md(EXTRA_MD), code(EXTRA_CODE), md(TIME_MD), code(TIME_CODE), md(TABLE_MD),
                code(TABLE_CODE), md(INTERP), md(GLOSSARY)]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    ExecutePreprocessor(timeout=1200, kernel_name='python3').preprocess(nb, {'metadata': {'path': HERE}})
    path = os.path.join(HERE, '02_corruption_groups.ipynb')
    nbformat.write(nb, path)
    print('wrote', path)


if __name__ == '__main__':
    build()
