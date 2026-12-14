"""
Write 01_cache_purity_imagenetc.ipynb from the cached RamenPurity runs; nothing is re-run on a GPU.

    ~/miniconda3/envs/RAMEN/bin/python make_notebook.py
    ~/miniconda3/envs/RAMEN/bin/jupyter nbconvert --to notebook --execute --inplace 01_cache_purity_imagenetc.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

HEADER = r"""# How pure is Ramen's active set on ImageNet-C, and does purity differ between right and wrong predictions?

**Question.** Every test image $i$ gets one update step built from its *active set*: the entries Ramen retrieves from
its memory. When Ramen's final prediction is **wrong**, how many of those entries really belong to the image's own
true class? And how does that compare with images Ramen gets **right**, and with all images together? Two readings
of "the entry matches the ground truth" are measured:
1. **Same-label share**: the entry's true label is the query's true label ($y_j = y_i$).
2. **Correctly filed share** (classic cache purity): the entry sits in the queue of its own true class ($\hat y_j = y_j$),
   whatever the query is.

**Hypothesis (descriptive).** If purity drives Ramen's outcome, wrong predictions should have a visibly smaller
same-label share and correctly-filed share than right ones. Earlier findings (RamenClean, true-label filing) say
purity never bought accuracy, so a small or no gap is the expected result.

**Why this test.** One logging run per seed of a subclass that gives *exactly* Ramen's predictions. The true labels
are read only after retrieval, for the log. They never reach the memory, the weights or the prediction, so this
is a description of Ramen itself, not an oracle method.

**Run.**

| Run name | What it is | Uses true labels? |
|---|---|---|
| `Ramen` (cached) | the baseline | no |
| `purity_ramen` | `RamenPurity` = Ramen + per-query purity log (`purity_methods.py`) | only in the log |

**Data.** ImageNet-C, severity 5, 15 corruptions × 5,000 validation images = 75,000 images, 1,000 classes, one
shuffled mixed stream, batch 100. CLIP ViT-B/16. Config `cfg/ImageNetC5K/RamenActive.yaml` with `active_set: all`
(= `cfg/ImageNetC5K/Ramen.yaml`: $K = 75$, $k = 1$, $\beta = 0$, SignSGD lr 0.01, fp16 priorities).

**Seeds.** 0–4. A seed sets the stream order. NoAdapt is the same for every seed. The mean ± std "over seeds" is
taken over the 5 per-seed means. "Per-image std" is the spread across images within a seed, averaged over seeds.

**How the runs were produced.** `run_purity.py smoke` (200 images × 15 corruptions: 3,000 of 3,000 predictions equal
Ramen), then `CUDA_VISIBLE_DEVICES=2 setsid nohup python run_purity.py run 0 1 2 3 4`. Caches:
`new_experiments/results/ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s<seed>_purity_ramen{.pkl,_stats.pkl}`.

**What counts as a result.** This is descriptive. A difference between groups is called clear when it is many times
its std over seeds and has the same sign in all 5 seeds.

**How to read this notebook.** 1 setup · 2 data · 3 sanity check · 4 purity by outcome (the main table) · 5 weight
composition · 6 along the stream · 7 does a same-label entry predict a fix? · 8 broken and fixed examples ·
9 interpretation · 10 glossary."""

MATH = r"""## Method: what is measured (Ramen notation)

Batch $t$ holds $x_1,\dots,x_B$ ($B = 100$). $z_i$ = normalised zero-shot CLIP feature, $p_i = \operatorname{softmax}(100\,z_i^\top W)$,
$\hat y_i = \arg\max_c p_{ic}$ (zero-shot class), $H_i$ = entropy of $p_i$, $g_i = \nabla_\theta H_i|_{\theta_0}$.

1. **Write**: $(z_i, g_i, H_i, \pi_i)$ goes into queue $\mathcal M_{\hat y_i}$ (capacity $K$, the newest $K$ kept), before retrieval.
2. **Retrieve**: from every non-empty queue $c$, the $k$ nearest entries $\mathcal N_k^c(z_i)$. The **active set** is
$$\mathcal A_i = \bigcup_{c \in C_i} \mathcal N_k^c(z_i), \qquad C_i = \{c : \mathcal M_c \ne \emptyset\},\qquad
|\mathcal A_i| = k\,|C_i| \text{ (here } k = 1).$$
3. **Aggregate**: $\hat g_i = \frac{1}{|C_i|}\sum_{j \in \mathcal A_i} w_{ij}\, g_j$ with $w_{ij} = e^{-H_j} e^{-\beta d_{ij}}$ ($\beta = 0$ here, so $w_{ij} = e^{-H_j}$).
4. **Update and predict**: $\theta_i = \theta_0 - \eta\,\operatorname{sign}(\hat g_i)$, $\hat y^{\text{R}}_i = \arg\max_c \operatorname{softmax}(100\,\tilde z_i^\top W)_c$, then reset.

With $k = 1$ and $\beta = 0$, the query's own entry $j = i$ is the nearest member of $\mathcal M_{\hat y_i}$ (distance 0), so it is always in $\mathcal A_i$.
All shares below therefore **exclude the own entry** ($\mathcal A_i^- = \mathcal A_i \setminus \{i\}$); its weight is reported separately.

**Logged purity (uses the true labels $y$, description only).**
$$f^{\text{match}}_i = \frac{|\{j \in \mathcal A_i^- : y_j = y_i\}|}{|\mathcal A_i^-|},\qquad
s^{\text{match}}_i = \frac{\sum_{j \in \mathcal A_i^-,\, y_j = y_i} w_{ij}}{\sum_{j \in \mathcal A_i^-} w_{ij}}$$
$$f^{\text{clean}}_i = \frac{|\{j \in \mathcal A_i^- : \hat y_j = y_j\}|}{|\mathcal A_i^-|},\qquad
s^{\text{clean}}_i = \frac{\sum_{j \in \mathcal A_i^-,\, \hat y_j = y_j} w_{ij}}{\sum_{j \in \mathcal A_i^-} w_{ij}}$$
Own-entry weight $\omega_i = w_{ii} / \sum_{j \in \mathcal A_i} w_{ij}$. Composition of the full weight (four disjoint parts that sum to 1):
own $\omega_i$ · same label $(1-\omega_i)s^{\text{match}}_i$ · other label, correctly filed · other label, misfiled.

**Groups.** Ramen wrong ($\hat y^{\text R}_i \ne y_i$), Ramen right, all. Transitions against zero-shot: fixed (zs wrong → Ramen right),
broken (zs right → Ramen wrong), both right, both wrong.

| Symbol | Meaning | Code (`purity_methods.RamenPurity`) | Value |
|---|---|---|---|
| $\mathcal A_i$ | active set | `entry_ids` given to `log_support` | $\lvert\mathcal A_i\rvert$ = `n_active` |
| $f^{\text{match}}_i$, $s^{\text{match}}_i$ | same-label share (count, weight) | `n_match_ns`, `w_match_ns` | — |
| $f^{\text{clean}}_i$, $s^{\text{clean}}_i$ | correctly filed share | `n_clean_ns`, `w_clean_ns` | — |
| $\omega_i$ | own-entry weight share | `self_w` | — |
| $K, k, \beta, \eta$ | capacity, neighbours, temperature, step | `max_capacity`, `topk`, `beta`, `lr` | 75, 1, 0, 0.01 |"""

SETUP = r"""import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''   # CPU only: everything is read from cache
sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
from experiment import make_local_experiment, SEEDS
import analysis as A
import plots as P
pd.set_option('display.width', 200)
plt.rcParams.update({'figure.dpi': 110, 'font.family': 'DejaVu Sans'})

runs = {s: A.PurityRun(s) for s in SEEDS if A.PurityRun.exists(s)}
SEEDS = tuple(runs)
print('seeds loaded:', SEEDS)
exp = make_local_experiment('ImageNetC5K', seed=0).load()   # images and class names, for the gallery
df0 = runs[0].frame"""

DATA = r"""rows = []
for s, r in runs.items():
    d = r.frame
    n = len(d)
    rows.append({'seed': s, 'images': n,
                 'zero-shot correct': f'{d.zs_correct.sum():,} ({d.zs_correct.mean():.2%})',
                 'Ramen correct': f'{d.correct.sum():,} ({d.correct.mean():.2%})',
                 'fixed': f'{(d.transition == "fixed").sum():,} ({(d.transition == "fixed").mean():.2%})',
                 'broken': f'{(d.transition == "broken").sum():,} ({(d.transition == "broken").mean():.2%})',
                 'mean |A_i| (entries)': round(d.n_active.mean(), 1),
                 'Ramen acc, domain-avg %': round(d.groupby('domain', observed=True).correct.mean().mean() * 100, 2)})
display(pd.DataFrame(rows).set_index('seed'))
print('Per corruption (seed 0): 5,000 images each')
display(df0.groupby('domain', observed=True).agg(images=('label', 'size'), zs_acc=('zs_correct', 'mean'),
        ramen_acc=('correct', 'mean'), mean_active=('n_active', 'mean')).round(3))"""

SANITY = r"""for s, r in runs.items():
    same, n = r.check_against_ramen()
    print(f'seed {s}: purity_ramen == cached Ramen on {same:,} of {n:,} images ({same / n:.2%})')
    assert same == n"""

MAIN_MD = r"""## 4. Purity of the active set, by Ramen's final outcome

The four columns from section "Method": same-label share and correctly-filed share, each as a fraction of entries
and as a share of retrieval weight, all **without** the query's own entry. Values in %. "mean %" is the mean over
the 5 seeds of each seed's per-image mean; "± std over 5 seeds" is the std of those 5 means; "per-image std %" is the
within-seed spread across images (averaged over seeds)."""

MAIN = r"""long = A.by_group(runs, A.METRICS, 'outcome', A.OUTCOMES)
tab = A.summary(long)
for m, lab in A.METRICS.items():
    print(f'\n{m}: {lab}')
    display(tab.xs(m, level='metric'))"""

MAIN_COUNTS = r"""# The same in absolute numbers of entries (seed-averaged per-image means): what "a fraction" means in images
cnt = pd.concat([r.frame.groupby('outcome')[['n_active', 'n_match_ns', 'n_clean_ns', 'self_w']].mean().assign(seed=s)
                 for s, r in runs.items()])
c = cnt.groupby(level=0).mean().drop(columns='seed').reindex(A.OUTCOMES[:2])
c.loc['all'] = pd.concat([r.frame[['n_active', 'n_match_ns', 'n_clean_ns', 'self_w']].mean() for r in runs.values()], axis=1).mean(1)
c.columns = ['entries in A_i', 'same-label entries (excl. own)', 'correctly filed entries (excl. own)', 'own-entry weight share']
display(c.round(3))
anym = A.by_group(runs, ['any_match_ns'], 'outcome', A.OUTCOMES)
print('Images whose active set holds at least one OTHER image of their true class (mean over seeds):')
for g, t in anym.groupby('group', sort=False):
    print(f'  {g:12s}: {t["mean"].mean():.2%} ± {t["mean"].std():.2%} of {t.n.mean():,.0f} images')"""

DOTS = r"""fig = P.purity_dots(long, A.METRICS, A.OUTCOMES,
                   'Ramen-wrong and Ramen-right images draw on active sets of similar purity')
plt.show()"""

TRANS_MD = r"""### By transition against zero-shot (fixed / broken / both right / both wrong)"""

TRANS = r"""long_t = A.by_group(runs, A.METRICS, 'transition', A.TRANSITIONS)
tab_t = A.summary(long_t)
for m, lab in A.METRICS.items():
    print(f'\n{m}: {lab}')
    display(tab_t.xs(m, level='metric'))
fig = P.purity_dots(long_t, A.METRICS, A.TRANSITIONS, 'Purity of the active set by zero-shot → Ramen transition')
plt.show()"""

PERSEED = r"""# Paired per-seed gap (Ramen right − Ramen wrong), points: is the sign the same in every seed?
g = long.pivot_table(index=['metric', 'seed'], columns='group', values='mean')
gap = ((g['Ramen right'] - g['Ramen wrong']) * 100).unstack('seed')
gap['mean'], gap['std'], gap['seeds > 0'] = gap.mean(1), gap.std(1), (gap[list(SEEDS)] > 0).sum(1)
display(gap.round(3))"""

COMP_MD = r"""## 5. Where the update's weight comes from

The full active-set weight split into four disjoint parts (own entry included). This shows how much of each update
comes from the image itself, from other images of its class, and from other classes' entries (correctly filed or misfiled)."""

COMP = r"""for by, order in (('outcome', A.OUTCOMES), ('transition', A.TRANSITIONS)):
    mean, std = A.composition_by(runs, by, order)
    display((mean * 100).round(2).astype(str) + ' ± ' + (std * 100).round(2).astype(str))
    P.composition_bars(mean, std, A.PARTS, f'By {by}: >99% of the update weight comes from other classes; '
                       'Ramen-right images get slightly more correctly-filed weight')
    plt.show()"""

STREAM_MD = r"""## 6. Along the stream (seed 0)

The memory fills during the stream ($|\mathcal A_i|$ grows as more class queues become non-empty), so the shares are not
stationary. The lines show the mean per 2,500-image bin."""

STREAM = r"""prof = {'same-label share of weight (excl. own)': A.stream_profile(df0, 'w_match_ns'),
        'correctly-filed share of weight (excl. own)': A.stream_profile(df0, 'w_clean_ns'),
        'own-entry weight share': A.stream_profile(df0, 'self_w')}
P.stream_lines(df0, prof, 'Purity along the stream, Ramen right vs wrong (seed 0)')
plt.show()
print('mean |A_i| per stream fifth:', df0.groupby(pd.qcut(df0.position, 5, labels=False)).n_active.mean().round(0).tolist())"""

PRED_MD = r"""## 7. Does having another image of the true class in the active set predict the outcome?

Ramen's and zero-shot's accuracy on images whose active set holds ≥ 1 other entry of their true class vs none,
and whether the entry retrieved from the queue of the **true** class (zero-shot-wrong images only) / of Ramen's
**predicted** class (own entry excluded) really has the query's true label."""

PRED = r"""t = A.accuracy_by(runs, 'any_match_ns')
agg = t.groupby('any_match_ns').agg(images=('images', 'mean'), ramen=('Ramen acc %', 'mean'), ramen_sd=('Ramen acc %', 'std'),
                                    zs=('zero-shot acc %', 'mean'))
agg['Ramen − zs (pts)'] = agg.ramen - agg.zs
display(agg.round(2))
# With k = 1 the own entry is the nearest member of the query's zero-shot queue, so it is excluded here:
#  - true-class queue: only zero-shot-WRONG images (their own entry sits in another queue)
#  - predicted-class queue: only images whose retrieved predicted-queue entry is not the query itself
rows = []
for s, r in runs.items():
    d = r.frame
    for g, x in [('Ramen wrong', d[~d.correct]), ('Ramen right', d[d.correct]), ('all', d)]:
        zw = x[~x.zs_correct]
        po = x[(x.predq_id >= 0) & (x.predq_id != x.position)]
        rows.append(dict(seed=s, group=g, images=len(x), zs_wrong_images=len(zw),
                         trueq_nonempty=(zw.trueq_n > 0).mean(), trueq_entry_same_label=(zw.trueq_match > 0).mean(),
                         predq_other_images=len(po), predq_entry_same_label=po.predq_match.mean()))
q = pd.DataFrame(rows).groupby('group', sort=False).agg(['mean', 'std']).drop(columns='seed')
display(q[['images', 'zs_wrong_images', 'predq_other_images']].round(0))
display((q[['trueq_nonempty', 'trueq_entry_same_label', 'predq_entry_same_label']] * 100).round(2))"""

PHOTO_MD = r"""### 7b. Same photo, other corruption

ImageNet-C shows each of its 5,000 photos in all 15 corruptions. So an "entry with the query's label" may be the **same
photo** under a different corruption, not another example of the class. The table counts those (exact on images with
≤ 4 same-label entries, which are all logged; coverage in the last column)."""

PHOTO = r"""rows = []
for s, r in runs.items():
    d = r.frame
    for g, x in [('Ramen wrong', d[~d.correct]), ('Ramen right', d[d.correct]), ('all', d)]:
        e = x[x.samephoto_exact]
        rows.append(dict(seed=s, group=g, images=len(x), same_label_entries=x.n_match_ns.mean(),
                         of_which_same_photo=e.n_samephoto.sum() / max(e.n_match_ns.sum(), 1),
                         any_same_label=x.any_match_ns.mean(), any_other_photo_same_label=e.any_match_other_photo.mean(),
                         coverage=x.samephoto_exact.mean()))
t = pd.DataFrame(rows).groupby('group', sort=False).agg(['mean', 'std']).drop(columns='seed')
display(t.round(4))
t2 = A.accuracy_by(runs, 'any_match_other_photo').groupby('any_match_other_photo')[['images', 'Ramen acc %', 'zero-shot acc %']].mean()
print('Accuracy split by "at least one OTHER photo of the true class in the active set":')
display(t2.round(2))"""

CONF_MD = r"""### 7c. Two checks on the differences that do show up

1. **Corruption confound.** Easy corruptions (brightness) have both more correct predictions and a cleaner memory.
   The gap Ramen right − wrong is recomputed inside each corruption and averaged over the 15.
2. **The entry from the true-class queue.** Zero-shot-wrong images only, so the image's own entry is not in that queue.
   Ramen's fix rate is split by whether the entry it retrieves from the true-class queue is a real member of the class,
   and if so whether it is the same photo under another corruption. *Correlational, not causal.*"""

CONF = r"""display(A.within_domain_gap(runs, list(A.METRICS)).round(3))
display(A.true_queue_fix(runs).round(2))"""

GAL_MD = r"""## 8. Broken and fixed examples (seed 0)

Three random **broken** images (zero-shot right → Ramen wrong) and three random **fixed** images (zero-shot wrong → Ramen
right), drawn after the first 20% of the stream so the memory is warm. Each row shows:
- **query**: true class, zero-shot class, Ramen class;
- **top weight**: the 4 active-set entries with the largest weight $w_{ij}$ (share of the query's total weight in the title);
- **same label**: up to 3 other retrieved entries whose true label is the query's (the highest-weight ones);
- **pred. queue**: the entry retrieved from the queue of Ramen's final prediction ("none" if that queue was empty).

A **red** title marks a misfiled entry (filed class ≠ its true class). A **green frame** marks an entry with the query's true label."""

GAL = r"""for kind in ('broken', 'fixed'):
    picks = A.pick(df0, kind, n=3, rng_seed=0)
    show = picks[['position', 'domain', 'n_active', 'n_match_ns', 'w_match_ns', 'n_clean_ns', 'w_clean_ns', 'self_w', 'n_samephoto', 'predq_match']].copy()
    show['true'] = [exp.classes[c] for c in picks.label]
    show['zero-shot'] = [exp.classes[c] for c in picks.zs_pred]
    show['Ramen'] = [exp.classes[c] for c in picks.pred]
    display(show.round(4))
    P.gallery(exp, runs[0], picks, f'{kind.upper()} examples: query and the cache entries behind its update')
    plt.show()"""

GAL_SUM = r"""# Are the shown examples typical? Same columns, mean over all fixed / broken images (seed 0), counts kept
cols = ['n_active', 'n_match_ns', 'w_match_ns', 'n_clean_ns', 'w_clean_ns', 'self_w', 'any_match_ns', 'n_samephoto']
display(df0.groupby('transition')[cols].mean().reindex(A.TRANSITIONS).assign(images=df0.transition.value_counts()).round(4))"""

INTERP = r"""## 9. Interpretation

Numbers are mean ± std over seeds 0–4 (75,000 images each; on average 50,230 Ramen-wrong and 24,770 Ramen-right).

**What the numbers say**
- **The active set is huge and almost never the query's class.** Each image retrieves on average 973 entries (one per
  non-empty class queue; 884 in the first fifth of the stream, 998 at the end). Only **2.27 of them (0.23%)** share the image's true
  label, and they carry **0.26%** of the weight. This hardly differs between Ramen wrong (2.33 entries, 0.24%) and right (2.14, 0.22%).
  If anything, wrong images have slightly *more* same-label entries (−0.020 ± 0.001 points, 0 of 5 seeds positive). 85.2% of
  wrong and 80.3% of right images have at least one such entry, and 36% of those entries are the **same photo** under another corruption.
- **Classic purity (entries correctly filed) is about 22% of entries but 52% of the weight**, because entries CLIP is confident
  about weigh more ($e^{-H_j}$) and are more often right. Ramen-right images draw on slightly cleaner sets: by count
  23.29 vs 21.46% (+1.83 ± 0.05), by weight 54.20 vs 50.94% (**+3.25 ± 0.20 points**, 5/5 seeds). Inside each corruption the
  weight gap shrinks to **+1.76 ± 0.10** (15 of 15 corruptions positive). So about half the raw gap is "easy corruptions have
  cleaner memory". The rest is small next to the per-image spread (std 7.4–7.7 points), so purity says almost nothing about one image.
- **Over 99% of every update comes from other classes' entries.** Own entry: 0.12% of the weight when Ramen ends wrong, 0.43% when
  right (both-right images 0.55%: zero-shot confident images weigh their own entry more). The rest is roughly half correctly filed
  and half misfiled entries of *other* classes. Ramen's step is a memory-wide average, not a vote of the query's class
  (same picture as the gradient-alignment and hubness notes).
- **The one image-level signal is the entry from the true-class queue.** For zero-shot-wrong images, that queue's nearest entry is
  a real member of the class in 37.7% of cases (20,541 of 54,540). Ramen then fixes **17.95%** vs **10.29%** otherwise (+7.8 points
  within corruptions, 15/15). About 36% of those real members are the same photo under another corruption (fix rate 25.5%). A
  different photo of the class still gives 14.4% vs 10.3%. When Ramen ends on a wrong class, the entry it retrieved from that
  class's queue has the query's true label only 8.8% of the time (52.0% when Ramen is right).

**What they don't say**
- All of this is correlational. A cleaner true-class entry could be a sign of an easier image, not the cause of the fix. The
  causal versions were tested before: purer memory (RamenClean, true-label filing) lowers accuracy, and hiding confident-wrong
  entries is worth only about +0.2.
- The ImageNet-C "same label" numbers mix in same-photo copies (36%). On a dataset without repeated photos the same-label share would be lower still.
- Per-image std is large for every metric. The ± over seeds is tiny because each seed has 75,000 images and the same NoAdapt
  predictions; it says the means are stable, not that the groups separate.

**Next step.** The true-class-queue split is the only lead. A causal check would be a GPU run that hides the same-photo copies
(`exclude_groups`, as in the label-value oracle) and looks at whether the 17.95 vs 10.29 fix-rate gap survives. If it drops to
the 14.4 vs 10.3 level, what is left is about 4 points of fix rate on the ~13,000 zero-shot errors whose true-class queue
returns a different photo of the class: about 540 images, i.e. at most about +0.7 accuracy points (an upper bound, since it is correlational)."""

GLOSS = r"""## 10. Glossary

| Term | Meaning |
|---|---|
| active set $\mathcal A_i$ | the memory entries retrieved for image $i$'s update: the $k$ nearest entries of every non-empty class queue ($k = 1$ on ImageNet-C) |
| entry / queue | one stored test image (feature, entropy gradient, entropy) / the per-class list it is stored in (capacity 75) |
| filed class $\hat y_j$ | the class queue an entry was written into = its zero-shot prediction |
| same-label share | fraction (or weight share) of the active set whose **true** label equals the query's true label, own entry excluded |
| correctly filed share | fraction (or weight share) of the active set whose filed class equals its own true label (classic cache purity), own entry excluded |
| own entry | the query itself, written into the memory before retrieval; always retrieved when $k = 1$, $\beta = 0$ |
| weight $w_{ij}$ | $e^{-H_j} e^{-\beta d_{ij}}$, Ramen's aggregation weight (here $e^{-H_j}$: confident entries count more, distance does not count) |
| fixed / broken | zero-shot wrong → Ramen right / zero-shot right → Ramen wrong |
| per-image std vs std over seeds | spread across images within one run / spread of the 5 per-seed means |
| oracle | a run that uses true labels to *act*; this notebook uses them only to *describe*, so it is not an oracle |"""


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [md(HEADER), md(MATH), md('## 1. Setup'), code(SETUP), md('## 2. The data the code ran on'), code(DATA),
                md('## 3. Sanity check: the logging run is Ramen'), code(SANITY),
                md(MAIN_MD), code(MAIN), code(MAIN_COUNTS), code(DOTS), code(PERSEED), md(TRANS_MD), code(TRANS),
                md(COMP_MD), code(COMP), md(STREAM_MD), code(STREAM), md(PRED_MD), code(PRED), md(PHOTO_MD), code(PHOTO), md(CONF_MD), code(CONF),
                md(GAL_MD), code(GAL), code(GAL_SUM), md(INTERP), md(GLOSS)]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nbf.write(nb, '01_cache_purity_imagenetc.ipynb')


if __name__ == '__main__':
    build()
