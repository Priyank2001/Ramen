"""
Writes 01_imagenet_hubness.ipynb from the cells below. Then execute it:

    python make_notebook.py
    jupyter nbconvert --to notebook --execute --inplace 01_imagenet_hubness.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Hubness on ImageNet: where it comes from, what is in the sink, and what Ramen does to it

**Question.** The 2026-11-21 hubness check showed that CLIP zero-shot on ImageNet-C piles predictions onto a few classes, and
that removing that pile-up (CSLS, inverted softmax, centring) does not buy accuracy. This notebook asks *why*. Is hubness a
property of the ImageNet head, or of the corruption? Which classes become hubs, and can they be predicted without labels?
What do the images in a sink still contain? And what does Ramen do to them?

**Expectations written before the tables (from a first look at seed 0).**
- E1: clean ImageNet val has little hubness, and its hubs absorb fine-grained neighbours (text cosine to the true class well above a random pair).
- E2: ImageNet-C's large sinks are corruption-specific, absorb images from hundreds of unrelated classes, and are the class most aligned with the corruption's mean image feature.
- E3: sink-absorbed images keep less class evidence than other errors of the *same* class in the same corruption, so removing the hub cannot fix them. This would explain the earlier "de-sinking without fixing".

**Why this test.** It is all offline, from cached zero-shot features and cached Ramen predictions, with no GPU and no new method.
Labels are used only to *describe* (true shares, ranks). The one label-free quantity is the alignment $w_c^\top\mu_d$, and it
needs the domain id.

**Data.** CLIP ViT-B/16, one 1,000-class text head (ImageNet class names with the repo's default template ensemble) shared by all three test sets:

| view | images | domains | classes present |
|---|---|---|---|
| clean ImageNet val (VLM benchmark cache `VLMB_ImageNet`) | 50,000 | 1 | 1,000 |
| ImageNet-C 5K, severity 5 (`ImageNetC5K`) | 75,000 | 15 corruptions × 5,000 | 1,000 |
| ImageNet-R / A / Sketch on the 1,000-class head (`ImageNetVariants`) | 88,389 | R 30,000, A 7,500, Sketch 50,889 | 200 / 200 / 1,000 |

**Seeds.** Zero-shot is seed-independent, so every hubness number is exact, not a seed-0 estimate. Ramen predictions are
cached for seed 0 on every view and for seeds 1–4 on ImageNet-C (a seed sets the stream order). Ramen numbers use seed 0 unless a table says otherwise.

**How the results were produced.** `data.py` loads the caches and `analysis.py` computes every table. This notebook only
calls them (`python make_notebook.py && jupyter nbconvert --execute --inplace 01_imagenet_hubness.ipynb`). The caches are in `new_experiments/results/`.

**What counts as a result.** This is a description, not a method test, so there is no noise floor to clear. The one
"upper bound" (masking the hubs) is compared with Ramen's gain over zero-shot (+5.8 points on ImageNet-C) and the ImageNet-C floor (0.53).

**Sections.** 1 setup · 2 data and sanity · 3 how much hubness, where · 4 which classes become sinks · 5 what is in a sink ·
6 what Ramen does · 7 ImageNet-R/A/Sketch · 8 interpretation · 9 glossary."""))

cells.append(md(r"""## Formulation

**Notation.** Image $i$ in domain $d$ has the L2-normalised zero-shot feature $z_i$ and true label $y_i$. $w_c$ is the normalised text
embedding of class $c \in \{1,\dots,1000\}$. Write $s_{ic} = z_i^\top w_c$ (Ramen's logits are $100\,s_{ic}$; the scale changes no
rank). The zero-shot prediction is $\hat y_i = \arg\max_c s_{ic}$.

**Hubness of a domain.** $N_1(c) = |\{i \in d : \hat y_i = c\}|$ is how often class $c$ is predicted, and $T(c) = |\{i \in d : y_i = c\}|$ is how often it occurs.
- Hubs: $H_d$ = the $k = 10$ classes with the largest $N_1$ (the top 1%).
- Reported: $\operatorname{skew}(N_1)$, the hub share $\sum_{c\in H_d} N_1(c)/|d|$, and the true share of the same classes $\sum_{c\in H_d} T(c)/|d|$.

**Error groups** (zero-shot wrong, $\hat y_i \ne y_i$):
- sink error: $\hat y_i \in H_d,\ y_i \notin H_d$
- other error: $\hat y_i \notin H_d$
- hub-to-hub: $\hat y_i, y_i \in H_d$ (counted, but in neither group)

**Evidence left in an image.** The rank of the true class, $r_i = 1 + |\{c : s_{ic} > s_{iy_i}\}|$. The hub-removed rank $r_i^{\setminus H}$ is the
same rank with the classes of $H_d$ deleted. *Both use $y_i$: description, not a method.*

**Alignment** (label-free, needs the domain id). Let $\mu_d = \frac{1}{|d|}\sum_{i\in d} z_i$ be the domain's mean zero-shot feature and
$\mu_0$ that of clean ImageNet val.
- $a_c = w_c^\top \mu_d$ (alignment with the domain mean)
- $b_c = w_c^\top(\mu_d - \mu_0)$ (alignment with the shift away from clean)
- Reported: the rank of the domain's top hub under $a$ and under $b$. Rank 1 = most aligned; a random class has median rank 500.

**Hub-masking upper bound** (uses the domain id and the whole domain, so it is optimistic). Predict
$\hat y_i^{\setminus H} = \arg\max_{c \notin H_d} s_{ic}$.
- fixed: zero-shot wrong, $\hat y_i^{\setminus H} = y_i$
- broken: zero-shot right with $y_i \in H_d$

**Ramen** (cached, unchanged; notation of the other notebooks). Write each image to queue $\mathcal M_{\hat y_i}$ and retrieve
$\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}} g_j$. Then take one SignSGD step on the LayerNorm affine parameters, $\theta_i = \theta_0 - \eta\,\mathrm{sign}(\hat g_i)$, predict, and reset.
ImageNet-C: $K = 75$, $k = 1$, $\beta = 0$. "Fixed by Ramen" = a zero-shot error that Ramen gets right.

| Symbol | Meaning | Code | Value |
|---|---|---|---|
| $s_{ic}$ | zero-shot cosine | `ImageNetView.cos` | from saved fp16 features |
| $H_d$ | hubs of domain $d$ | `analysis.hubs_of`, `HUB_K` | $k = 10$ |
| $r_i$, $r_i^{\setminus H}$ | rank of the true class, with / without hubs | `true_rank`, `SinkErrors._rank_without_hubs` | — |
| $a_c$, $b_c$ | alignment with mean / shift | `SinkAlignment.row` | $\mu_0$ = clean val mean |
| masking bound | argmax over $c \notin H_d$ | `mask_hubs_gain` | — |"""))

cells.append(code("""import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from IPython.display import display
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.precision', 2)
from data import ImageNetView
from analysis import (HubProfile, SinkAlignment, SinkErrors, RamenOnSinks, mask_hubs_gain, fix_by_rank)
import plots

V = {name: ImageNetView(name) for name in ('ImageNet', 'ImageNetC5K', 'ImageNetVariants')}
clean, inc, var = V['ImageNet'], V['ImageNetC5K'], V['ImageNetVariants']"""))

cells.append(md("""## 2. The data and the sanity check

The analysis uses the argmax of the saved features, so ranks and predictions agree. Those features are fp16, so a few rows with a near-tie
top-2 may differ from the cached NoAdapt prediction. Any other difference would be a bug (see the 2026-11-21 addendum)."""))

cells.append(code("""rows = []
for name, v in V.items():
    for d in v.domains:
        m = v.rows(d); right = int((v.zs_pred[m] == v.label[m]).sum())
        rows.append(dict(view=name, domain=d, images=int(m.sum()), classes_present=len(np.unique(v.label[m])),
                         zs_correct=f'{right:,} of {m.sum():,} ({right / m.sum():.1%})',
                         ramen_s0_correct=f'{int((v.ramen_pred[0][m] == v.label[m]).sum()):,}'))
display(pd.DataFrame(rows))
display(pd.DataFrame([v.sanity() for v in V.values()]))"""))

cells.append(md("""**Sanity passed.** Between 99.4% and 99.8% of rows agree with the cached NoAdapt predictions. Every differing row is an fp16 tie,
with a top-2 gap of at most 0.04 logit units. The Ramen accuracies match the cached runs."""))

cells.append(md("""## 3. How much hubness, and where

For each domain: the 10 most-predicted classes, the share of the domain's images they receive, and how many images truly belong to them."""))

cells.append(code("""prof = pd.concat([HubProfile(clean).table().assign(label='clean val'),
                  HubProfile(inc).table(with_all=False).assign(label=lambda t: t.domain),
                  HubProfile(var).table(with_all=False).assign(label=lambda t: 'IN-' + t.domain)], ignore_index=True)
display(prof[['label', 'images', 'acc', 'skew_N1', 'hub_share_pct', 'hub_true_share_pct', 'never_predicted',
              'top_hub', 'top_hub_pred', 'top_hub_true']])
plots.hub_share(prof);"""))

cells.append(md("""Clean val hubs: the five most-predicted classes, and where their wrong predictions come from. A median text cosine of 0.63 is a random pair of classes."""))

cells.append(code("""se_clean = SinkErrors(clean)
display(se_clean.clean_inflow('imagenet'))
W = clean.W; print('median text cosine of a random class pair:', np.median((W @ W.T)[np.triu_indices(1000, 1)]).round(2))"""))

cells.append(md("""## 4. Which classes become sinks: alignment with the corruption's mean feature

This needs no labels. For each corruption, the classes are ranked by $a_c = w_c^\\top\\mu_d$, and we find where the top hub falls.
`hubs_in_top10_aligned` counts how many of the 10 hubs are among the 10 most aligned classes; at random this would be 0.1."""))

cells.append(code("""align = SinkAlignment(inc, clean_mean=clean.Z.mean(0)).table()
display(align)
plots.alignment(align);"""))

cells.append(md("""## 5. What is in a sink

The errors are split into sink / other / hub-to-hub. The two groups are then compared on how much class evidence is left:
the rank of the true class, and whether it becomes the top once the hubs are removed."""))

cells.append(code("""se = SinkErrors(inc)
sink = se.table()
display(sink)
tot = sink[['wrong', 'sink', 'other', 'hub_to_hub']].sum()
print(f"all corruptions: {tot.sink:,} of {tot.wrong:,} zero-shot errors ({tot.sink / tot.wrong:.1%}) are sink errors")
plots.error_split(sink);"""))

cells.append(code("""plots.rank_dumbbell(sink);"""))

cells.append(md("""**Control: same class, same corruption.** Sink images might simply come from harder classes. So the comparison is repeated within each
(corruption, true class) pair that has both kinds of error. The table gives the median of mean log2 rank (sink) − mean log2 rank (other) over those pairs:
+1 means the true class sits about twice as far down in sink errors."""))

cells.append(code("""display(se.class_matched())"""))

cells.append(md("""**Upper bound for removing the hubs.** Each corruption's 10 hubs are masked, using the domain id and the whole domain."""))

cells.append(code("""mg = mask_hubs_gain(inc, se)
display(mg)
print(f"ImageNet-C pooled: fixed {mg.fixed.sum():,}, broken {mg.broken.sum():,}, net {mg.net.sum():+,} images "
      f"= {100 * mg.net.sum() / mg.images.sum():+.2f} points (Ramen over zero-shot: "
      f"{100 * ((inc.ramen_pred[0] == inc.label).mean() - (inc.zs_pred == inc.label).mean()):+.2f})")
mc = mask_hubs_gain(clean, se_clean); print(f"clean val: net {mc.net.sum():+,} images = {mc.gain_pts.sum():+.2f} points")"""))

cells.append(md("""## 6. What Ramen does to the sinks

Cached Ramen runs. The hubs and error groups are the zero-shot ones defined above."""))

cells.append(code("""rt = RamenOnSinks(inc, se).table()
display(rt[rt.seed == 0][['domain', 'top_hub', 'top_hub_pred_zs', 'top_hub_pred_ramen', 'hub_share_zs_pct', 'hub_share_ramen_pct',
                          'sink', 'sink_fixed', 'sink_fix_pct', 'sink_still_in_hubs', 'other', 'other_fixed', 'other_fix_pct']])
plots.ramen_hub(rt);"""))

cells.append(md("""Over seeds 0–4 (pooled over corruptions), the Ramen fix rate of sink vs other errors:"""))

cells.append(code("""g = rt.groupby('seed')[['sink', 'sink_fixed', 'other', 'other_fixed', 'sink_still_in_hubs']].sum()
g['sink_fix'] = [f'{a:,} of {b:,} ({a / b:.1%})' for a, b in zip(g.sink_fixed, g.sink)]
g['other_fix'] = [f'{a:,} of {b:,} ({a / b:.1%})' for a, b in zip(g.other_fixed, g.other)]
g['sink_left_in_hubs'] = [f'{a:,} ({a / b:.1%})' for a, b in zip(g.sink_still_in_hubs, g.sink)]
display(g[['sink_fix', 'other_fix', 'sink_left_in_hubs']])"""))

cells.append(md("""The raw fix rates mix two things: being in a sink, and how much class evidence is left. Below they are separated by binning on the zero-shot true-class rank (seed 0)."""))

cells.append(code("""fbr = fix_by_rank(inc, se)
display(fbr)
plots.fix_by_rank(fbr);"""))

cells.append(md("""## 7. ImageNet-R / A / Sketch on the 1,000-class head

R and A hold only 200 classes each, so a share of predictions falls on classes absent from the test set (`pred_outside_present_pct`)."""))

cells.append(code("""pv = HubProfile(var).table(with_all=False)
display(pv[['domain', 'images', 'classes_present', 'acc', 'skew_N1', 'hub_share_pct', 'hub_true_share_pct', 'pred_outside_present_pct',
            'top_hub', 'top_hub_pred', 'top_hub_true']])
for d in var.domains:
    print(d); display(HubProfile(var).top_hubs(d, 5))
display(SinkAlignment(var, clean_mean=clean.Z.mean(0)).table())"""))

cells.append(md(r"""## 8. Interpretation

**E1 holds: clean ImageNet has almost no hubness, and its hubs are semantic neighbours.**
- The top-10 classes take 2.3% of predictions against a true share of 1.0%, and the skew of $N_1$ is 0.6.
- The top hubs (infant bed, pencil case, tool kit, hot pot, eastern hog-nosed snake) each absorb 66–95 wrong images.
- Those come from 19–36 neighbouring classes (cradle, purse, hammer, wok, night snake), with median text cosine 0.79–0.83 against 0.63 for a random pair.
- These are fine-grained confusions, not sinks. Masking the hubs *loses* 0.27 points.

**E2 holds for the big sinks: hubness on ImageNet-C is made by the corruption, and the sink is the corruption's own concept.**
- Noise sends 34–40% of predictions to 10 classes. CRT monitor alone takes 1,193 of 5,000 gaussian-noise images: noise looks like TV static.
- Other corruptions each have their own concept-class: contrast → website (1,002), frost → window screen (514), snow → umbrella (358), elastic → velvet fabric (318).
- In 7 of 15 corruptions the top hub is *the* class most aligned with the corruption's mean feature: all three noises, snow, frost, contrast and elastic. In three more it is rank 2–4 (pixelate, defocus, glass blur).
- The sink errors of these corruptions come from 456–806 different true classes.
- They are not semantic confusions. The median text cosine between the true class and the sink is 0.66–0.72, against 0.70–0.77 for the other errors and 0.63 for a random pair.
- Brightness and JPEG have no real sink (top hub 20 and 44 predictions), and there the alignment says nothing (rank 87–100).
- "Website" is the most aligned class for the mean of 7 of 15 corruptions and of R and Sketch. It looks like a generic "degraded / low-information image" direction, but it becomes an actual sink only under contrast.

**E3 holds: a sink is where images go once their class evidence is gone, so it is a symptom.**
- 12,819 of 54,547 ImageNet-C zero-shot errors (23.5%) are sink errors.
- Their true class sits at median rank 68–100 under noise, contrast and elastic, against 16–23 for the other errors in the same corruption.
- The class-matched control keeps the gap. Within the same class and corruption, sink errors rank about 3× further down under noise (median log2 difference 1.6–1.8; sink worse in 75–79% of pairs) and about 4× under frost (2.0). Brightness shows no gap (0.0).
- With the hubs removed, the next guess is right for only 3–5% of noise sink errors.
- The masking upper bound is therefore small even with the domain id: +1.1 to +1.4 points on noise/contrast, slightly negative on brightness and JPEG, +0.50 pooled (373 net images of 75,000). Ramen gains +5.8.
- This is the mechanism behind the 2026-11-21 result: CSLS and inverted softmax empty the hubs, but the freed images have no right answer near the top to fall back on.

**Ramen empties some sinks, and it is not worse on sink images once evidence is matched.**
- Ramen nearly removes the noise and contrast sinks: CRT monitor 1,193 → 38 on gaussian noise, website 1,002 → 25.
- The frost (window screen 514 → 174), glass-blur (feather boa 146 → 71), fog (gas mask 122 → 69) and snow sinks survive in part.
- Pooled, Ramen fixes 11.3% of sink errors vs 13.8% of other errors, identically over seeds 0–4 (11.1–11.4% vs 13.6–13.9%).
- At the same zero-shot true rank, Ramen fixes sink errors *more* often than other errors: 36.7% vs 27.0% at rank 2–5, 16.4% vs 11.1% at rank 6–20.
- So the lower raw rate is entirely because sink images keep less evidence. Ramen is not stuck on sinks.

**ImageNet-R / A / Sketch.**
- R and A have no sinks (top classes are predicted about as often as they occur). Their problem is the label space: 32% (R) and 54% (A) of predictions go to classes that are not in the test set.
- Sketch has mild line-drawing hubs (spiral or coil 447 predicted vs 51 true; knot, nematode), not aligned with the domain mean (rank 78).
- This fits the earlier finding that only a label-space or marginal fix (the oracle prior) helps there.

**What this rules out, and what it does not.**
- Ruled out on ImageNet: hubness correction as an *accuracy* lever. Even the optimistic, domain-aware masking bound is +0.50 pooled, at the 0.53 floor, against +5.8 for Ramen.
- Not shown:
  - whether the sink images' class evidence is gone from the *feature* (information destroyed by severity 5) or only from the *head*. A probe with the clean-image counterparts would tell.
  - whether a label-free sink detector (alignment with a running cluster mean) could be used as a gate: "don't trust predictions into the corruption's concept-class". The alignment is label-free but needs the domain id, which a mixed stream does not give.
- Next decision: drop hubness as a direction on ImageNet. If anything, sink membership is a cheap per-image *difficulty* signal: these images have a true class at median rank around 90.
- Ramen's gains on them are already at least as large as on matched other errors."""))

cells.append(md("""## 9. Glossary

| term | meaning |
|---|---|
| hub / hubs $H_d$ | the 10 classes (top 1% of 1,000) most often predicted by zero-shot CLIP in a domain |
| sink | a hub that absorbs many wrong predictions from unrelated classes (large $N_1$, small true count) |
| $N_1(c)$ | number of images predicted as class $c$ (k-occurrence with $k = 1$ in the hubness literature) |
| skew of $N_1$ | standard hubness statistic; 0 for a symmetric spread of predictions, large when a few classes take many |
| sink error / other error | zero-shot error predicted into / outside the domain's hubs (true class not a hub for sink errors) |
| rank of the true class | 1 + number of classes scored above the true class by zero-shot cosine; 1 = correct |
| alignment $w_c^\\top\\mu_d$ | cosine-like score of a class text embedding with the domain's mean image feature; label-free |
| masking bound | accuracy change if the domain's hubs were removed from the head (uses domain id; optimistic) |
| fixed (by Ramen) | zero-shot wrong, Ramen right |
| class-matched control | sink vs other errors compared within the same (corruption, true class) pair |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4; 0.53 on ImageNet-C |
| VLMB | prefix of the VLM-benchmark caches (2026-11-27), here the clean ImageNet val run |"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, '01_imagenet_hubness.ipynb')
print('wrote 01_imagenet_hubness.ipynb')
