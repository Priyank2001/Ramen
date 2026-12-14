"""
Writes 01_sink_anatomy.ipynb (markdown from notebook_text.py and interpretation.md, code cells below). Then:

    python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace 01_sink_anatomy.ipynb
"""
import os

import nbformat as nbf

from notebook_text import FORMULATION, GLOSSARY, HEADER

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def interpretation():
    path = os.path.join(HERE, 'interpretation.md')
    return open(path).read() if os.path.exists(path) else '## 8. Interpretation\n\n(to be written after the results)'


cells = [md(HEADER), md(FORMULATION), code("""import warnings; warnings.filterwarnings('ignore')
import os, numpy as np, pandas as pd
from IPython.display import display
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.precision', 2)
from pairs import OUT
from analysis import Anatomy, image_stats_by_group, map_specificity, corruption_alignment_screen, artifact_screen, GROUPS
from figure_titles import T
import plots
a = Anatomy()""")]

cells += [md("""## 2. Data, groups and sanity

Group sizes per corruption (from the layer-12 zero-shot prediction of these features). The sanity checks were printed by `extract.py`
(`logs/extract_*.log`): manual forward vs `model.visual`, drop-0 == zero-shot, layer-12 argmax vs the cached NoAdapt predictions."""),
          code("""t = a.group_counts(); t.loc['all'] = t.sum(); display(t)
zs, zc = (a.pred == a.y), (a.pred_clean == a.yc)
print(f'ImageNet-C zero-shot correct: {zs.sum():,} of {len(zs):,} ({zs.mean():.2%}); clean val: {zc.sum():,} of {len(zc):,} ({zc.mean():.2%})')
pc = a.pred_clean[a.pair] == a.y
u = np.unique(a.pair); print(f'clean partners of the 5,000 ImageNet-C images: {(a.pred_clean[u] == a.yc[u]).sum():,} of {len(u):,} correct')
for g in ['sink', 'other', 'correct']:
    m = a.group == g; print(f'  {g:8s}: clean partner correct for {pc[m].sum():,} of {m.sum():,} ({pc[m].mean():.1%})')
for f in ['extract_inc.log', 'extract_clean.log']:
    print(f, '|', ' | '.join(l.strip() for l in open(os.path.join('logs', f)) if l.startswith(('batch 0', 'layer-12'))))""")]

cells += [md("""## 3. What falls into which sink

For the five largest sinks: the top-3 hubs, how many sink errors each absorbs, from how many true classes, whether the clean partner was right,
and the largest source classes."""),
          code("""display(pd.concat([a.sink_sources(d) for d in ['gaussian_noise', 'contrast', 'frost', 'snow', 'elastic_transform']], ignore_index=True))"""),
          md("""**Low-level statistics of the clean partner** (224 × 224 centre crop). AUROC = how well the statistic separates sink errors from other errors
of the same corruption (0.5 = not at all; < 0.5 = sink images have *lower* values)."""),
          code("""stats = pd.read_csv(os.path.join(OUT, 'clean_pair_stats.csv'))
ist = image_stats_by_group(a, stats)
display(ist[['domain', 'sink', 'other'] + [c for c in ist.columns if c.endswith('auroc')]])"""),
          md("""**Gallery.** Six sink errors (largest sinks) and, for contrast, two correct images. Columns: the clean image, its true-class relevance map,
the corrupted image, the corrupted image's predicted-class map and its true-class map."""),
          code("""rng = np.random.default_rng(0)
pick = lambda d, g, n: list(rng.choice(np.flatnonzero((a.domain == d) & (a.group == g)), n, replace=False))
idx = pick('gaussian_noise', 'sink', 2) + pick('contrast', 'sink', 2) + pick('frost', 'sink', 2) + pick('snow', 'sink', 1) + pick('elastic_transform', 'sink', 1)
plots.gallery(a, idx, T['gallery']);""")]

cells += [md("""## 4. Layers: where is the true class lost?

**Logit lens (CLS token).** Solid: corrupted images, by group. Dashed: the same images' clean partners."""),
          code("""lens = a.logit_lens('cls')
display(lens[lens.layer.isin([4, 6, 8, 9, 10, 11, 12])].pivot(index='layer', columns='group', values='median_true_rank'))
plots.by_layer(lens, 'median_true_rank', T['lens_rank'], 'median rank of the true class (of 1,000)', log=True,
               clean_col='clean_partner_median_true_rank');"""),
          code("""plots.by_layer(lens, 'top1_pct', T['lens_top1'], 'logit-lens top-1 (%)', clean_col='clean_partner_top1_pct');
display(a.best_layer_rank('cls'))"""),
          code("""plots.by_layer(lens, 'median_final_pred_rank', T['lens_sink'], 'median rank of the final (layer-12) prediction', log=True);"""),
          md("""**Same with the mean patch token** instead of CLS (read out through the same head)."""),
          code("""lens_p = a.logit_lens('patch_mean')
display(lens_p[lens_p.layer.isin([6, 8, 10, 11, 12])].pivot(index='layer', columns='group', values='top1_pct'))"""),
          md("""**Divergence from the clean partner**: cosine of the logit-lens features of the same photo, clean vs corrupted. The raw cosine is
near 1 at every layer before 12 because early read-outs share one large common direction; the *centred* cosine (each layer's mean clean feature
subtracted first) is the informative one."""),
          code("""div = a.divergence('cls')
display(div.pivot(index='layer', columns='group', values=['median_cos', 'median_centred_cos']))
plots.by_layer(div.assign(images=div.group.map(pd.Series(a.group).value_counts())), 'median_centred_cos', T['divergence'],
               'median centred cos(corrupted, clean partner)');"""),
          md("""**Linear probes fitted on clean images** (*uses clean-train labels: information content, not a method*). Hub-removed zero-shot top-1 of sink
errors was 3–5% under noise / contrast / elastic, 3–15% overall (hubness notebook)."""),
          code("""pr = a.probes('cls')
display(pr)
plots.by_layer(pr.melt(id_vars='layer', value_vars=[f'{g}_top1_pct' for g in GROUPS], var_name='group', value_name='top1')
               .assign(group=lambda t: t.group.str.replace('_top1_pct', ''), images=lambda t: t.group.str.replace('_top1_pct', '').map(pd.Series(a.group).value_counts())),
               'top1', T['probe'], 'clean-trained probe top-1 on corrupted images (%)',
               ref=(pr.clean_pairs_top1_pct.iloc[-1], f'layer-12 probe on the 5,000 clean partners: {pr.clean_pairs_top1_pct.iloc[-1]:.1f}%'));"""),
          code("""sink = a.group == 'sink'
p12 = a.probe12_pred
tab = pd.DataFrame([dict(domain=d, sink=int((m := sink & (a.domain == d)).sum()), probe12_right=int((p12[m] == a.y[m]).sum()),
                         probe12_still_in_hubs=int(np.isin(p12[m], a.hubs[d]).sum())) for d in a.domains])
tab['probe12_right_pct'] = 100 * tab.probe12_right / tab.sink; display(tab)""")]

cells += [md("""## 5. Retrieval keys by layer

Ramen retrieves cache entries by distance between layer-12 features. Which layer's features put same-class images next to each other?
ImageNet-C holds every photo 15 times (once per corruption), so a neighbour can be *the same photo* under another corruption. That is a benchmark
artefact, not class similarity: the main numbers exclude those neighbours, and `same_photo_neighbours_pct` shows how many there were."""),
          code("""kq = a.key_quality('cls')
display(kq)
plots.key_quality(kq, T['keys']);"""),
          md("""Same with the mean patch token (post-hoc: not one of the pre-registered layers)."""),
          code("""kqp = a.key_quality('patch_mean')
display(kqp[['layer', 'same_class_pct', 'same_class_incl_same_photo_pct', 'same_photo_neighbours_pct', 'same_corruption_pct', 'clean_same_class_pct']])""")]

cells += [md("""## 6. Heatmaps

First, a check on the method itself: are the maps class-specific? If the predicted-class and true-class maps of the same image look alike,
the maps show *where the image is salient*, not *where each class's evidence is*, and M5 / M6 should be read that way."""),
          code("""display(map_specificity(a))"""),
          md("""**Why the maps look alike: high-norm "artifact" tokens** (post-hoc, after seeing the gallery; `artifact_tokens.py`, random 2,000 corrupted +
2,000 clean images). ViTs store global information in a few background patch tokens with very large norm (Darcet et al. 2023, *Vision Transformers
Need Registers*). Outlier = patch token with norm > 3× the image's median patch-token norm at that layer."""),
          code("""art = pd.read_csv(os.path.join(OUT, 'artifact_tokens.csv'))
display(art[art.layer.isin([5, 6, 8, 10, 12])].round(2))
display(artifact_screen(a))"""),
          md("""Concentration of the predicted-class map vs the true-class map, and how much of each lies on the object (top 20% of the clean image's true-class map)."""),
          code("""hm = a.heatmaps()
display(hm[hm.domain.isin(['gaussian_noise', 'contrast', 'frost', 'snow', 'elastic_transform', 'brightness', 'all', 'clean pairs'])])"""),
          code("""s = hm[hm.group == 'sink'].set_index('domain').loc[a.domains]
c = hm[hm.group == 'correct'].set_index('domain').loc[a.domains]
t = pd.DataFrame(dict(domain=a.domains, correct_true=c.conc_true_map.values, sink_pred=s.conc_pred_map.values))
plots.dumbbell(t, 'correct_true', 'sink_pred', 'correct images: true-class map', 'sink errors: sink-class map',
               T['concentration'], 'share of relevance in the top 10% of patches (uniform = 0.10)', ref=(0.10, 'uniform'));"""),
          code("""t = pd.DataFrame(dict(domain=a.domains, sink_true=s.overlap_true_map_with_clean_object.values, sink_pred=s.overlap_pred_map_with_clean_object.values))
plots.dumbbell(t, 'sink_true', 'sink_pred', 'sink errors: true-class map', 'sink errors: sink-class map',
               T['overlap'], 'share of the map on the object (top 20% of the clean true-class map; uniform = 0.20)', ref=(0.20, 'uniform'));""")]

cells += [md("""## 7. Patch dropping (label-free)

Remove the 20% of patches most relevant to the zero-shot prediction, re-encode, re-classify. Control: 20% random patches."""),
          code("""pd_t = a.patch_drop()
display(pd_t)
plots.patch_drop(pd_t[pd_t.domain.isin(a.domains + ['all (pooled)', 'clean val'])], T['patch_drop']);
display(a.sink_after_drop())""")]

cells += [md("""## 7b. Post-hoc screen: a label-free reliability signal

Not pre-registered (suggested by the divergence results). Signal: how close an image's feature is to the mean feature of its corruption at layer $l$.
AUROC for flagging zero-shot errors, per corruption and averaged; the middle column is computed within deciles of zero-shot confidence, i.e.
what the signal adds to the confidence Ramen already has (0.5 = nothing). The corruption id is given (an oracle in a mixed stream)."""),
          code("""display(corruption_alignment_screen(a))""")]

cells += [md(interpretation()), md(GLOSSARY)]

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, os.path.join(HERE, '01_sink_anatomy.ipynb'))
print('wrote 01_sink_anatomy.ipynb')
