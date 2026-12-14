"""
Write 01_text_weighting_offline.ipynb (not executed). Markdown text lives in notebook_text.py; it reads tables/ only.

    ~/anaconda3/envs/tta/bin/python make_notebook.py
    ~/anaconda3/envs/tta/bin/jupyter nbconvert --to notebook --execute --inplace 01_text_weighting_offline.ipynb
"""
import nbformat as nbf

from notebook_text import GLOSSARY, HEADER, INTERPRETATION, MATH

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(HEADER),
    md(MATH),
    md('## 1. Setup'),
    code("""import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import tw_plots
from tw_configs import DATASETS, HELD_OUT, LABEL, TUNE
from tw_queue_mass import versus_zs_prob_curve
pd.set_option('display.width', 200)
%matplotlib inline

def fmt(n, N):
    return f'{int(n):,} of {int(N):,} ({n / N:.1%})'

qm = {ds: pd.read_csv(f'tables/{ds}_queue_mass.csv') for ds in DATASETS}
au = {ds: pd.read_csv(f'tables/{ds}_auroc.csv') for ds in DATASETS}
verdicts = json.load(open('tables/verdicts.json'))"""),

    md('## 2. The data the code ran on\n\nZero-shot (NoAdapt) outputs, seed-0 stream order. Zero-shot-wrong images '
       'are the denominator of $M_{\\text{true}}$; the correct / wrong split is the label of the AUROC screens.'),
    code("""rows = []
for ds in DATASETS:
    s = json.load(open(f'tables/{ds}_sanity.json'))
    a = au[ds]
    n, ok = int(s['rows']), int(s['zero-shot correct'])
    rows.append({'dataset': LABEL[ds], 'images': f'{n:,}', 'classes': int(s['classes']),
                 'domains': len(a) - 1, 'zero-shot right': fmt(ok, n), 'zero-shot wrong': fmt(n - ok, n),
                 'role': 'tune' if ds == TUNE else 'held out' if ds in HELD_OUT else 'descriptive'})
display(pd.DataFrame(rows))"""),

    md('## 3. Sanity check\n\nThe cached probabilities, re-aligned to the Ramen stream order, must give the cached '
       'NoAdapt prediction on every image. A wrong alignment would mix up labels and weights.'),
    code("""for ds in DATASETS:
    s = json.load(open(f'tables/{ds}_sanity.json'))
    n = int(s['rows'])
    print(f"{LABEL[ds]:22s} argmax == cached prediction on {fmt(round(s['argmax == cached pred'] * n), n)}")"""),

    md('## 4. Results\n\n### 4a. Idea 1: pre-registered G1 (soft semantic) and G1b (`zs_prob` T=3 × soft semantic)\n\n'
       '$\\tau_s^*$ is the grid value whose median $N_{\\text{eff}}$ is nearest `zs_prob` $T=3$ on ImageNet-C, frozen '
       'for the held-out sets. Pass needs ratio_wrong ≥ 1.2 and rel_drop_right ≤ 0.05 on all three datasets.'),
    code("""for key in ['G1_sem_soft', 'G1b_zs_prob_x_sem_soft']:
    v = verdicts[key]
    t = pd.DataFrame({ds: v[ds] for ds in [TUNE] + HELD_OUT}).T
    t = t[['variant', 'ref_median_n_eff', 'variant_median_n_eff', 'ref_M_true_wrong', 'variant_M_true_wrong',
           'ratio_wrong', 'rel_drop_right', 'pass']]
    print(f"{key}: {'PASS' if v['pass_all'] else 'FAIL'}")
    display(t.rename(index=LABEL))
print('G1 interpolated at exactly the T=3 N_eff on ImageNet-C:', verdicts['G1_sem_soft'][TUNE]['interp_at_ref_n_eff'],
      '  vs T=3:', round(verdicts['G1_sem_soft'][TUNE]['ref_M_true_wrong'], 5))"""),
    code("""fig = tw_plots.frontier_grid([TUNE] + HELD_OUT,
    suptitle='No text-weighted family puts more weight on the true-class queue than zs_prob at equal concentration')"""),

    md('### 4b. Idea 3: pre-registered G3 (text margin vs entropy as a reliability ranking)'),
    code("""print('G3:', 'PASS' if verdicts['G3']['pass'] else 'FAIL', verdicts['G3'])
pooled = pd.DataFrame({LABEL[ds]: au[ds].iloc[0] for ds in DATASETS}).T
pooled['zero-shot right'] = [fmt(r.n_correct, r.n) for r in pooled.itertuples()]
display(pooled[['zero-shot right', 'neg_entropy', 'max_prob', 'text_margin', 'margin_minus_entropy']].astype(
    {'neg_entropy': float, 'max_prob': float, 'text_margin': float, 'margin_minus_entropy': float}).round(4))"""),
    code("""fig = tw_plots.auroc_by_domain(TUNE, title='ImageNet-C: the text margin ranks entries worse than entropy on 14 of 15 corruptions')"""),
    md('How many zero-shot-wrong images are among the entries each score trusts most (ImageNet-C):'),
    code("""ret = pd.read_csv(f'tables/{TUNE}_retention.csv')
display(pd.DataFrame({'kept (most reliable)': [f'{q:.0%} = {n:,} images' for q, n in zip(ret.keep, ret.n_keep)],
                      **{k: [fmt(w, n) for w, n in zip(ret[f'{k}_wrong'], ret.n_keep)]
                         for k in ['neg_entropy', 'max_prob', 'text_margin']}}))
print('Spearman(text margin, -H) =', round(ret.spearman_margin_vs_negH.iloc[0], 3))"""),

    md('### 4c. Descriptive (added after the pre-registered result): every semantic grid point vs the `zs_prob` curve '
       'at exactly its own $N_{\\text{eff}}$\n\nratio > 1 would mean more weight on the true-class queue than '
       '`zs_prob` at the same concentration. NaN: outside the range of the $T$ sweep.'),
    code("""vs = pd.concat([versus_zs_prob_curve(qm[ds]).assign(dataset=LABEL[ds]) for ds in DATASETS])
best = vs.dropna(subset=['ratio_M_true_wrong']).groupby(['dataset', 'family']).ratio_M_true_wrong.max().unstack()
print('Largest ratio M_true_wrong(variant) / M_true_wrong(zs_prob curve) over the tau grid:')
display(best.round(3))
fig = tw_plots.frontier_grid(['DomainNet', 'CIFAR100C', 'EuroSAT'],
    suptitle='Same picture on DomainNet, CIFAR-100-C and EuroSAT')"""),

    md('## 5. Mechanism: where does each weighting rank the true class?\n\nThe ranking of classes does not '
       'depend on the temperature, so this isolates *what* each family ranks by from *how much* it concentrates. '
       'Zero-shot-wrong images only. `zs_prob` never ranks the true class first on a wrong image (its top class is '
       'the wrong prediction); EuroSAT has 10 classes, so top-10 is trivially 100% there.'),
    code("""rows = []
for ds in DATASETS:
    t = qm[ds].set_index('name')
    n = int(t.loc['uniform', 'n_wrong'])
    for name, label in [('zs_prob_T3', 'zero-shot probs p_i'), ('sem_soft_tau10', 'soft text neighbourhood'),
                        ('sem_hard_tau10', 'hard text neighbourhood')]:
        rows.append({'dataset': LABEL[ds], 'ranking by': label,
                     'true class ranked 1st': fmt(round(t.loc[name, 'top1_wrong'] * n), n),
                     'true class in top 10': fmt(round(t.loc[name, 'top10_wrong'] * n), n)})
display(pd.DataFrame(rows))"""),
    code("""t = qm[TUNE]
fig, ax = plt.subplots(figsize=(6.4, 4))
for fam in ['zs_prob', 'sem_soft', 'sem_hard']:
    g = t[t.family == fam].sort_values('median_n_eff')
    ax.plot(g.median_n_eff, g.M_own_wrong, marker='o', ms=4, color=tw_plots.COLOR[fam], label=tw_plots.NAME[fam])
ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(alpha=0.3, which='both')
ax.set_xlabel('median effective number of class queues (log)')
ax.set_ylabel('mean share on the (wrong) predicted queue\\n(zero-shot-wrong images, log)')
ax.set_title('ImageNet-C: hard semantic weighting piles weight on the wrong own queue')
ax.legend(fontsize=8); fig.tight_layout()"""),

    md(INTERPRETATION),
    md(GLOSSARY),
]

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '01_text_weighting_offline.ipynb')
print('wrote 01_text_weighting_offline.ipynb')
