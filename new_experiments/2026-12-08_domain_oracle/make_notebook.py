"""
Write 01_domain_oracle_imagenetc.ipynb (not executed). Markdown text lives in notebook_text.py.

    ~/anaconda3/envs/tta/bin/python make_notebook.py
    PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES= ~/anaconda3/envs/tta/bin/jupyter nbconvert \
        --to notebook --execute --inplace 01_domain_oracle_imagenetc.ipynb
"""
import nbformat as nbf

from notebook_text import GLOSSARY, HEADER, INTERPRETATION, MATH

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(HEADER),
    md(MATH),
    md('## 1. Setup'),
    code("""import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''   # reads cached results only
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
from IPython.display import display
import do_plots
from do_analysis import OracleReport, fmt
pd.set_option('display.width', 220)
%matplotlib inline
r = OracleReport('ImageNetC5K', seed=0)
print('runs found:', r.runs)"""),

    md('## 2. The data the code ran on'),
    code("""zs, base = r.res['NoAdapt'], r.res['Ramen']
n = len(base)
by = pd.DataFrame({'images': base.groupby('domain', observed=True).size(),
                   'zero-shot right': zs.groupby('domain', observed=True).correct.sum(),
                   'Ramen right': base.groupby('domain', observed=True).correct.sum()})
print(f'{n:,} images, {base.label.nunique():,} classes, {len(by)} corruptions; '
      f'zero-shot right {fmt(zs.correct.sum(), n)}, Ramen right {fmt(base.correct.sum(), n)}')
print(f"domain-averaged: NoAdapt {r.acc('NoAdapt'):.2f}%, Ramen {r.acc('Ramen'):.2f}% "
      f"(October cache on the other server: 27.29 / 33.08)")
display(by)"""),

    md('## 3. Sanity checks\n\n1. `dom_off` (oracle code, mask off) must equal Ramen on every image. 2. Every '
       'entry a `dom_*` run uses must have the query\'s true corruption (checked on the logged top-8 support of '
       'every image). 3. The size-matched control must keep about as many queues as `dom_weight`.'),
    code("""ok = r.e.same_predictions('Ramen', 'dom_off') if 'dom_off' in r.runs else print('dom_off not run yet')
import numpy as np
true_dom = base.domain_idx.to_numpy()
for name in ['dom_retrieve', 'rand_retrieve', 'dom_weight', 'size_weight', 'rand_weight']:
    if name not in r.runs:
        continue
    ids, w = r.e.support(name)
    q = np.repeat(np.arange(len(ids)), ids.shape[1]).reshape(ids.shape)
    used = (ids >= 0) & (w > 0)
    log = r.e.domain_log(name)
    print(f'{name:14s} used entries with the true corruption: {fmt((true_dom[ids[used]] == true_dom[q[used]]).sum(), used.sum())}; '
          f'queues used {log.n_used.mean():.1f} of {log.n_nonempty.mean():.1f} non-empty; '
          f'images with no support {fmt((log.n_used == 0).sum(), len(log))}')
for name in ['dom_weight', 'size_weight']:
    if name in r.runs:
        print(f'{name}: kept share of non-empty queues {r.e.kept_share(name):.4f}'
              + (' (= keep_prob q used by size_weight)' if name == 'dom_weight' else ''))"""),

    md('## 4. Results'),
    code("""t = r.main_table()
display(t.round(2))
display(r.tests())"""),
    code("""fig = do_plots.gain_vs_floor(r, title='True-corruption oracles vs Ramen and their controls (seed 0)')"""),
    code("""fig = do_plots.per_domain_gain(r, title='Gain over Ramen per corruption')
display(r.per_domain().round(2))"""),
    code("""for name in ['dom_retrieve', 'dom_weight', 'rand_retrieve', 'size_weight']:
    if name in r.runs:
        f, b = r.flips_vs_ramen(name)
        print(f'{name:14s} vs Ramen: fixed {f:,}, broken {b:,}, net {f - b:+,} images')"""),

    md('## 5. Mechanism: how domain-mixed is Ramen\'s support already?\n\nThe memory is the same in every run '
       '(writing does not depend on adaptation), so the logged nearest entry per queue is exactly Ramen\'s choice.'),
    code("""mean_share, by_dom = r.nearest_domain()
print(f"Ramen: mean share of a query's non-empty queues whose nearest entry has the query's corruption = {mean_share:.1%} "
      f"(chance 1/15 = {1/15:.1%})")
fig = do_plots.nearest_share(by_dom, 1 / 15)"""),

    md(INTERPRETATION),
    md(GLOSSARY),
]

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '01_domain_oracle_imagenetc.ipynb')
print('wrote 01_domain_oracle_imagenetc.ipynb')
