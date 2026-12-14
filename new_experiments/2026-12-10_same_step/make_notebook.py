"""Write 01_same_step.ipynb from README sections + live tables (then execute with jupyter nbconvert)."""
import os

import nbformat as nbf

from notebook_text import GLOSSARY, HEADER, INTERPRETATION, MATH, SEC2, SEC3, SEC4, SEC5, SEC6, SEC6B

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(HEADER), md(MATH), md('## 1. Setup'),
    code("""import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd
from IPython.display import display
from ss_analysis import ArmAnalysis
from ss_analysis import FLOORS
from ss_plots import plot_accuracy, plot_partner_split, plot_share
from ss_posthoc import continuous_share, partner_domain_split, partner_rows
pd.set_option('display.width', 220); pd.set_option('display.precision', 3)
A = {ds: ArmAnalysis(ds).compute() for ds in ('ImageNetC5K', 'DomainNet', 'EuroSAT')}"""),
    md(SEC2),
    code("""rows = []
for ds, a in A.items():
    f = a.frame; n = len(f); w = int((f.zs_pred != f.label).sum())
    rows.append({'dataset': ds, 'images': f'{n:,}', 'domains': f.domain.nunique(), 'classes': int(f.label.max() + 1),
                 'zero-shot wrong (W)': f'{w:,} of {n:,} ({w / n:.1%})'})
pd.DataFrame(rows).set_index('dataset')"""),
    md(SEC3),
    code("""for log in ('logs/full_gpu0.log', 'logs/full_gpu1.log'):
    for line in open(log).read().splitlines():
        if 'arm ramen' in line or 'peak GPU' in line:
            print(line)"""),
    md(SEC4),
    code("""S = {ds: a.summary() for ds, a in A.items()}
plot_share(S);"""),
    md('Pre-registered verdicts (README):'),
    code("""pd.DataFrame({ds: {k: f'{v[0]:.3f} → {v[1]}' for k, v in a.verdicts().items()} for ds, a in A.items()})"""),
    md(SEC5),
    code("""plot_accuracy(S, FLOORS);"""),
    code("""for ds, s in S.items():
    print(ds); display(s)"""),
    md(SEC6),
    code("""pd.concat({ds: continuous_share(a.frame) for ds, a in A.items()}, axis=1)"""),
    md(SEC6B),
    code("""import numpy as np
def matched_split(f):
    f = f.reset_index(drop=True)
    d = f.domain_idx.to_numpy(); same = d == d[partner_rows(len(f))]; w = (f.zs_pred != f.label).to_numpy()
    rows = []
    for lab, m in (('same domain', same), ('other domain', ~same)):
        sel = f[w & m]; pr = sel.ramen_pi_Q2.median(); ps = sel.shuffled_pi_Q2.median()
        acc = lambda c: 100 * (f[c] == f.label)[m].mean()
        rows.append({'partner': lab, 'images in W': len(sel), 'of W (%)': 100 * len(sel) / w.sum(),
                     'median π Ramen (same images)': pr, 'median π shuffled': ps, 'share s': (ps - .5) / (pr - .5),
                     'accuracy shuffled − Ramen (all images of group)': acc('shuffled_pred') - acc('ramen_pred')})
    return pd.DataFrame(rows).set_index('partner')
SPLIT = {ds: matched_split(A[ds].frame) for ds in ('ImageNetC5K', 'DomainNet')}
for ds, t in SPLIT.items():
    print(ds); display(t)
plot_partner_split(SPLIT);"""),
    md(INTERPRETATION), md(GLOSSARY),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}),
          os.path.join(HERE, '01_same_step.ipynb'))
print('wrote 01_same_step.ipynb')
