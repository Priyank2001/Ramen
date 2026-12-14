"""Write 01_error_admission.ipynb (then: jupyter nbconvert --to notebook --execute --inplace 01_error_admission.ipynb).
Only datasets whose five arms are all cached are included."""
import os

import nbformat as nbf

from notebook_text import GLOSSARY, HEADER, INTERPRETATION, MATH, SEC2, SEC3, SEC4, SEC5

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md(HEADER), md(MATH), md('## 1. Setup'),
    code("""import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import pandas as pd
from IPython.display import display
from ea_analysis import all_summaries
from ea_plots import fixed_broken, gain_vs_floor, purity_over_stream
pd.set_option('display.width', 250); pd.set_option('display.precision', 3)
T = all_summaries()
print('datasets with all arms cached:', list(T))"""),
    md(SEC2),
    code("""rows = []
for ds, t in T.items():
    n = len(t.y); w = int((t.zs != t.y).sum())
    st = t.cache_over_stream('wrong_only'); on = st.loc[st.n_warm > 0, 'images']
    warm = int(t.runs['wrong_only'][1]['warm'].sum())
    rows.append({'dataset': ds, 'images': f'{n:,}', 'domains': t.df0.domain_idx.nunique(), 'classes present': len(np.unique(t.y)),
                 'zero-shot wrong': f'{w:,} of {n:,} ({w / n:.1%})',
                 'gate first on at image': f'{on.iloc[0] - 100:,}' if len(on) else 'never',
                 'warm images': f'{warm:,} of {n:,} ({warm / n:.1%})'})
pd.DataFrame(rows).set_index('dataset')"""),
    md(SEC3),
    code("""for log in ('logs/smoke_gpu0.log', 'logs/smoke_gpu1.log'):
    for line in open(log).read().splitlines():
        if '==' in line:
            print(line)
for log in ('logs/full_gpu0.log', 'logs/full_gpu1.log'):
    for line in open(log).read().splitlines():
        if 'peak GPU' in line:
            print(line)"""),
    md(SEC4),
    code("""for ds, t in T.items():
    s = t.summary()
    s['correct'] = [f'{c:,} of {n:,}' for c, n in zip(s.correct, s.n)]
    s['skipped'] = [f'{k:,} ({k / n:.1%})' for k, n in zip(s.skipped, s.n)]
    print(f'{ds} (noise floor {t.floor})')
    display(s[['oracle', 'correct', 'acc', 'vs_ramen32', 'vs_ramen32_img', 'vs_control', 'fixed_vs_zs', 'broken_vs_zs',
               'same_as_ramen32', 'skipped', 'final_purity']])"""),
    md('Pre-registered verdicts (P1: `wrong_only`, P2: `wrong_only_self`):'),
    code("""pd.concat({ds: t.verdicts() for ds, t in T.items()})"""),
    code("""gain_vs_floor(T);"""),
    code("""fixed_broken(T);"""),
    md(SEC5),
    code("""purity_over_stream(T);"""),
    code("""for ds, t in T.items():
    print(ds); display(t.voronoi().round(2))"""),
    md(INTERPRETATION), md(GLOSSARY),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}),
          os.path.join(HERE, '01_error_admission.ipynb'))
print('wrote 01_error_admission.ipynb')
