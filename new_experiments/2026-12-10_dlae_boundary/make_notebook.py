"""Write 01_dlae_boundary.ipynb (then execute it with jupyter nbconvert --execute --inplace).

    python make_notebook.py
"""
import os

import nbformat as nbf

import notebook_text as T

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(T.HEADER), md(T.MATH),
    md('## 1. Setup'),
    code("""import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd
from IPython.display import display
from bd_data import DATASETS, CachedLogits
from bd_analysis import (load_main, load_sweep, data_table, sanity_table, verdict_table, error_table, margin_auroc,
                         transition_table, outcome_table, outcome_counts, who_right_table, prior_table, kappa_table,
                         pairs_table, domain_table, sweep_table, e1_table)
import bd_plots as P
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20); pd.set_option('display.max_colwidth', 60)
pd.set_option('display.precision', 2)
frames = load_main()
sweep = load_sweep()
print({DATASETS[d]['label']: f'{len(f):,} images' for d, f in frames.items()})"""),
    md(T.SEC2), code('data_table(frames)'),
    md(T.SEC3), code('sanity_table(frames)'),
    md(T.SEC4),
    code("""verdicts, summary = verdict_table(frames)
for k, v in summary.items():
    print(f'{k}: {v}')
verdicts"""),
    md(T.SEC4B), code('error_table(frames)'), code('P.plot_error_rates(frames);'),
    md(T.SEC4C), code('margin_auroc(frames)'),
    md(T.SEC4D), code('transition_table(frames)'),
    md(T.SEC4E), code('outcome_table(frames)'), code('P.plot_outcomes(outcome_counts(frames));'),
    md(T.SEC5), code('prior_table(frames)'),
    md(T.SEC5B), code('who_right_table(frames)'),
    md(T.SEC5C), code('kappa_table(frames)'),
    md(T.SEC5D),
    code("""for ds, df in frames.items():
    print(DATASETS[ds]['label'])
    display(pairs_table(df, CachedLogits(ds).class_names()))"""),
    md(T.SEC5E),
    code("""for ds, df in frames.items():
    if df.domain.nunique() > 1:
        print(DATASETS[ds]['label']); display(domain_table(df))"""),
    code('P.plot_stream(frames);'),
    md(T.SEC6), code('sweep_table(sweep)'), code('P.plot_sweep(sweep);'),
    md(T.SEC7), code('e1_table(frames)'), code('P.plot_e1(frames);'),
    md(T.INTERP), md(T.GLOSSARY),
]

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
path = os.path.join(HERE, '01_dlae_boundary.ipynb')
nbf.write(nb, path)
print('wrote', path)
