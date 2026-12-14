"""Write 01_wrong_alignment.ipynb (then execute it with jupyter nbconvert --execute --inplace).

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
    code("""import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd
from IPython.display import display
from wa_analysis import (load_all, data_table, verdict_table, wrong_summary, control_table, split_table,
                         norm_table, readout_table, unsharp_table, e2_table, sink_table)
import wa_plots as P
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20); pd.set_option('display.precision', 3)
frames = load_all()"""),
    md(T.SEC2), code('data_table(frames)'),
    md(T.SEC3),
    code("""for ds, df in frames.items():
    n = len(df)
    print(f"{ds}: Ramen argmax == cached Ramen pred on {int((df.ramen_pred_logits == df.ramen_pred).sum()):,} of {n:,}; "
          f"zero-shot argmax == class filed by Ramen on {int((df.zs_pred == df.zs_pred_probe).sum()):,} of {n:,}; "
          f"max |S + B + R - Δ| (A read-out) = {(df.A_S + df.A_B + df.A_R - df.A_delta).abs().max():.1e}; "
          f"max |F + G + Q² - Δ| = {(df.A_F + df.A_G + df.A_Q2 - df.A_delta).abs().max():.1e}")"""),
    md(T.SEC4),
    code("verdict_table(frames).style.hide(axis='index')"),
    md('Medians on zero-shot-wrong images (W) of the pre-registered parts, first-order CE decrease $A$ and true-class percentile $\\pi$:'),
    code('wrong_summary(frames)'),
    md('The P0 link, per image:'), code('P.plot_link(frames);'),
    md(T.SEC5), code('control_table(frames)'),
    code('P.plot_rank_profile(frames);'),
    code('P.plot_true_class_percentile(frames);'),
    md(T.SEC5B),
    code("""for ds, df in frames.items():
    print(ds); display(split_table(df, 'A'))"""),
    code("P.plot_part_split(frames, 'A');"),
    code("""for ds, df in frames.items():
    print(ds); display(split_table(df[~df.zs_ok], 'M'))"""),
    code("P.plot_part_split({ds: df[~df.zs_ok] for ds, df in frames.items()}, 'M');"),
    md('By the zero-shot rank of the true class (zero-shot-wrong images; pre-registered parts, medians):'),
    code("""for ds, df in frames.items():
    w = df[~df.zs_ok]
    t = readout_table(w, 'rank_bin', 'A')
    t['π(Q²)'] = w.groupby('rank_bin', observed=True)['pi_Q2'].median()
    t['fix rate'] = w.groupby('rank_bin', observed=True)['ramen_ok'].mean().map('{:.1%}'.format)
    print(ds); display(t)"""),
    md('ImageNet-C sink errors (prediction in the corruption\'s 10 most-predicted classes, true class outside), medians of $A$:'),
    code("sink_table(frames['ImageNetC5K'])"),
    md(T.SEC6), code('norm_table(frames)'),
    md(T.SEC7),
    code('unsharp_table(frames)'),
    code('t = e2_table(frames); t'),
    code('P.plot_e2(t);'),
    md(T.INTERPRETATION), md(T.GLOSSARY),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}})
nbf.write(nb, os.path.join(HERE, '01_wrong_alignment.ipynb'))
print('wrote 01_wrong_alignment.ipynb')
