"""Write 01_broken_anatomy.ipynb (then execute it with jupyter nbconvert --execute --inplace, see README.md).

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
    code("""import os, sys, gc
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
%matplotlib inline
from describe import BrokenProfile
from show_examples import ExampleGrid, MOVES
import plots as P
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30); pd.set_option('display.precision', 3)

DATASETS = ['CIFAR10C', 'CIFAR100C', 'ImageNetC5K', 'DomainNet', 'EuroSAT']
prof = {ds: BrokenProfile(ds) for ds in DATASETS}
pct = lambda n, N: f'{n:,} of {N:,} ({100 * n / N:.1f}%)'"""),
    md(T.SEC2),
    code("""summ = pd.DataFrame([p.summary() for p in prof.values()])
show = pd.DataFrame({
    'images': summ.images.map('{:,}'.format), 'classes': summ.classes, 'domains': summ.domains,
    'zero-shot acc % (dom-avg)': summ.zs_acc_dom.round(2), 'Ramen acc % (dom-avg)': summ.ramen_acc_dom.round(2),
    'prediction changed': [pct(r.changed, r.images) for r in summ.itertuples()],
    'fixed': [pct(r.fixed, r.images) for r in summ.itertuples()],
    'broken': [pct(r.broken, r.images) for r in summ.itertuples()],
    'fixed per broken': (summ.fixed / summ.broken).round(2),
}, index=summ.dataset)
show"""),
    md(T.SEC3),
    code("""for ds, p in prof.items():
    same_label = int((p.z.label.values == p.r.label.values).sum())
    argmax_ok = int((np.asarray(p.p0).argmax(1) == p.zp).sum())
    print(f"{ds:12s} labels equal NoAdapt vs Ramen: {pct(same_label, len(p.y))}; "
          f"argmax(cached ZS softmax) == cached ZS prediction: {pct(argmax_ok, len(p.y))}")"""),
    md(T.SEC4A),
    code('P.plot_composition(summ);'),
    md(T.SEC4B),
    code("""conf = pd.concat({ds: p.confidence().set_index('group') for ds, p in prof.items()})
conf"""),
    code('P.plot_conf_ecdf(list(prof.values()));'),
    md(T.SEC4C),
    code("""pd.DataFrame({ds: p.proto_cos() for ds, p in prof.items()}).T.rename(columns={
    'random_pair': 'cos random pair', 'broken': 'cos true vs Ramen class (broken)',
    'broken_nn_rank_med': 'neighbour rank (broken)', 'fixed': 'cos true vs ZS class (fixed)',
    'fixed_nn_rank_med': 'neighbour rank (fixed)'}).round(3)"""),
    md(T.SEC4D),
    code("""rows = []
for ds, p in prof.items():
    g = p.moves().set_index(['a', 'b'])
    for a, b in MOVES[ds]:
        r = g.loc[(p.names.index(a), p.names.index(b))]
        rows.append(dict(dataset=ds, move=f'{a} → {b}', images=int(r.n), broken=int(r.broken), fixed=int(r.fixed),
                         other_wrong=int(r.other_wrong), net=int(r.net)))
pd.DataFrame(rows).set_index(['dataset', 'move'])"""),
    code("""split = pd.DataFrame([p.move_split() for p in prof.values()])
split_show = split.set_index('dataset')
split_show['broken in net-positive moves'] = [pct(r.broken_in_net_positive, r.broken) for r in split.itertuples()]
split_show['broken in net-negative moves'] = [pct(r.broken_in_net_negative, r.broken) for r in split.itertuples()]
split_show[['moves', 'broken', 'broken in net-positive moves', 'broken in net-negative moves',
            'fixed_in_net_positive', 'fixed_in_net_negative']]"""),
    code('P.plot_move_split(split);'),
    md('The 5 most common moves per dataset (all images, whatever the truth):'),
    code("""for ds, p in prof.items():
    print(ds); display(p.moves().head(5)[['move', 'n', 'broken', 'fixed', 'other_wrong', 'net']].set_index('move'))"""),
    md(T.SEC4E),
    code("""for ds, p in prof.items():
    if p.z.domain.nunique() > 1:
        print(ds); display(p.domains().set_index('domain').round(2))"""),
    code('P.plot_domain_ratio([p for p in prof.values() if p.z.domain.nunique() > 1]);'),
    md(T.SEC4F),
    code("""for ds, p in prof.items():
    print(ds); display(p.sources().set_index('class').round(1))"""),
    md(T.SEC5),
]

for ds in ['CIFAR10C', 'CIFAR100C', 'ImageNetC5K', 'DomainNet', 'EuroSAT']:
    cells += [
        md(f'### 5.{["CIFAR10C", "CIFAR100C", "ImageNetC5K", "DomainNet", "EuroSAT"].index(ds) + 1} {ds}'),
        code(f"""grid = ExampleGrid(prof['{ds}'])
grid.plot(MOVES['{ds}'], 'broken', save='{ds}_broken_examples.png'); plt.show()"""),
        code(f"""grid.plot(MOVES['{ds}'], 'fixed', save='{ds}_fixed_same_moves.png'); plt.show()"""),
        code(f"""grid.plot(grid.top_fixed_moves(), 'fixed', save='{ds}_fixed_top_moves.png'); plt.show()
print('labels checked against the cache:', grid.checked)
del grid; gc.collect()"""),
    ]

cells += [md(T.INTERPRETATION), md(T.GLOSSARY)]
nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'tta', 'display_name': 'Python (tta)'}})
nbf.write(nb, os.path.join(HERE, '01_broken_anatomy.ipynb'))
print('wrote 01_broken_anatomy.ipynb')
