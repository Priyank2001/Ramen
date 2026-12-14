"""
Write 02_prompt_bank_screen.ipynb (not executed). Text in pb_notebook_text.py; reads pb_tables/ only.

    ~/anaconda3/envs/tta/bin/python make_notebook_pb.py
    ~/anaconda3/envs/tta/bin/jupyter nbconvert --to notebook --execute --inplace 02_prompt_bank_screen.ipynb
"""
import nbformat as nbf

from pb_notebook_text import GLOSSARY, HEADER, INTERPRETATION, MATH

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(HEADER),
    md(MATH),
    md('## 1. Setup'),
    code("""import json
import pandas as pd
from IPython.display import display
import pb_plots
pd.set_option('display.width', 200)
%matplotlib inline

def fmt(n, N):
    return f'{int(n):,} of {int(N):,} ({n / N:.1%})'

S = {ds: pb_plots.scores(ds) for ds in ['ImageNetC5K', 'ImageNetVariants']}
verdict = json.load(open('pb_tables/verdict_G2.json'))"""),

    md('## 2. The data the code ran on\n\nPairs = (query, Ramen\'s entry from one non-empty queue), the query\'s own '
       'entry excluded. "Same corruption" is the oracle label used for scoring only.'),
    code("""rows = []
for ds, t in S.items():
    r = t.iloc[0]
    rows.append({'dataset': ds, 'pairs': f'{int(r.pairs):,}', 'same-domain pairs (base rate)': fmt(r.pairs_same_domain, r.pairs),
                 'q': round(r.q, 4), 'pairs kept per score': f'{int(r.kept_pairs):,}'})
display(pd.DataFrame(rows))"""),

    md('## 3. Sanity checks\n\n1. The replay reproduces the entries the GPU run used (`logs/pb_check.log`). '
       '2. `random` must sit at the base rate and AUROC 0.5.'),
    code("""print(open('logs/pb_check.log').read())
for ds, t in S.items():
    r = t[t.score == 'random'].iloc[0]
    print(f"{ds}: random precision@q {r.precision_at_q:.4f} vs base rate {r.pairs_same_domain / r.pairs:.4f}; AUROC {r.auroc_same_domain:.4f}")"""),

    md('## 4. Results: pre-registered G2 (ImageNet-C picks the bank)'),
    code("""print('G2:', 'PASS' if verdict['pass'] else 'FAIL')
display(pd.Series(verdict).to_frame('value'))
t = S['ImageNetC5K']
t = t.assign(kept_same=[fmt(a, b) for a, b in zip(t.kept_same_domain, t.kept_pairs)])
display(t[['score', 'kept_same', 'precision_at_q', 'auroc_same_domain', 'auroc_same_class']].round(4))"""),
    code("""fig = pb_plots.precision_dots('ImageNetC5K',
    title='ImageNet-C: the best prompt bank keeps 58% same-corruption entries; image distance 52%; G2 needs 62%')"""),
    md('Post-hoc (not pre-registered): wider $\\tau_d$ grid. At $\\tau_d \\ge 0.5$ the AUROC column is not reliable '
       '(JS values fall into one histogram bin); precision@q uses exact ranks.'),
    code("""display(pd.read_csv('pb_tables/ImageNetC5K_scores_posthoc_tau.csv')[['score', 'precision_at_q', 'auroc_same_domain']].round(4))"""),
    md('Held out (descriptive): ImageNet-R/A/Sketch, same $q$, 3 domains. The base rate is high because Sketch is '
       '50,889 of the 88,389 images (57.6%).'),
    code("""t = S['ImageNetVariants']
display(t[['score', 'precision_at_q', 'auroc_same_domain', 'auroc_same_class']].round(4))
fig = pb_plots.precision_dots('ImageNetVariants', title='ImageNet-R/A/Sketch (held out, descriptive)')"""),

    md('## 5. Per corruption'),
    code("""fig = pb_plots.per_domain_dumbbell('ImageNetC5K', verdict['best_score'],
    title='The prompt bank beats image distance on weather/blur, ties it on noise')"""),

    md(INTERPRETATION),
    md(GLOSSARY),
]

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '02_prompt_bank_screen.ipynb')
print('wrote 02_prompt_bank_screen.ipynb')
