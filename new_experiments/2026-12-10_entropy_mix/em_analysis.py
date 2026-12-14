"""Pure tables over results/<ds>_s<seed>_mix.pkl (no GPU).

Usage:
    from em_analysis import load, accuracy_table, pick_T, verdicts
    t = accuracy_table(0)          # one row per dataset: accuracy of every rule (domain-averaged), seed 0
"""
import os

import pandas as pd

from em_data import DATASETS

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = list(DATASETS)
T_CANDIDATES = (0.25, 0.5, 2)


def load(ds, seed=0):
    return pd.read_pickle(os.path.join(HERE, 'results', f'{ds}_s{seed}_mix.pkl'))


def acc(df, col):
    return 100 * (df[col] == df['label']).groupby(df['domain'], observed=True).mean().mean()


def rule_names(df):
    return [c for c in df.columns if c.endswith('_w1')]


def accuracy_table(seed=0, datasets=ORDER):
    rows = []
    for ds in datasets:
        p = os.path.join(HERE, 'results', f'{ds}_s{seed}_mix.pkl')
        if not os.path.exists(p):
            continue
        df = load(ds, seed)
        row = {'dataset': ds, 'zero-shot': acc(df, 'zs_pred')}
        row.update({c[:-3]: acc(df, c[:-3]) for c in rule_names(df)})
        rows.append(row)
    return pd.DataFrame(rows).set_index('dataset')


def pick_T(seed=0):
    """T for ent_mix_T: best of T_CANDIDATES on CIFAR-10-C seed 0 only (pre-registered)."""
    t = accuracy_table(seed, ['CIFAR10C']).iloc[0]
    return max(T_CANDIDATES, key=lambda T: t[f'ent_mix_T{T:g}'])


def verdicts(seed=0):
    """H1 / H2 for ent_mix, ent_mix_T (chosen T, CIFAR-10-C excluded) and min_ent."""
    t = accuracy_table(seed)
    T = pick_T(seed)
    arms = {'ent_mix': ('ent_mix', 'const_mix', ORDER),
            f'ent_mix_T{T:g}': (f'ent_mix_T{T:g}', f'const_mix_T{T:g}', [d for d in ORDER if d != 'CIFAR10C']),
            'min_ent': ('min_ent', 'const_mix', ORDER)}  # min_ent's control: the T = 1 constant (no constant of its own)
    out = []
    for arm, (col, ctrl, dss) in arms.items():
        floor = pd.Series({d: DATASETS[d][1] for d in dss})
        gain = t.loc[dss, col] - t.loc[dss, 'ramen']
        vs_ctrl = t.loc[dss, col] - t.loc[dss, ctrl]
        above = gain > floor
        h1 = above.sum() >= 2 and (gain > -floor).all()
        h2 = bool(above.any()) and (vs_ctrl[above] > floor[above]).all()
        out.append({'arm': arm, 'datasets': len(dss), 'gain > floor': int(above.sum()),
                    'gain < -floor': int((gain < -floor).sum()), 'H1': h1, 'H2': h2 if h1 else None,
                    **{f'{d} vs Ramen': gain.get(d) for d in ORDER}})
    return pd.DataFrame(out).set_index('arm'), T


def descriptive(seed=0):
    rows = []
    for ds in ORDER:
        df = load(ds, seed)
        n = len(df)
        lower = int((df.H1 < df.H0).sum())
        fixed = int(((df.ent_mix == df.label) & (df.ramen != df.label)).sum())
        broken = int(((df.ent_mix != df.label) & (df.ramen == df.label)).sum())
        rows.append({'dataset': ds, 'images': f'{n:,}',
                     'entropy lower after the step': f'{lower:,} of {n:,} ({lower / n:.1%})',
                     'mean w1 (ent_mix)': df['ent_mix_w1'].mean(),
                     'same pred as Ramen (ent_mix)': f"{(df.ent_mix == df.ramen).mean():.1%}",
                     'ent_mix fixed / broken vs Ramen': f'{fixed:,} / {broken:,}'})
    return pd.DataFrame(rows).set_index('dataset')


def disagreement_auroc(seed=0):
    """On images where zero-shot and Ramen disagree and one of them is right: does w1 = sigmoid(H0 - H1) rank
    'Ramen right' above 'zero-shot right'? AUROC 0.5 = the entropy cannot tell which prediction to trust."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for ds in ORDER:
        df = load(ds, seed)
        d = df[(df.zs_pred != df.ramen) & ((df.zs_pred == df.label) | (df.ramen == df.label))]
        y = (d.ramen == d.label).to_numpy()
        rows.append({'dataset': ds, 'disagree, one right': f'{len(d):,}',
                     'Ramen right (fixed)': f'{int(y.sum()):,}', 'zero-shot right (broken)': f'{int((~y).sum()):,}',
                     'AUROC of w1': roc_auc_score(y, d['ent_mix_w1']),
                     'AUROC of H1 (low = Ramen right)': roc_auc_score(y, -d['H1']),
                     'AUROC of H0 (high = Ramen right)': roc_auc_score(y, d['H0'])})
    return pd.DataFrame(rows).set_index('dataset')


def oracle_threshold_bound(seed=0):
    """ORACLE upper bound (uses labels to tune): switch to zero-shot when w1 < tau, tau chosen to maximise the
    pooled number of correct images. Gain in images and pooled points vs Ramen."""
    import numpy as np
    rows = []
    for ds in ORDER:
        df = load(ds, seed)
        d = df[df.zs_pred != df.ramen].sort_values('ent_mix_w1')
        delta = (d.zs_pred == d.label).astype(int).to_numpy() - (d.ramen == d.label).astype(int).to_numpy()
        cum = np.concatenate([[0], np.cumsum(delta)])
        k = int(cum.argmax())
        rows.append({'dataset': ds, 'best gain (images)': int(cum[k]), 'pooled points': 100 * cum[k] / len(df),
                     'images switched to zero-shot': f'{k:,}', 'tau': float(d['ent_mix_w1'].iloc[k - 1]) if k else None,
                     'floor': DATASETS[ds][1]})
    return pd.DataFrame(rows).set_index('dataset')
