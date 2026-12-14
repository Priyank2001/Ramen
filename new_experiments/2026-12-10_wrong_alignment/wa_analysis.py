"""Pure tables over the cached decomposition (no GPU, no side effects).

Usage:
    from wa_analysis import load, hypotheses, readout_table
    df = load('ImageNetC5K')            # results/<ds>_s0_decomposition.pkl + outcome columns
    hypotheses(df, 'ImageNetC5K')       # P0-P5 of the README, each with its numbers and pass/fail

Groups use the zero-shot prediction of the cached logits (zs_pred), so every read-out refers to the same s0.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = {'delta': 'total change Δ', 'S': 'sharpening S', 'B': 'shared shift B', 'R': 'residual R'}
OUTCOMES = ['both right', 'broken', 'fixed', 'both wrong']
LARGE = ('ImageNetC5K', 'DomainNet')


def count_pct(n, total):
    return f'{n:,} of {total:,} ({n / total:.1%})'


def load(dataset):
    df = pd.read_pickle(os.path.join(HERE, 'results', f'{dataset}_s0_decomposition.pkl'))
    ctrl = os.path.join(HERE, 'results', f'{dataset}_s0_rankcontrol.pkl')
    if os.path.exists(ctrl):  # post-hoc control C1
        df = df.join(pd.read_pickle(ctrl))
    df['zs_ok'] = df['zs_pred'] == df['label']
    df['ramen_ok'] = df['ramen_pred'] == df['label']
    df['unsharp_ok'] = df['unsharp_pred'] == df['label']
    df['outcome'] = pd.Categorical(np.select(
        [df.zs_ok & df.ramen_ok, df.zs_ok & ~df.ramen_ok, ~df.zs_ok & df.ramen_ok], OUTCOMES[:3], OUTCOMES[3]),
        categories=OUTCOMES)
    df['ce_cos'] = df['norm_ce'] * df['cos_step']  # parameter-space quantity A(Δ) should track (P0)
    df['rank_bin'] = pd.cut(df['rank0_true'], [0, 1, 2, 5, 20, np.inf], labels=['1 (right)', '2', '3–5', '6–20', '> 20'])
    return df


def domain_acc(df, col):
    return 100 * df.groupby('domain', observed=True)[col].mean().mean()


def data_table(frames):
    rows = []
    for ds, df in frames.items():
        n = len(df)
        rows.append({'dataset': ds, 'images': f'{n:,}', 'domains': df['domain'].nunique(),
                     'classes': int(df['label'].max() + 1),
                     'zero-shot wrong': count_pct(int((~df.zs_ok).sum()), n),
                     'fixed by Ramen': count_pct(int((df.outcome == 'fixed').sum()), n),
                     'broken by Ramen': count_pct(int((df.outcome == 'broken').sum()), n),
                     'zero-shot acc (dom-avg)': f"{domain_acc(df, 'zs_ok'):.2f}",
                     'Ramen acc (dom-avg)': f"{domain_acc(df, 'ramen_ok'):.2f}"})
    return pd.DataFrame(rows).set_index('dataset')


def readout_table(df, by='outcome', readout='A'):
    """Median read-out of each part per group, with the group size."""
    g = df.groupby(by, observed=True)
    out = g[[f'{readout}_{p}' for p in PARTS]].median()
    out.columns = list(PARTS.values())
    out.insert(0, 'images', g.size().map('{:,}'.format))
    out.insert(1, 'median a', g['a'].median())
    return out


def wrong_summary(frames):
    """One row per dataset: medians on zero-shot-wrong images (W) of every read-out."""
    rows = []
    for ds, df in frames.items():
        w = df[~df.zs_ok]
        row = {'dataset': ds, 'W': f'{len(w):,}', 'median a (all)': df['a'].median()}
        for p in PARTS:
            row[f'A {p}'] = w[f'A_{p}'].median()
        for p in PARTS:
            row[f'π {p}'] = w[f'pi_{p}'].median()
        rows.append(row)
    return pd.DataFrame(rows).set_index('dataset')


def norm_shares(df):
    """Mean share of |Δ|^2 carried by S, B, R (shares need not sum to 1: the parts are not orthogonal)."""
    out = {}
    for name, sub in (('zero-shot right', df[df.zs_ok]), ('zero-shot wrong', df[~df.zs_ok])):
        tot = sub['norm2_delta']
        out[name] = {PARTS[p]: float((sub[f'norm2_{p}'] / tot).mean()) for p in ('S', 'B', 'R')}
    return pd.DataFrame(out).T


def sink_table(df, top=10):
    """ImageNet-C: zero-shot errors predicted into the domain's `top` most-predicted classes (true class outside)."""
    hubs = df.groupby('domain', observed=True)['zs_pred'].agg(lambda s: set(s.value_counts().index[:top]))
    in_hub = np.array([p in hubs[d] for p, d in zip(df['zs_pred'], df['domain'])])
    y_hub = np.array([y in hubs[d] for y, d in zip(df['label'], df['domain'])])
    w = df[~df.zs_ok].copy()
    w['error type'] = np.where(in_hub[~df.zs_ok] & ~y_hub[~df.zs_ok], 'sink', 'other')
    t = readout_table(w, 'error type', 'A')
    t['fix rate'] = w.groupby('error type')['ramen_ok'].mean().map('{:.1%}'.format)
    return t


def unsharp_table(frames):
    """E1 (exploratory, label-free): Ramen's logits without the sharpening part."""
    rows = []
    for ds, df in frames.items():
        from wa_data import DATASETS
        r, u = domain_acc(df, 'ramen_ok'), domain_acc(df, 'unsharp_ok')
        fixed = int((~df.ramen_ok & df.unsharp_ok).sum())
        broken = int((df.ramen_ok & ~df.unsharp_ok).sum())
        rows.append({'dataset': ds, 'Ramen': r, 'unsharpened': u, 'vs Ramen': u - r,
                     'floor': DATASETS[ds]['floor'], 'images fixed / broken vs Ramen': f'{fixed:,} / {broken:,}',
                     'same prediction as Ramen': count_pct(int((df.unsharp_pred == df.ramen_pred).sum()), len(df))})
    return pd.DataFrame(rows).set_index('dataset')


def hypotheses(df, dataset):
    """Pre-registered P0-P5 (README). Returns a list of (name, statement with numbers, verdict)."""
    w, r = df[~df.zs_ok], df[df.zs_ok]
    rho = spearmanr(w['A_delta'], w['ce_cos']).statistic
    med = {p: w[f'A_{p}'].median() for p in PARTS}
    out = [('P0', f'Spearman ρ(A(Δ), ‖g_ce‖·cos_step) on W = {rho:.3f} (bar 0.6)', rho >= 0.6),
           ('P1', f"median a = {df['a'].median():+.4f} (> 0)", df['a'].median() > 0),
           ('P2', f"median A(S): W {med['S']:+.4f} (< 0), right {r['A_S'].median():+.4f} (> 0)",
            med['S'] < 0 and r['A_S'].median() > 0)]
    pi_r = w['pi_R'].median()
    if dataset in LARGE:
        out.append(('P3', f'median π(R) on W = {pi_r:.3f} (in [0.45, 0.55])', 0.45 <= pi_r <= 0.55))
        out.append(('P4', f"median A(B) on W = {med['B']:+.4f} (> 0)", med['B'] > 0))
        out.append(('P5', f"|median A(S)| = {abs(med['S']):.4f} vs |median A(Δ)| = {abs(med['delta']):.4f} (≥)",
                    abs(med['S']) >= abs(med['delta'])))
    else:
        out.append(('P3', f'median π(R) on W = {pi_r:.3f} (> 0.55)', pi_r > 0.55))
    return out


def load_all(datasets=('ImageNetC5K', 'DomainNet', 'EuroSAT')):
    frames = {}
    for ds in datasets:
        df = load(ds)
        e2 = os.path.join(HERE, 'results', f'{ds}_s0_noF.pkl')
        if os.path.exists(e2):  # exploratory E2
            df = df.join(pd.read_pickle(e2))
        frames[ds] = df
    return frames


def control_table(frames):
    """C1 / C2 (post hoc): median true-class percentile on zero-shot-wrong images, with the rule's verdict."""
    rows = []
    for ds, df in frames.items():
        w = df[~df.zs_ok]
        row = {'dataset': ds, 'W': f'{len(w):,}'}
        for k, name in (('R', 'π(R)  [P3]'), ('Q', 'π(Q)  [C1: rank]'), ('Q2', 'π(Q²) [C2: rank + class]')):
            row[name] = w[f'pi_{k}'].median()
        n = int((w['pi_Q2'] > 0.5).sum())
        row['true class above median (Q²)'] = count_pct(n, len(w))
        row['C2 verdict'] = 'image-specific' if row['π(Q²) [C2: rank + class]'] > 0.55 else (
            'explained' if row['π(Q²) [C2: rank + class]'] >= 0.45 else 'below chance')
        rows.append(row)
    return pd.DataFrame(rows).set_index('dataset')


def split_table(df, readout='A', stat='mean'):
    """Read-out of the parts Δ = F + G + Q² per outcome (means add up exactly; medians do not)."""
    g = df.groupby('outcome', observed=True)
    cols = {'images': g.size().map('{:,}'.format)}
    for k, name in (('delta', 'total Δ'), ('F', 'rank effect F'), ('G', 'class offset G'), ('Q2', 'image-specific Q²')):
        cols[name] = getattr(g[f'{readout}_{k}'], stat)()
    return pd.DataFrame(cols)


def norm_table(frames):
    rows = []
    for ds, df in frames.items():
        w, r = df[~df.zs_ok], df[df.zs_ok]
        rows.append({'dataset': ds, '‖g_ce‖ right': r['norm_ce'].median(), '‖g_ce‖ wrong': w['norm_ce'].median(),
                     'ratio': w['norm_ce'].median() / r['norm_ce'].median(),
                     'cos step right': r['cos_step'].median(), 'cos step wrong': w['cos_step'].median(),
                     'control (other image) wrong': w['cos_update_shuffled'].median(),
                     'A(Δ) right': r['A_delta'].median(), 'A(Δ) wrong': w['A_delta'].median()})
    return pd.DataFrame(rows).set_index('dataset')


def e2_table(frames):
    from wa_data import DATASETS
    rows = []
    for ds, df in frames.items():
        ok = df['noF_pool_pred'] == df['label']
        tmp = df.assign(_ok=ok)
        rows.append({'dataset': ds, 'Ramen': domain_acc(df, 'ramen_ok'), 'Ramen − F (pooled)': domain_acc(tmp, '_ok'),
                     'floor': DATASETS[ds]['floor'],
                     'fixed Ramen': int((df.ramen_ok & ~df.zs_ok).sum()), 'fixed no F': int((ok & ~df.zs_ok).sum()),
                     'broken Ramen': int((~df.ramen_ok & df.zs_ok).sum()), 'broken no F': int((~ok & df.zs_ok).sum())})
    t = pd.DataFrame(rows).set_index('dataset')
    t.insert(2, 'vs Ramen', t['Ramen − F (pooled)'] - t['Ramen'])
    return t


def verdict_table(frames):
    rows = []
    for ds, df in frames.items():
        for name, text, ok in hypotheses(df, ds):
            rows.append({'dataset': ds, 'hypothesis': name, 'numbers': text, 'verdict': 'holds' if ok else 'fails'})
    return pd.DataFrame(rows)
