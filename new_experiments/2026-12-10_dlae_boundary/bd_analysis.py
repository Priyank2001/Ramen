"""Tables over the per-image boundary results (pure functions: no model, no side effects).

Usage:
    from bd_analysis import load_main, load_sweep, verdict_table, error_table, e1_table
    frames = load_main()                 # {dataset: per-image frame at the pre-registered alpha}
    verdict_table(frames)                # H1, H2, H3, E1 against their pre-registered rules
    error_table(frames)                  # Ramen error rate: boundary / interior / margin- / random-matched

True labels appear only in read-outs (oracle, description). Accuracy is domain-averaged unless a column says pooled.
"""
import os

import numpy as np
import pandas as pd

from bd_data import DATASETS, SWEEP_ALPHAS, CachedLogits
from bd_rule import DLAEBoundary, MarginMatched, RandomMatched
from run_boundary import table_path

OUTCOMES = ('fixed', 'broken', 'both right', 'both wrong')


def num_classes(ds):
    return CachedLogits(ds).num_classes


def fmt(n, N):
    return f'{n:,} of {N:,} ({n / N:.1%})' if N else '0 of 0'


def _prepare(df):
    df = df.copy()
    df['ramen_ok'] = df['ramen_pred'] == df['label']
    df['zs_ok'] = df['zs_pred'] == df['label']
    df['dla_ok'] = df['r_pred_adj'] == df['label']
    df['outcome'] = np.select([~df.zs_ok & df.ramen_ok, df.zs_ok & ~df.ramen_ok, df.zs_ok & df.ramen_ok],
                              ['fixed', 'broken', 'both right'], 'both wrong')
    df['group'] = np.where(df['r_boundary'], 'boundary', 'interior')
    return df


def load_main(seed=0):
    return {ds: _prepare(pd.read_pickle(table_path(ds, spec['alpha'], seed))) for ds, spec in DATASETS.items()
            if os.path.exists(table_path(ds, spec['alpha'], seed))}


def load_sweep(seed=0):
    return {(ds, a): _prepare(pd.read_pickle(table_path(ds, a, seed))) for ds in DATASETS for a in SWEEP_ALPHAS
            if os.path.exists(table_path(ds, a, seed))}


def domain_acc(df, correct):
    """Domain-averaged accuracy in % of a bool column."""
    return 100 * df.groupby('domain', observed=True)[correct].mean().mean()


# ------------------------------------------------------------------ data and sanity
def data_table(frames):
    rows = []
    for ds, df in frames.items():
        N = len(df)
        rows.append({'dataset': DATASETS[ds]['label'], 'images': f'{N:,}', 'classes': num_classes(ds), 'domains': df.domain.nunique(),
                     'α (pre-registered)': DATASETS[ds]['alpha'],
                     'zero-shot correct': fmt(int(df.zs_ok.sum()), N), 'Ramen correct': fmt(int(df.ramen_ok.sum()), N),
                     'zero-shot acc (dom-avg)': round(domain_acc(df, 'zs_ok'), 2),
                     'Ramen acc (dom-avg)': round(domain_acc(df, 'ramen_ok'), 2)})
    return pd.DataFrame(rows)


def sanity_table(frames):
    rows = []
    for ds, df in frames.items():
        N = len(df)
        rows.append({'dataset': DATASETS[ds]['label'],
                     'argmax(adapted logits) == cached Ramen pred': fmt(int((df.r_pred_raw == df.ramen_pred).sum()), N),
                     'argmax(zero-shot logits) == cached NoAdapt pred': fmt(int((df.z_pred_raw == df.zs_pred).sum()), N)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ hypotheses
def selections(df):
    """{name: bool array}: DLAE boundary, interior, and the two count-matched controls."""
    b = DLAEBoundary().flag(df.rename(columns={'r_boundary': 'boundary'}))
    margin_table = df[['r_margin']].rename(columns={'r_margin': 'margin'})
    return {'DLAE boundary': b, 'interior': ~b,
            'margin-matched': MarginMatched(b.sum()).flag(margin_table),
            'random-matched': RandomMatched(b.sum(), seed=0).flag(margin_table)}


def error_table(frames):
    """Ramen's error rate in each selection, and the share of all Ramen errors each selection holds (recall)."""
    rows = []
    for ds, df in frames.items():
        wrong = ~df.ramen_ok.to_numpy()
        for name, sel in selections(df).items():
            n, e = int(sel.sum()), int((wrong & sel).sum())
            rows.append({'dataset': DATASETS[ds]['label'], 'set': name, 'images': fmt(n, len(df)),
                         'Ramen wrong': fmt(e, n), 'error %': 100 * e / max(n, 1),
                         'share of all Ramen errors': fmt(e, int(wrong.sum()))})
    return pd.DataFrame(rows)


def _rate(df, sel):
    return 100 * (~df.ramen_ok.to_numpy()[sel]).mean() if sel.any() else np.nan


def e1_table(frames):
    rows = []
    for ds, df in frames.items():
        ramen, dla = domain_acc(df, 'ramen_ok'), domain_acc(df, 'dla_ok')
        fixed = int((~df.ramen_ok & df.dla_ok).sum())
        broken = int((df.ramen_ok & ~df.dla_ok).sum())
        floor = DATASETS[ds]['floor']
        rows.append({'dataset': DATASETS[ds]['label'], 'Ramen acc': round(ramen, 2), 'DLA on Ramen acc': round(dla, 2),
                     'Δ points': round(dla - ramen, 2), 'Δ images (pooled)': f'{fixed - broken:+,}',
                     'fixed vs Ramen': f'{fixed:,}', 'broken vs Ramen': f'{broken:,}',
                     'changed': fmt(int(df.r_boundary.sum()), len(df)), 'floor': floor,
                     'passes floor': dla - ramen > floor})
    return pd.DataFrame(rows)


def verdict_table(frames):
    rows, h2_wins = [], 0
    for ds, df in frames.items():
        sel = selections(df)
        e_b, e_i, e_m = _rate(df, sel['DLAE boundary']), _rate(df, sel['interior']), _rate(df, sel['margin-matched'])
        n_after, n_before = int(df.r_boundary.sum()), int(df.z_boundary.sum())
        d_e1 = domain_acc(df, 'dla_ok') - domain_acc(df, 'ramen_ok')
        h2_wins += e_b > e_m
        rows.append({'dataset': DATASETS[ds]['label'],
                     'H1 error boundary / interior': f'{e_b:.1f}% / {e_i:.1f}% = {e_b / e_i:.2f}×',
                     'H1 (≥ 2×)': e_b >= 2 * e_i,
                     'H2 error boundary vs margin-matched': f'{e_b:.1f}% vs {e_m:.1f}%', 'H2 (boundary higher)': e_b > e_m,
                     'H3 boundary before → after': f'{n_before:,} → {n_after:,}', 'H3 (fewer after)': n_after < n_before,
                     'E1 Δ vs floor': f'{d_e1:+.2f} vs {DATASETS[ds]["floor"]}',
                     'E1 (> floor)': d_e1 > DATASETS[ds]['floor']})
    out = pd.DataFrame(rows)
    n = len(out)
    summary = {'H1': f"{'PASS' if out['H1 (≥ 2×)'].all() else 'FAIL'} ({int(out['H1 (≥ 2×)'].sum())} of {n} datasets; rule: all)",
               'H2': f"{'PASS' if h2_wins >= 4 else 'FAIL'} ({h2_wins} of {n}; rule: ≥ 4 of 5)",
               'H3': f"{'PASS' if out['H3 (fewer after)'].all() else 'FAIL'} ({int(out['H3 (fewer after)'].sum())} of {n}; rule: all)",
               'E1': f"{int(out['E1 (> floor)'].sum())} of {n} above floor (exploratory)"}
    return out, summary


# ------------------------------------------------------------------ descriptive
def transition_table(frames):
    """Boundary status before (zero-shot logits) and after (Ramen logits), same rule and alpha."""
    rows = []
    for ds, df in frames.items():
        b0, b1, N = df.z_boundary, df.r_boundary, len(df)
        rows.append({'dataset': DATASETS[ds]['label'], 'boundary before': fmt(int(b0.sum()), N),
                     'boundary after': fmt(int(b1.sum()), N), 'stays boundary': fmt(int((b0 & b1).sum()), N),
                     'leaves boundary': fmt(int((b0 & ~b1).sum()), N), 'joins boundary': fmt(int((~b0 & b1).sum()), N),
                     'interior both': fmt(int((~b0 & ~b1).sum()), N)})
    return pd.DataFrame(rows)


def outcome_table(frames):
    """Adaptation outcome vs zero-shot, by group; plus how over-represented boundary points are in each outcome."""
    rows = []
    for ds, df in frames.items():
        base = df.r_boundary.mean()
        for out in OUTCOMES:
            o = df.outcome == out
            nb = int((o & df.r_boundary).sum())
            rows.append({'dataset': DATASETS[ds]['label'], 'outcome': out, 'images': f'{int(o.sum()):,}',
                         'boundary points among them': fmt(nb, int(o.sum())),
                         'enrichment (vs base rate)': round(nb / max(int(o.sum()), 1) / base, 2) if base else np.nan})
    return pd.DataFrame(rows)


def outcome_counts(frames):
    """(dataset, group) x outcome counts, for the stacked-bar chart."""
    return {ds: df.groupby(['group', 'outcome']).size().unstack(fill_value=0).reindex(columns=list(OUTCOMES), fill_value=0)
            for ds, df in frames.items()}


def who_right_table(frames):
    """On boundary points: is the true class Ramen's prediction, DLA's alternative, or neither?"""
    rows = []
    for ds, df in frames.items():
        b = df[df.r_boundary]
        n = len(b)
        rows.append({'dataset': DATASETS[ds]['label'], 'boundary points': f'{n:,}',
                     'Ramen right': fmt(int(b.ramen_ok.sum()), n), 'DLA alternative right': fmt(int(b.dla_ok.sum()), n),
                     'neither': fmt(int((~b.ramen_ok & ~b.dla_ok).sum()), n),
                     'alternative = runner-up': fmt(int((b.r_pred_adj == b.r_runner_up).sum()), n)})
    return pd.DataFrame(rows)


def prior_table(frames):
    """How over-predicted the predicted class is (C * running share; 1 = predicted at the uniform rate), by group."""
    rows = []
    for ds, df in frames.items():
        C = num_classes(ds)
        for g, sub in df.groupby('group'):
            rows.append({'dataset': DATASETS[ds]['label'], 'group': g, 'images': f'{len(sub):,}',
                         'median C·π(Ramen class)': round(float(np.median(C * sub.r_pi_raw)), 2),
                         'median C·π(alternative)': round(float(np.median(C * sub.r_pi_adj)), 2),
                         'median margin': round(float(sub.r_margin.median()), 3),
                         'median δ': round(float(sub.r_delta.median()), 3)})
    return pd.DataFrame(rows)


def kappa_table(frames, bins=3):
    """Boundary points by text similarity κ of their two classes (tertiles per dataset)."""
    rows = []
    for ds, df in frames.items():
        b = df[df.r_boundary].copy()
        if len(b) < bins:
            continue
        b['κ bin'] = pd.qcut(b.r_kappa, bins, labels=['low κ', 'mid κ', 'high κ'])
        for k, sub in b.groupby('κ bin', observed=True):
            n = len(sub)
            rows.append({'dataset': DATASETS[ds]['label'], 'κ bin': k,
                         'κ range': f'{sub.r_kappa.min():.2f}–{sub.r_kappa.max():.2f}', 'images': f'{n:,}',
                         'Ramen right': fmt(int(sub.ramen_ok.sum()), n), 'DLA alternative right': fmt(int(sub.dla_ok.sum()), n)})
    return pd.DataFrame(rows)


def pairs_table(df, names, k=10):
    """Most common boundary class pairs (Ramen class → DLA alternative)."""
    b = df[df.r_boundary]
    g = b.groupby(['r_pred_raw', 'r_pred_adj'])
    t = pd.DataFrame({'images': g.size(), 'Ramen right': g.ramen_ok.sum(), 'alternative right': g.dla_ok.sum(),
                      'κ': g.r_kappa.first()}).sort_values('images', ascending=False).head(k).reset_index()
    t.insert(0, 'pair', [f'{names[a]} → {names[c]}' for a, c in zip(t.r_pred_raw, t.r_pred_adj)])
    t['share of boundary'] = (t['images'] / len(b)).map('{:.1%}'.format)
    return t.drop(columns=['r_pred_raw', 'r_pred_adj']).round({'κ': 2})


def domain_table(df):
    rows = []
    for d, sub in df.groupby('domain', observed=True):
        b = sub.r_boundary.to_numpy()
        rows.append({'domain': d, 'images': f'{len(sub):,}', 'boundary': fmt(int(b.sum()), len(sub)),
                     'error boundary %': round(_rate(sub, b), 1), 'error interior %': round(_rate(sub, ~b), 1),
                     'Ramen acc': round(100 * sub.ramen_ok.mean(), 2), 'DLA acc': round(100 * sub.dla_ok.mean(), 2)})
    return pd.DataFrame(rows)


def stream_profile(df, bins=25):
    """Boundary share and Ramen error rates per stream segment (equal-size bins of positions)."""
    seg = pd.qcut(df.position, bins, labels=False)
    g = df.assign(seg=seg).groupby('seg')
    return pd.DataFrame({'position': g.position.median(), 'boundary %': 100 * g.r_boundary.mean(),
                         'error boundary %': g.apply(lambda s: _rate(s, s.r_boundary.to_numpy()), include_groups=False),
                         'error interior %': g.apply(lambda s: _rate(s, ~s.r_boundary.to_numpy()), include_groups=False)})


def sweep_table(sweep):
    rows = []
    for (ds, a), df in sweep.items():
        b = df.r_boundary.to_numpy()
        rows.append({'dataset': DATASETS[ds]['label'], 'α': a, 'pre-registered': a == DATASETS[ds]['alpha'],
                     'boundary %': 100 * b.mean(), 'boundary before %': 100 * df.z_boundary.mean(),
                     'error boundary %': _rate(df, b), 'error interior %': _rate(df, ~b),
                     'error margin-matched %': _rate(df, MarginMatched(b.sum()).flag(df.rename(columns={'r_margin': 'margin'}))),
                     'E1 Δ points': domain_acc(df, 'dla_ok') - domain_acc(df, 'ramen_ok')})
    return pd.DataFrame(rows).sort_values(['dataset', 'α']).reset_index(drop=True)


def margin_auroc(frames):
    """AUROC of -margin (and of the binary DLAE flag) for predicting a Ramen error: context for H2."""
    rows = []
    for ds, df in frames.items():
        y = (~df.ramen_ok).to_numpy()
        rows.append({'dataset': DATASETS[ds]['label'], 'AUROC −margin': round(_auroc(-df.r_margin.to_numpy(), y), 3),
                     'AUROC DLAE flag': round(_auroc(df.r_boundary.to_numpy().astype(float), y), 3)})
    return pd.DataFrame(rows)


def _auroc(score, y):
    """Mann-Whitney AUROC with average ranks for ties."""
    ranks = pd.Series(score).rank(method='average').to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
