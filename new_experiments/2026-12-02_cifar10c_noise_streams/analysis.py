"""
Tables for the noise-stream runs (no GPU; reads cached per-sample results).

    python analysis.py            # prints tables, writes results/*.csv in this folder
    from analysis import load_all, per_corruption, paired
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
NOISE = ['gaussian_noise', 'shot_noise', 'impulse_noise']
SEEDS = range(5)
PREFIX = 'CIFAR10C_clip_vitbase32'
# protocol -> (cache mode token, run name). mixed_15 is the paper protocol, cached by the harness.
PROTOCOLS = {
    'mixed_15': ('mixed', 'Ramen'),
    'mixed_noise': ('mixed_noise', 'mixed_noise'),
    'independent': ('single_noise', 'independent'),
    'seq_GSI': ('sequential_noiseGSI', 'seq_GSI'),
    'seq_ISG': ('sequential_noiseISG', 'seq_ISG'),
    'mixed_noise_fp32': ('mixed_noise', 'mixed_noise_fp32'),
    'independent_fp32': ('single_noise', 'independent_fp32'),
    'seq_GSI_fp32': ('sequential_noiseGSI', 'seq_GSI_fp32'),
}


def _path(mode, name, seed):
    return os.path.join(RES, f'{PREFIX}_{mode}_nall_bs100_s{seed}_{name}.pkl')


def per_corruption(df):
    """Accuracy (%) per noise corruption, the noise average, and correct counts."""
    df = df[df.domain.isin(NOISE)]
    g = df.groupby('domain', observed=True).correct
    acc = (g.mean() * 100).reindex(NOISE)
    out = acc.to_dict()
    out['noise_avg'] = acc.mean()
    out.update({f'n_correct_{c}': int(v) for c, v in g.sum().reindex(NOISE).items()})
    out['n'] = len(df)
    return out


def load_all():
    rows = []
    na = _path('mixed_noise', 'NoAdapt', 0)
    if os.path.exists(na):
        rows.append({'protocol': 'NoAdapt', 'seed': 0, **per_corruption(pd.read_pickle(na))})
    for proto, (mode, name) in PROTOCOLS.items():
        for s in SEEDS:
            p = _path(mode, name, s)
            if os.path.exists(p):
                rows.append({'protocol': proto, 'seed': s, **per_corruption(pd.read_pickle(p))})
    return pd.DataFrame(rows)


def floor(tab, proto, col='noise_avg'):
    v = tab[tab.protocol == proto][col]
    return 2 * (v.max() - v.min()) if len(v) == 5 else np.nan


def paired(tab, a, b, cols=('gaussian_noise', 'shot_noise', 'impulse_noise', 'noise_avg')):
    """a − b per seed (seeds both have), mean ± s.d., count positive, and b's floor."""
    A = tab[tab.protocol == a].set_index('seed')
    B = tab[tab.protocol == b].set_index('seed')
    seeds = A.index.intersection(B.index)
    rows = []
    for c in cols:
        d = A.loc[seeds, c] - B.loc[seeds, c]
        rows.append({'comparison': f'{a} − {b}', 'column': c, 'n_seeds': len(seeds), 'mean': d.mean(),
                     'sd': d.std(ddof=1) if len(d) > 1 else np.nan, 'n_positive': int((d > 0).sum()),
                     f'floor({b})': floor(tab, b, c)})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    tab = load_all()
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    tab.to_csv(os.path.join(HERE, 'results', 'per_seed.csv'), index=False)
    summ = tab.groupby('protocol')[NOISE + ['noise_avg']].agg(['mean', 'std']).round(2)
    summ['n_seeds'] = tab.groupby('protocol').size()
    print(summ.to_string())
    comps = [('mixed_noise', 'mixed_15'), ('seq_GSI', 'independent'), ('seq_ISG', 'independent'),
             ('mixed_noise', 'independent'), ('mixed_15', 'independent'), ('seq_GSI', 'seq_ISG'),
             ('seq_GSI', 'mixed_noise')]
    pr = pd.concat([paired(tab, a, b) for a, b in comps], ignore_index=True).round(2)
    pr.to_csv(os.path.join(HERE, 'results', 'paired.csv'), index=False)
    print(pr.to_string())
    for proto in ('independent', 'seq_GSI', 'mixed_noise'):
        f = f'{proto}_fp32'
        if (tab.protocol == f).any() and ((tab.protocol == proto) & (tab.seed == 0)).any():
            a = tab[(tab.protocol == f)].iloc[0].noise_avg
            b = tab[(tab.protocol == proto) & (tab.seed == 0)].iloc[0].noise_avg
            print(f'fp32 − fp16 seed 0, {proto}: {a - b:+.2f}')
