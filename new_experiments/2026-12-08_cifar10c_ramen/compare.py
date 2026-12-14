"""Compare this server's CIFAR-10-C runs (./results) with the cached runs in new_experiments/results.

    python compare.py
Prints domain-averaged accuracy per seed (new vs cached), per-sample prediction agreement,
the noise floor 2*(max-min) over seeds 0-4, and per-corruption accuracy for seed 0.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(os.path.dirname(HERE), 'results')
NEW = os.path.join(HERE, 'results')
fn = lambda s, a: f'CIFAR10C_clip_vitbase32_mixed_nall_bs100_s{s}_{a}.pkl'
key = ['domain_idx', 'sample_idx']


def dacc(df):
    return 100 * df.groupby('domain').correct.mean().mean()


rows = []
for s in range(5):
    for a in ('NoAdapt', 'Ramen'):
        p_new = os.path.join(NEW, fn(s, a))
        if not os.path.exists(p_new):
            continue
        new, old = pd.read_pickle(p_new), pd.read_pickle(os.path.join(OLD, fn(s, a)))
        m = new.merge(old, on=key, suffixes=('_new', '_old'))
        same = int((m.pred_new == m.pred_old).sum())
        same_order = int((new[key].values == old[key].values).all(axis=1).sum())
        rows.append(dict(seed=s, method=a, new=round(dacc(new), 2), cached=round(dacc(old), 2),
                         diff=round(dacc(new) - dacc(old), 2), n=len(new),
                         same_pred=f'{same:,} of {len(m):,} ({100 * same / len(m):.2f}%)',
                         same_stream_pos=f'{same_order:,} of {len(new):,}'))
t = pd.DataFrame(rows)
print(t.to_string(index=False))

for a in ('Ramen',):
    for col in ('new', 'cached'):
        v = t[t.method == a][col]
        if len(v) == 5:
            print(f'{a} {col}: mean {v.mean():.2f}, range {v.min():.2f}-{v.max():.2f}, '
                  f'noise floor 2*(max-min) = {2 * (v.max() - v.min()):.2f}')

p0 = os.path.join(NEW, fn(0, 'Ramen'))
if os.path.exists(p0):
    per = pd.DataFrame({f'{a}_{w}': 100 * pd.read_pickle(os.path.join(d, fn(0, a))).groupby('domain', sort=False).correct.mean()
                        for a in ('NoAdapt', 'Ramen') for w, d in (('new', NEW), ('cached', OLD))
                        if os.path.exists(os.path.join(d, fn(0, a)))}).round(2)
    print('\nseed 0 per corruption:\n', per.to_string())
