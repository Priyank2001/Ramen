"""
Tables for the DINO-keys experiment, computed from cached runs only (no GPU, no side effects).

    from dk_experiment import DinoKeysExperiment
    from analysis import RUNS, data_table, per_domain, true_share_table, share_by_outcome, share_over_stream
    e = DinoKeysExperiment('DomainNet', seed=0); [e.run(n) for n in RUNS if e.is_cached(n)]
    data_table(e)                    # images, NoAdapt / Ramen correct per domain
    per_domain(e, runs)              # accuracy per domain, and minus Ramen
    true_share_table(e, runs)        # share of retrieval weight on same-true-label entries, by domain
"""
import numpy as np
import pandas as pd

RUNS = ['dk_off', 'dk_dino', 'dk_dino_search', 'dk_dino_weight', 'dk_dino_bmatch', 'dk_clip_bsharp', 'dk_clip_b10']
LABELS = {'dk_off': 'CLIP / CLIP (= Ramen)', 'dk_dino': 'DINO / DINO', 'dk_dino_search': 'DINO search / CLIP weight',
          'dk_dino_weight': 'CLIP search / DINO weight', 'dk_dino_bmatch': 'DINO / DINO, β matched',
          'dk_clip_bsharp': 'CLIP / CLIP, β 6.86 (control)', 'dk_clip_b10': 'CLIP / CLIP, β 10 (control)'}


def fmt(n, total):
    return f'{n:,} of {total:,} ({n / total:.1%})'


def available(e, runs):
    return [r for r in runs if r in e.results]


def data_table(e):
    al = e.aligned(['NoAdapt', 'Ramen'])
    rows = []
    for d, g in al.groupby('domain', observed=True):
        n = len(g)
        na, ra = int((g['NoAdapt'] == g['label']).sum()), int((g['Ramen'] == g['label']).sum())
        rows.append(dict(domain=d, images=n, NoAdapt_correct=fmt(na, n), Ramen_correct=fmt(ra, n),
                         NoAdapt_wrong=n - na))
    n = len(al)
    na, ra = int((al['NoAdapt'] == al['label']).sum()), int((al['Ramen'] == al['label']).sum())
    rows.append(dict(domain='all (pooled)', images=n, NoAdapt_correct=fmt(na, n), Ramen_correct=fmt(ra, n),
                     NoAdapt_wrong=n - na))
    return pd.DataFrame(rows).set_index('domain')


def per_domain(e, runs):
    """Accuracy (%) per domain for each run, plus a 'domain average' row; second frame = minus Ramen."""
    al = e.aligned(['Ramen', *runs])
    acc = pd.DataFrame({r: (al[r] == al['label']).groupby(al['domain'], observed=True).mean() * 100
                        for r in ['Ramen', *runs]})
    acc.loc['domain average'] = acc.mean()
    return acc, acc[runs].sub(acc['Ramen'], axis=0)


def per_domain_images(e, runs):
    """Correct images minus Ramen's, per domain."""
    al = e.aligned(['Ramen', *runs])
    ok_r = al['Ramen'] == al['label']
    return pd.DataFrame({r: ((al[r] == al['label']).astype(int) - ok_r.astype(int))
                        .groupby(al['domain'], observed=True).sum() for r in runs})


def _stream(e, name):
    df = e.results[name].sort_values('position').reset_index(drop=True)
    for key in ('true_share', 'mean_weight_dist', 'mean_search_dist', 'total_weight'):
        df[key] = e.stat(name, key)
    return df


def true_share_table(e, runs):
    """Mean share of a sample's retrieval weight on entries with its own true label (ORACLE diagnostic)."""
    out = {}
    for r in runs:
        df = _stream(e, r)
        s = df.groupby('domain', observed=True)['true_share'].mean()
        s['all (pooled)'] = df['true_share'].mean()
        out[r] = s
    return pd.DataFrame(out)


def share_by_outcome(e, runs):
    """Mean true_share split by whether the zero-shot (NoAdapt) prediction was right, with counts."""
    al = e.aligned(['NoAdapt', *runs])
    zs_ok = (al['NoAdapt'] == al['label']).to_numpy()
    rows = []
    for r in runs:
        ts = _stream(e, r)['true_share'].to_numpy()
        for name, m in (('zero-shot right', zs_ok), ('zero-shot wrong', ~zs_ok)):
            rows.append(dict(run=r, group=name, images=int(m.sum()), true_share=float(ts[m].mean())))
    return pd.DataFrame(rows).pivot(index='group', columns='run', values='true_share'), \
        pd.DataFrame(rows).groupby('group')['images'].first()


def share_over_stream(e, runs, window=20_000):
    """Rolling mean of true_share over stream position (one column per run)."""
    return pd.DataFrame({r: _stream(e, r)['true_share'].rolling(window, min_periods=window // 4).mean()
                         for r in runs})


def distance_table(e, runs):
    """Mean retrieved distance in the search space and in the weight space, and mean total weight per query."""
    rows = []
    for r in runs:
        df = _stream(e, r)
        s = e.stats[r]
        rows.append(dict(run=r, search=s['search_space'], weight=s['weight_space'], beta=s['beta'],
                         search_dist=df['mean_search_dist'].mean(), weight_dist=df['mean_weight_dist'].mean(),
                         total_weight=df['total_weight'].mean()))
    return pd.DataFrame(rows).set_index('run')


def flips_vs_ramen(e, runs):
    """Per run and domain: images fixed (Ramen wrong -> run right) and broken (Ramen right -> run wrong)."""
    al = e.aligned(['Ramen', *runs])
    ok_r = al['Ramen'] == al['label']
    rows = []
    for r in runs:
        ok = al[r] == al['label']
        for d, idx in al.groupby('domain', observed=True).groups.items():
            rows.append(dict(run=r, domain=d, fixed=int((ok[idx] & ~ok_r[idx]).sum()),
                             broken=int((~ok[idx] & ok_r[idx]).sum()), images=len(idx)))
    return pd.DataFrame(rows)


def self_decomposition(e, runs, mask_run='dk_off'):
    """
    Split the retrieval weight into the query's own entry and everything else (ORACLE diagnostic: uses labels).

    Ramen writes each image into its queue before retrieval, so an image that was written retrieves itself; that
    entry always carries the right label. But with fp16 priorities (Ramen's default) full queues stop accepting
    images after 65,520 inserts, so most images late in the stream are never written and cannot retrieve
    themselves (DomainNet seed 0: 168,423 of 596,006 written, 28.3%). Whether an image is written depends only on
    its CLIP zero-shot class and arrival order, which are identical in every variant here.

    Runs started after the self logging was added (dk_off, dk_dino_search) log the self weight exactly. For the
    others it is reconstructed as exp(-H_i) * written_i, with H_i the NoAdapt entropy and written_i taken from
    `mask_run`'s log; the self distance is 0 in DINO weight space, so this is exact up to fp16 entropy rounding.
    Returns per-sample self_share = w_self / w and true_share_others = (w_true - w_self) / (w - w_self).
    """
    zs = e.results['NoAdapt'].sort_values('position').reset_index(drop=True)
    written = e.stat(mask_run, 'self_weight') > 0
    w_self_rec = np.exp(-zs['entropy'].to_numpy()) * written
    out = {}
    for r in runs:
        df = _stream(e, r)
        exact = 'self_weight' in e.stats[r] and len(e.stats[r]['self_weight']) > 0
        w_self = e.stat(r, 'self_weight').astype(np.float64) if exact else w_self_rec
        w = df['total_weight'].to_numpy().astype(np.float64)
        w_true = df['true_share'].to_numpy() * w
        w_self = np.minimum(w_self, w_true)            # the own entry is part of the same-label weight
        out[r] = pd.DataFrame({'domain': df['domain'], 'written': written, 'self_share': w_self / w,
                               'true_share': df['true_share'],
                               'true_share_others': (w_true - w_self) / np.clip(w - w_self, 1e-12, None)})
        out[r].attrs['self_weight'] = 'logged' if exact else 'reconstructed'
    return out


def self_table(e, runs):
    dec = self_decomposition(e, runs)
    rows = []
    for r, d in dec.items():
        wr = d['written']
        rows.append(dict(run=r, self_weight=d.attrs['self_weight'], self_share=d['self_share'].mean(),
                         self_share_written=d.loc[wr, 'self_share'].mean(),
                         true_share=d['true_share'].mean(), true_share_others=d['true_share_others'].mean(),
                         true_share_others_unwritten=d.loc[~wr, 'true_share_others'].mean(), images=len(d)))
    return pd.DataFrame(rows).set_index('run')


def gain_by_written(e, runs, mask_run='dk_off'):
    """Net correct images vs Ramen, split by whether the image was written to memory (so could retrieve itself)."""
    written = self_decomposition(e, [mask_run], mask_run)[mask_run]['written'].to_numpy()
    al = e.aligned(['Ramen', *runs])
    ok_r = (al['Ramen'] == al['label']).to_numpy()
    rows = []
    for r in runs:
        ok = (al[r] == al['label']).to_numpy()
        for name, m in (('written (own entry in memory)', written), ('not written (fp16 freeze)', ~written)):
            rows.append(dict(run=r, group=name, images=int(m.sum()), net_vs_ramen=int(ok[m].sum() - ok_r[m].sum()),
                             pooled_pts=100 * (ok[m].mean() - ok_r[m].mean())))
    return pd.DataFrame(rows)


def written_over_stream(e, mask_run='dk_off', edges=(0, 65_520, 100_000, 200_000, None)):
    """How many images were written to memory, by stream segment (fp16 priorities freeze full queues)."""
    w = e.stat(mask_run, 'self_weight') > 0
    edges = [x if x is not None else len(w) for x in edges]
    return pd.DataFrame([dict(positions=f'{a:,}–{b:,}', images=b - a, written=fmt(int(w[a:b].sum()), b - a))
                         for a, b in zip(edges[:-1], edges[1:])]).set_index('positions')
