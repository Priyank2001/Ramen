"""
Tables over the cached RamenPurity runs (no GPU). One row per test image, true labels used to DESCRIBE only.

    runs = {s: PurityRun(s) for s in SEEDS}
    runs[0].frame                                  # per-image: outcome groups + purity columns
    by_outcome(runs, METRICS)                      # mean ± std per Ramen outcome, per seed and over seeds
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), 'results')
PREFIX = 'ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s{seed}_'

# column -> plain description; f_* are fractions of the active set's ENTRIES, w_* fractions of its WEIGHT
METRICS = {
    'f_match_ns': 'entries with the query\'s true label (own entry excluded), fraction of entries',
    'w_match_ns': 'entries with the query\'s true label (own entry excluded), share of weight',
    'f_clean_ns': 'entries correctly filed (zs_j = y_j, own entry excluded), fraction of entries',
    'w_clean_ns': 'entries correctly filed (own entry excluded), share of weight',
}
OUTCOMES = ['Ramen wrong', 'Ramen right', 'all']
TRANSITIONS = ['fixed', 'broken', 'both right', 'both wrong']


class PurityRun:
    """One seed: the Ramen-equal RamenPurity run, its purity log, and the zero-shot prediction (= filed class)."""

    def __init__(self, seed, run='purity_ramen'):
        p = os.path.join(RESULTS, PREFIX.format(seed=seed))
        df = pd.read_pickle(p + run + '.pkl')
        stats = pd.read_pickle(p + run + '_stats.pkl')
        P = {k: np.concatenate([b[k] for b in stats['purity']]) for k in stats['purity'][0]}
        self.seed = seed
        self.support_ids = np.concatenate(stats['support_ids'])
        self.support_w = np.concatenate(stats['support_weight'])
        self.match_ids = P.pop('match_ids')
        df = df.copy()
        df['zs_pred'] = np.concatenate(stats['filed_as'])
        df['zs_correct'] = df.zs_pred == df.label
        df['outcome'] = np.where(df.correct, 'Ramen right', 'Ramen wrong')
        df['transition'] = np.select(
            [~df.zs_correct & df.correct, df.zs_correct & ~df.correct, df.zs_correct & df.correct],
            ['fixed', 'broken', 'both right'], 'both wrong')
        for k, v in P.items():
            df[k] = v
        n, n_ns = df.n_active.astype(float), (df.n_active - 1).clip(lower=1).astype(float)
        df['f_match'] = df.n_match / n
        df['f_match_ns'] = df.n_match_ns / n_ns
        df['f_clean'] = df.n_clean / n
        df['f_clean_ns'] = df.n_clean_ns / n_ns
        df['any_match_ns'] = df.n_match_ns > 0
        # ImageNet-C repeats each of 5,000 photos in all 15 corruptions (same sample_idx): of the same-label entries,
        # how many are the SAME PHOTO under another corruption? Exact when n_match_ns <= 4 (all of them are in
        # match_ids, the top-4 by weight); `samephoto_exact` marks those images.
        ids = self.match_ids
        listed = ids >= 0
        same = listed & (df.sample_idx.to_numpy()[np.where(listed, ids, 0)] == df.sample_idx.to_numpy()[:, None])
        df['n_match_listed'] = listed.sum(1)
        df['n_samephoto'] = same.sum(1)
        df['samephoto_exact'] = df.n_match_ns <= ids.shape[1]
        df['any_match_other_photo'] = df.n_match_ns > df.n_samephoto  # exact on samephoto_exact rows
        df['entry_zs_right'] = df.zs_correct  # the query's own entry is correctly filed iff zero-shot is right
        self.frame = df

    @staticmethod
    def exists(seed, run='purity_ramen'):
        return os.path.exists(os.path.join(RESULTS, PREFIX.format(seed=seed) + run + '_stats.pkl'))

    def check_against_ramen(self):
        ramen = pd.read_pickle(os.path.join(RESULTS, PREFIX.format(seed=self.seed) + 'Ramen.pkl'))
        same = int((ramen.pred.to_numpy() == self.frame.pred.to_numpy()).sum())
        return same, len(ramen)


def _groups(df, by, order):
    return [(g, df[df[by] == g]) for g in order if g != 'all'] + ([('all', df)] if 'all' in order else [])


def by_group(runs, metrics, by='outcome', order=OUTCOMES):
    """Long table: seed x group x metric -> n images, per-image mean and std."""
    rows = []
    for s, r in runs.items():
        for g, d in _groups(r.frame, by, order):
            for m in metrics:
                rows.append(dict(seed=s, group=g, metric=m, n=len(d), mean=d[m].mean(), std=d[m].std()))
    return pd.DataFrame(rows)


def summary(long, digits=3, scale=100):
    """Per group x metric: images (seed 0 count), mean over seeds of the per-image mean ± std over seeds,
    and the per-image std (averaged over seeds). Values in percent."""
    g = long.groupby(['group', 'metric'], sort=False)
    out = pd.DataFrame({
        'images (mean over seeds)': g.n.mean().round(0).astype(int),
        'mean %': (g['mean'].mean() * scale).round(digits),
        '± std over 5 seeds': (g['mean'].std() * scale).round(digits),
        'per-image std %': (g['std'].mean() * scale).round(digits),
    })
    return out


PARTS = ['own entry', 'same label as query', 'other label, correctly filed', 'other label, misfiled']


def composition(df):
    """Per image: the active set's weight split into 4 disjoint parts (rows sum to 1)."""
    other = 1 - df.self_w  # the *_ns shares are renormalised over the non-own weight
    same = df.w_match_ns * other
    other_clean = (df.w_clean_ns - df.w_match_clean_ns) * other
    return pd.DataFrame({PARTS[0]: df.self_w, PARTS[1]: same, PARTS[2]: other_clean,
                         PARTS[3]: other - same - other_clean})


def composition_by(runs, by='outcome', order=OUTCOMES):
    """Mean weight composition per group, averaged over seeds (and its std over seeds)."""
    per_seed = pd.concat([composition(d).mean().rename((s, g))
                          for s, r in runs.items() for g, d in _groups(r.frame, by, order)], axis=1).T
    per_seed.index = pd.MultiIndex.from_tuples(per_seed.index, names=['seed', 'group'])
    g = per_seed.groupby(level='group', sort=False)
    return g.mean().reindex(order), g.std().reindex(order)


def accuracy_by(runs, col, by_values=(False, True)):
    """Ramen accuracy and zero-shot accuracy split by a boolean column, per seed (counts kept)."""
    rows = []
    for s, r in runs.items():
        d = r.frame
        for v in by_values:
            x = d[d[col] == v]
            rows.append(dict(seed=s, **{col: v}, images=len(x), ramen_correct=int(x.correct.sum()),
                             zs_correct=int(x.zs_correct.sum())))
    t = pd.DataFrame(rows)
    t['Ramen acc %'] = 100 * t.ramen_correct / t.images
    t['zero-shot acc %'] = 100 * t.zs_correct / t.images
    return t


def stream_profile(df, metric, n_bins=30):
    """Mean of `metric` per stream bin, separately for Ramen-right and Ramen-wrong queries."""
    bins = pd.cut(df.position, n_bins, labels=False)
    t = df.groupby([bins, 'outcome'])[metric].mean().unstack()
    t.index = (t.index + 0.5) * len(df) / n_bins
    return t


def pick(df, transition, n=3, rng_seed=0, after=0.2):
    """n random images of one transition group from after the first `after` of the stream (memory warmed up)."""
    d = df[(df.transition == transition) & (df.position >= after * len(df))]
    return d.sample(n, random_state=rng_seed)


def within_domain_gap(runs, metrics):
    """Ramen right − Ramen wrong, computed inside each corruption and averaged over the 15 (removes the
    corruption-difficulty confound), next to the pooled gap. Points; per seed, then mean ± std over seeds."""
    rows = []
    for s, r in runs.items():
        d = r.frame
        for m in metrics:
            g = d.groupby(['domain', 'correct'], observed=True)[m].mean().unstack()
            diff = (g[True] - g[False]) * 100
            rows.append(dict(seed=s, metric=m, pooled=(d[d.correct][m].mean() - d[~d.correct][m].mean()) * 100,
                             within_corruption=diff.mean(), corruptions_positive=int((diff > 0).sum())))
    return pd.DataFrame(rows).groupby('metric')[['pooled', 'within_corruption', 'corruptions_positive']].agg(['mean', 'std'])


def true_queue_fix(runs):
    """Zero-shot-WRONG images only (their own entry is not in the true-class queue). Split by what the entry
    retrieved from the true-class queue is: no real member of the class / the same photo (other corruption) /
    a different photo of the class. The split by photo uses images with <= 4 same-label entries (all logged).
    Returns per-seed counts and Ramen's fix rate."""
    rows = []
    for s, r in runs.items():
        d, ids = r.frame, r.match_ids
        zs, si, lab = d.zs_pred.to_numpy(), d.sample_idx.to_numpy(), d.label.to_numpy()
        listed = ids >= 0
        idc = np.where(listed, ids, 0)
        same_photo_in_trueq = (listed & (zs[idc] == lab[:, None]) & (si[idc] == si[:, None])).any(1)
        zw = ~d.zs_correct.to_numpy()
        real = d.trueq_match.to_numpy() > 0
        exact = d.samephoto_exact.to_numpy()
        ok = d.correct.to_numpy()
        groups = {'no real member of the true class': zw & ~real,
                  'real member (all)': zw & real,
                  '... same photo, other corruption': zw & real & exact & same_photo_in_trueq,
                  '... different photo of the class': zw & real & exact & ~same_photo_in_trueq}
        for g, m in groups.items():
            rows.append(dict(seed=s, group=g, images=int(m.sum()), fixed=int(ok[m].sum()), fix_rate=100 * ok[m].mean()))
    t = pd.DataFrame(rows)
    return t.groupby('group', sort=False)[['images', 'fixed', 'fix_rate']].agg(['mean', 'std'])
