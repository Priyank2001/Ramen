"""
Describe the images Ramen breaks (zero-shot right -> Ramen wrong), seed 0, offline from cached runs.

Groups: broken = Z right & R wrong; fixed = Z wrong & R right; stable = both right.
Labels are used only to describe (no method). Outputs printed + tables/<ds>_*.csv.

Usage (from this folder):
    HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python describe.py [DATASET ...]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '..')
from confusion_shift import class_names, MODELS, RESULTS  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tables')


def pct(a, b):
    return f'{a:,} of {b:,} ({100 * a / max(b, 1):.1f}%)'


class BrokenProfile:
    def __init__(self, ds):
        base = os.path.join(RESULTS, f'{ds}_{MODELS[ds]}_mixed_nall_bs100_s0_')
        self.ds, self.names = ds, class_names(ds)
        self.z, self.r = pd.read_pickle(base + 'NoAdapt.pkl'), pd.read_pickle(base + 'Ramen.pkl')
        assert (self.z.label.values == self.r.label.values).all()
        self.p0 = np.load(base + 'NoAdapt_probs.npy', mmap_mode='r')
        self.p1 = np.load(base + 'Ramen_probs.npy', mmap_mode='r')
        self.f0 = np.load(base + 'NoAdapt_feats.npy', mmap_mode='r')
        assert (self.p0.argmax(1) == self.z.pred.values).mean() > 0.99
        y, zp, rp = self.z.label.values, self.z.pred.values, self.r.pred.values
        self.y, self.zp, self.rp = y, zp, rp
        zc, rc = zp == y, rp == y
        self.g = {'broken': zc & ~rc, 'fixed': ~zc & rc, 'stable': zc & rc}

    # ------------------------------------------------------------------ summaries for the notebook
    def summary(self):
        """Counts per group (pooled over the stream) and both accuracy conventions."""
        zc, rc = self.zp == self.y, self.rp == self.y
        dom = self.z.domain.astype(str).values
        dacc = lambda c: 100 * np.mean([c[dom == d].mean() for d in pd.unique(dom)])
        return dict(dataset=self.ds, images=len(self.y), classes=len(self.names), domains=len(pd.unique(dom)),
                    zs_acc_dom=dacc(zc), ramen_acc_dom=dacc(rc), zs_correct=int(zc.sum()), ramen_correct=int(rc.sum()),
                    both_right=int((zc & rc).sum()), fixed=int((~zc & rc).sum()), broken=int((zc & ~rc).sum()),
                    both_wrong=int((~zc & ~rc).sum()), changed=int((self.zp != self.rp).sum()))

    def top1(self, group, which='zs'):
        """Top-1 probability (zero-shot or Ramen) of every image in a group."""
        idx = np.where(self.g[group])[0]
        p = self.p0 if which == 'zs' else self.p1
        return np.asarray(p[idx]).max(1)

    def moves(self):
        """Every class move a -> b (zero-shot said a, Ramen says b, a != b): how often the truth was a (broken),
        b (fixed) or neither. Labels used only to describe."""
        fl = self.zp != self.rp
        t = pd.DataFrame({'a': self.zp[fl], 'b': self.rp[fl], 'y': self.y[fl]})
        t['broken'], t['fixed'] = t.y == t.a, t.y == t.b
        g = t.groupby(['a', 'b']).agg(n=('y', 'size'), broken=('broken', 'sum'), fixed=('fixed', 'sum')).reset_index()
        g['other_wrong'] = g.n - g.broken - g.fixed
        g['net'] = g.fixed - g.broken
        g['move'] = [f'{self.names[a]} → {self.names[b]}' for a, b in zip(g.a, g.b)]
        return g.sort_values('n', ascending=False)

    def move_split(self):
        """Where the broken images sit: in moves that fix more than they break, break more, or tie."""
        g = self.moves()
        out = dict(dataset=self.ds, moves=len(g), broken=int(g.broken.sum()))
        for k, m in [('net_positive', g.net > 0), ('tie', g.net == 0), ('net_negative', g.net < 0)]:
            out[f'broken_in_{k}'] = int(g.broken[m].sum())
            out[f'fixed_in_{k}'] = int(g.fixed[m].sum())
        return out

    # ------------------------------------------------------------------ parts
    def domains(self):
        d = self.z.domain.astype(str).values
        rows = []
        for dom in pd.unique(d):
            m = d == dom
            zr = (m & (self.zp == self.y)).sum()
            rows.append(dict(domain=dom, n=m.sum(), zs_right=zr, broken=(m & self.g['broken']).sum(),
                             fixed=(m & self.g['fixed']).sum()))
        t = pd.DataFrame(rows)
        t['break_rate_%'] = 100 * t.broken / t.zs_right
        t['fixed_per_broken'] = t.fixed / t.broken
        return t.sort_values('break_rate_%', ascending=False)

    def confidence(self):
        """Zero-shot confidence of each group; rank of Ramen's class in the zero-shot ranking."""
        rows = []
        for k, m in self.g.items():
            idx = np.where(m)[0]
            p0 = np.asarray(self.p0[idx]); p1 = np.asarray(self.p1[idx])
            s0 = np.sort(p0, 1)
            rank_r = (p0 > p0[np.arange(len(idx)), self.rp[idx]][:, None]).sum(1) + 1  # rank of Ramen's class under p0
            rows.append(dict(group=k, n=len(idx),
                             zs_conf_med=np.median(s0[:, -1]), zs_margin_med=np.median(s0[:, -1] - s0[:, -2]),
                             zs_conf_lt_0p5_pct=100 * (s0[:, -1] < .5).mean(),
                             ramen_conf_med=np.median(p1.max(1)),
                             ramen_class_was_zs_top2_pct=100 * (rank_r <= 2).mean(),
                             ramen_class_was_zs_top5_pct=100 * (rank_r <= 5).mean()))
        return pd.DataFrame(rows)

    def proto_cos(self):
        """Cosine between class prototypes (mean zero-shot image feature per TRUE class; description only)."""
        C = len(self.names)
        f = np.asarray(self.f0, dtype=np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        P = np.zeros((C, f.shape[1]), np.float32)
        np.add.at(P, self.y, f)
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        S = P @ P.T
        rng = np.random.default_rng(0)
        a, b = rng.integers(0, C, 20000), rng.integers(0, C, 20000)
        keep = a != b
        out = {'random_pair': np.median(S[a[keep], b[keep]])}
        for k in ('broken', 'fixed'):
            m = self.g[k]
            wrong = self.rp[m] if k == 'broken' else self.zp[m]  # the wrong class in each case
            out[k] = np.median(S[self.y[m], wrong])
            # how near the wrong class is among the true class's neighbours (1 = nearest)
            order = np.argsort(-S, 1)
            pos = np.argsort(order, 1)  # pos[c, c'] = rank of c' in c's list (0 = itself)
            out[k + '_nn_rank_med'] = np.median(pos[self.y[m], wrong])
        return out

    def destinations(self, top=8):
        m = self.g['broken']
        nb = m.sum()
        dest = pd.Series(self.rp[m]).value_counts()
        C = len(self.names)
        pred_share = np.bincount(self.rp, minlength=C) / len(self.rp)
        true_share = np.bincount(self.y, minlength=C) / len(self.y)
        t = pd.DataFrame({'class': [self.names[c] for c in dest.index[:top]], 'broken_into': dest.values[:top],
                          'ramen_overpredict_x': (pred_share / np.maximum(true_share, 1e-12))[dest.index[:top]]})
        k10 = max(1, round(0.1 * C))
        conc = dict(top10pct_classes_share=100 * dest.values[:k10].sum() / nb, n_classes=C)
        # how many broken images land in a class Ramen over-predicts (>1.5x true share)
        sink = pred_share / np.maximum(true_share, 1e-12) > 1.5
        conc['into_overpredicted_pct'] = 100 * sink[self.rp[m]].mean()
        conc['overpredicted_classes'] = int(sink.sum())
        return t, conc

    def sources(self, top=8):
        m = self.g['broken']
        zr = np.bincount(self.y[self.zp == self.y], minlength=len(self.names))
        b = np.bincount(self.y[m], minlength=len(self.names))
        f = np.bincount(self.y[self.g['fixed']], minlength=len(self.names))
        t = pd.DataFrame({'class': self.names, 'broken': b, 'fixed': f, 'zs_right': zr})
        t['break_rate_%'] = 100 * t.broken / np.maximum(t.zs_right, 1)
        return t.sort_values('broken', ascending=False).head(top)

    def pairs(self, top=10):
        m = self.g['broken']
        s = pd.Series(list(zip(self.y[m], self.rp[m]))).value_counts().head(top)
        rev = pd.Series(list(zip(self.y[self.g['fixed']], self.zp[self.g['fixed']]))).value_counts()
        return pd.DataFrame({'true -> ramen': [f'{self.names[a]} -> {self.names[b]}' for a, b in s.index],
                             'broken': s.values,
                             'fixed (zs said that, ramen fixed)': [rev.get((a, b), 0) for a, b in s.index]})

    def report(self):
        os.makedirs(OUT, exist_ok=True)
        N = len(self.y)
        print(f'\n#################### {self.ds}  ({N:,} images, {len(self.names)} classes)')
        print('broken', pct(self.g['broken'].sum(), N), '| fixed', pct(self.g['fixed'].sum(), N))
        for name, t in [('domains', self.domains()), ('confidence', self.confidence()),
                        ('sources', self.sources()), ('pairs', self.pairs())]:
            print(f'\n-- {name}'); print(t.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
            t.to_csv(os.path.join(OUT, f'{self.ds}_{name}.csv'), index=False)
        t, conc = self.destinations()
        print('\n-- destinations'); print(t.to_string(index=False, float_format=lambda x: f'{x:.2f}')); print(conc)
        t.to_csv(os.path.join(OUT, f'{self.ds}_destinations.csv'), index=False)
        print('\n-- prototype cosine true vs wrong class', {k: round(float(v), 3) for k, v in self.proto_cos().items()})


if __name__ == '__main__':
    for ds in sys.argv[1:] or list(MODELS):
        BrokenProfile(ds).report()
