"""Tables over the probe logs (pure: no GPU, no side effects). One MechData per dataset, MechReport across datasets.

    from mech_analysis import MechReport
    r = MechReport()                  # every dataset whose probe log exists (results/ or smoke/ via results_dir)
    r.overview(); r.sanity(); r.arm_table(); r.verdicts()
    r.memory_purity(); r.shares(); r.composition(); r.cos_table(); r.cos_parts(); r.stream(); r.mediation(); r.dlogp()

Conventions: accuracy is domain-averaged (mean of per-domain accuracies); counts are pooled images. "zero-shot right /
wrong" splits by the prediction Ramen filed the image under. Shares are per-image normalised weight shares, averaged
over images (each image counts once). Everything that uses true labels is an ORACLE measurement.
"""
import os
import sys

import numpy as np
import pandas as pd

from mech_configs import COMPOSITION_SETS, DATASETS, DPA_DIR, ORDER, PARTS, RESULTS_DIR, THRESH
from mech_experiment import MechExperiment, domain_avg

ZS_SPLIT = {True: 'zero-shot right', False: 'zero-shot wrong'}
# Disjoint weight categories of an active set (sum to 1 per image)
COMPOSITION = ('own entry', 'same label, true queue', 'same label, misfiled', 'other label, zero-shot queue',
               'other label, elsewhere')


def count_pct(n, N):
    return f'{int(n):,} of {int(N):,} ({n / N:.1%})' if N else '0 of 0'


class MechData:
    """One dataset's probe log as per-image arrays in stream order."""

    def __init__(self, dataset, results_dir=RESULTS_DIR, n_per_domain=None):
        self.dataset = dataset
        self.label = DATASETS[dataset]['label']
        self.e = MechExperiment(dataset, results_dir=results_dir, n_per_domain=n_per_domain)
        self.L = self.e.log()
        self.arms = [str(a) for a in self.L['arms']]
        ramen = self.e.frame_of('Ramen')
        self.dom = ramen['domain'].to_numpy()
        self.pos = ramen['position'].to_numpy()
        self.y = self.L['label'].astype(int)
        self.zs = self.L['zs_pred'].astype(int)
        self.zs_ok = self.zs == self.y
        self.n = len(self.y)

    def pred(self, arm):
        return self.L['pred'][:, self.arms.index(arm)].astype(int)

    def ok(self, arm):
        return self.pred(arm) == self.y

    def acc(self, arm):
        return domain_avg(self.ok(arm), self.dom)

    def col(self, key, arm=None):
        return self.L[key][:, self.arms.index(arm)] if arm else self.L[key]

    def share(self, s, g):
        return self.L[f'{s}__{g}']

    @property
    def gain(self):
        return self.acc('dino_cm') - self.acc('ramen')

    def composition(self, s):
        """(n, 5) disjoint weight shares of active set s, in COMPOSITION order."""
        own, same_t, same_m, zso = (self.share(s, g) for g in ('self', 'same_in_trueq', 'same_misfiled', 'zsq_other'))
        rest = np.clip(1 - own - same_t - same_m - zso, 0, None)
        return np.stack([own, same_t, same_m, zso, rest], axis=1)


class MechReport:
    def __init__(self, datasets=ORDER, results_dir=RESULTS_DIR, n_per_domain=None):
        self.d = {}
        for k in datasets:
            e = MechExperiment(k, results_dir=results_dir, n_per_domain=n_per_domain)
            if os.path.exists(e.npz_path()):
                self.d[k] = MechData(k, results_dir, n_per_domain)
        self.floors = self._floors() if n_per_domain is None else {}

    def _floors(self):
        """Verdict floor per dataset from 2026-12-12_dino_push_all (max of this server's and the 3090 floor)."""
        sys.path.insert(0, DPA_DIR)
        from dpa_harness import AllDataset
        out = {}
        for k in self.d:
            try:
                out[k] = AllDataset(k).floor
            except Exception:  # noqa: BLE001  (missing seeds -> no floor)
                out[k] = np.nan
        return out

    # ------------------------------------------------------------------ data and checks
    def overview(self):
        rows = []
        for k, m in self.d.items():
            zs_r, ra, cm = m.zs_ok.sum(), m.ok('ramen').sum(), m.ok('dino_cm').sum()
            rows.append({'Dataset': m.label, 'Images': f'{m.n:,}', 'Domains': len(np.unique(m.dom)),
                         'Classes in stream': len(np.unique(m.y)), 'Model': DATASETS[k]['model'],
                         'Zero-shot right': count_pct(zs_r, m.n), 'Ramen right': count_pct(ra, m.n),
                         'dino_cm right': count_pct(cm, m.n),
                         'Ramen acc %': m.acc('ramen'), 'dino_cm acc %': m.acc('dino_cm'), 'G (pts)': m.gain,
                         'floor': self.floors.get(k, np.nan)})
        return pd.DataFrame(rows)

    def sanity(self):
        rows = []
        for k, m in self.d.items():
            out, n = m.e.sanity()
            rows += [dict(Dataset=m.label, check=c, same=count_pct(v, n), ok=v == n) for c, v in out.items()]
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ accuracy of the arms
    def arm_table(self):
        rows = []
        for k, m in self.d.items():
            r_ok, G = m.ok('ramen'), m.gain
            for a in m.arms:
                ok = m.ok(a)
                d = m.acc(a) - m.acc('ramen')
                rows.append(dict(Dataset=m.label, arm=a, acc=m.acc(a), vs_ramen=d, share_of_G=d / G if G else np.nan,
                                 fixed_vs_ramen=int((ok & ~r_ok).sum()), broken_vs_ramen=int((~ok & r_ok).sum()),
                                 net_images=int(ok.sum() - r_ok.sum())))
        return pd.DataFrame(rows)

    def verdicts(self):
        """Pre-registered M1-M3 per dataset (README). No verdict where G is below the floor."""
        t = self.arm_table().set_index(['Dataset', 'arm'])['share_of_G']
        rows = []
        for k, m in self.d.items():
            f = lambda a: t[(m.label, a)]  # noqa: E731
            notrue, flat, rand = f('oracle_cm_notrue'), f('oracle_trueq_flat'), f('oracle_randq_flat')
            m1, m2, m3 = notrue < THRESH['necessary'], flat >= THRESH['sufficient'], rand < THRESH['control']
            fl = self.floors.get(k, np.nan)
            if m.gain <= 0 or (not np.isnan(fl) and m.gain <= fl):
                v = 'no verdict (G below floor)'
            elif m1 and m2 and m3:
                v = 'true-queue selection'
            elif notrue >= THRESH['else_']:
                v = 'something else'
            else:
                v = 'mixed'
            rows.append(dict(Dataset=m.label, G=m.gain, floor=fl, notrue_keeps=notrue, M1=m1, trueq_flat_recovers=flat,
                             M2=m2, randq_flat_gains=rand, M3=m3, verdict=v))
        return pd.DataFrame(rows)

    def split_gain(self, arms=('dino_cm', 'cm_clipret', 'dino_search', 'cm_noself', 'cm_nozsq', 'oracle_cm_notrue',
                               'oracle_trueq_flat', 'oracle_randq_flat')):
        """Net images vs ramen, split by zero-shot right / wrong (pooled counts)."""
        rows = []
        for k, m in self.d.items():
            r_ok = m.ok('ramen')
            for zok in (False, True):
                sel = m.zs_ok == zok
                for a in arms:
                    ok = m.ok(a)
                    rows.append(dict(Dataset=m.label, split=ZS_SPLIT[zok], images=int(sel.sum()), arm=a,
                                     fixed=int((ok & ~r_ok & sel).sum()), broken=int((~ok & r_ok & sel).sum()),
                                     net=int((ok & sel).sum() - (r_ok & sel).sum())))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ purity
    def memory_purity(self):
        """The memory itself (same for every arm): stored entries filed under their true label, over the stream."""
        rows = []
        for k, m in self.d.items():
            st, cl = m.L['mem_stored'].astype(float), m.L['mem_clean'].astype(float)
            last = len(st) - 1
            rows.append(dict(Dataset=m.label, batches=len(st), stored_end=int(st[last]),
                             clean_end=count_pct(cl[last], st[last]), clean_mean_over_stream=np.mean(cl / st)))
        return pd.DataFrame(rows)

    def shares(self, groups=('trueq', 'zsq', 'self', 'same', 'same_in_trueq', 'same_misfiled', 'clean', 'twin',
                             'samedom', 'neff', 'n_same')):
        """Mean per-image share of each group, per active set, split by zero-shot right / wrong."""
        rows = []
        for k, m in self.d.items():
            for zok in (False, True):
                sel = m.zs_ok == zok
                for s in COMPOSITION_SETS:
                    rows.append(dict(Dataset=m.label, split=ZS_SPLIT[zok], images=int(sel.sum()), set=s,
                                     **{g: float(np.mean(m.share(s, g)[sel])) for g in groups}))
        return pd.DataFrame(rows)

    def composition(self, sets=('ramen', 'dino_cm')):
        rows = []
        for k, m in self.d.items():
            for zok in (False, True):
                sel = m.zs_ok == zok
                for s in sets:
                    c = m.composition(s)[sel].mean(0)
                    rows.append(dict(Dataset=m.label, split=ZS_SPLIT[zok], set=s, **dict(zip(COMPOSITION, c))))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ gradient alignment
    def cos_table(self, stat='mean'):
        """cos(update, g_CE) and cos(sign update, g_CE) per arm, split by zero-shot right / wrong."""
        f = np.mean if stat == 'mean' else np.median
        rows = []
        for k, m in self.d.items():
            for zok in (False, True):
                sel = m.zs_ok == zok
                for a in m.arms:
                    rows.append(dict(Dataset=m.label, split=ZS_SPLIT[zok], arm=a, cos_u=f(m.col('cos_u', a)[sel]),
                                     cos_s=f(m.col('cos_s', a)[sel]), pos_cos_s=count_pct((m.col('cos_s', a)[sel] > 0).sum(), sel.sum())))
        return pd.DataFrame(rows)

    def cos_parts(self):
        """Additive parts of mean cos(update, g_CE): own entry, same-label entries, other-label zero-shot queue, rest."""
        rows = []
        for k, m in self.d.items():
            for zok in (False, True):
                sel = m.zs_ok == zok
                for s in ('ramen', 'dino_cm'):
                    total = m.col('cos_u', s)[sel]
                    parts = {p: m.share(s, f'part_{p}')[sel] for p in PARTS}
                    rows.append(dict(Dataset=m.label, split=ZS_SPLIT[zok], set=s, total=total.mean(),
                                     **{p: v.mean() for p, v in parts.items()},
                                     rest=(total - sum(parts.values())).mean()))
        return pd.DataFrame(rows)

    def stream(self, bins=10):
        """Per stream decile: accuracy, mean cos(sign update, g_CE), true-queue and same-label shares, ramen vs dino_cm."""
        rows = []
        for k, m in self.d.items():
            b = np.minimum((m.pos * bins) // m.n, bins - 1)
            for zok in (False, True):
                for i in range(bins):
                    sel = (b == i) & (m.zs_ok == zok)
                    row = dict(Dataset=m.label, split=ZS_SPLIT[zok], decile=i + 1, images=int(sel.sum()))
                    for s in ('ramen', 'dino_cm'):
                        row[f'acc_{s}'] = 100 * m.ok(s)[sel].mean()
                        row[f'cos_s_{s}'] = m.col('cos_s', s)[sel].mean()
                        row[f'trueq_{s}'] = m.share(s, 'trueq')[sel].mean()
                        row[f'same_{s}'] = m.share(s, 'same')[sel].mean()
                    row['cos_ramen_cm'] = m.L['cos_ramen_cm'][sel].mean()
                    rows.append(row)
        return pd.DataFrame(rows)

    def mediation(self, key='same', q=5):
        """Zero-shot-wrong images: dino_cm fixed / broken vs ramen by quintile of the change in `key` share."""
        rows = []
        for k, m in self.d.items():
            sel = ~m.zs_ok
            delta = (m.share('dino_cm', key) - m.share('ramen', key))[sel]
            r_ok, c_ok = m.ok('ramen')[sel], m.ok('dino_cm')[sel]
            edges = np.unique(np.quantile(delta, np.linspace(0, 1, q + 1)))
            idx = np.clip(np.searchsorted(edges, delta, side='right') - 1, 0, len(edges) - 2)
            for i in range(len(edges) - 1):
                s = idx == i
                rows.append(dict(Dataset=m.label, key=key, bin=i + 1, lo=edges[i], hi=edges[i + 1], images=int(s.sum()),
                                 fixed=int((c_ok & ~r_ok & s).sum()), broken=int((~c_ok & r_ok & s).sum()),
                                 fixed_rate=(c_ok & ~r_ok & s).sum() / max(s.sum(), 1),
                                 broken_rate=(~c_ok & r_ok & s).sum() / max(s.sum(), 1),
                                 cos_s_change=(m.col('cos_s', 'dino_cm') - m.col('cos_s', 'ramen'))[sel][s].mean()))
        return pd.DataFrame(rows)

    def dlogp(self):
        """Mean change of log p(true) and of the margin log p(true) - log p(zero-shot class) from the step, per arm."""
        rows = []
        for k, m in self.d.items():
            for zok in (False, True):
                sel = m.zs_ok == zok
                for a in m.arms:
                    lt, lz = m.col('lp_true', a)[sel], m.col('lp_zsc', a)[sel]
                    rows.append(dict(Dataset=m.label, split=ZS_SPLIT[zok], arm=a,
                                     dlogp_true=(lt - m.L['lp_true_zs'][sel]).mean(),
                                     dmargin=((lt - lz) - (m.L['lp_true_zs'] - m.L['lp_zsc_zs'])[sel]).mean()))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ concentration (added after the full runs)
    def cos_spread(self, pct=(10, 50, 90, 99)):
        """Zero-shot-wrong images: percentiles and std of cos(sign update, g_CE), ramen vs dino_cm.
        A mean near zero can hide a wider, two-sided distribution: this shows the spread."""
        rows = []
        for k, m in self.d.items():
            w = ~m.zs_ok
            for s in ('ramen', 'dino_cm'):
                c = m.col('cos_s', s)[w]
                row = dict(Dataset=m.label, set=s, images=int(w.sum()), mean=c.mean(), std=c.std())
                row.update({f'p{p}': v for p, v in zip(pct, np.percentile(c, pct))})
                rows.append(row)
        return pd.DataFrame(rows)

    def cos_by_outcome(self):
        """Zero-shot-wrong images split by dino_cm vs ramen outcome: mean cos_s of each, dino_cm's true / zs queue weight."""
        rows = []
        for k, m in self.d.items():
            w = ~m.zs_ok
            r_ok, c_ok = m.ok('ramen')[w], m.ok('dino_cm')[w]
            groups = {'fixed by dino_cm': c_ok & ~r_ok, 'broken by dino_cm': ~c_ok & r_ok,
                      'both right': c_ok & r_ok, 'both wrong': ~c_ok & ~r_ok}
            for g, s in groups.items():
                rows.append(dict(Dataset=m.label, group=g, images=count_pct(s.sum(), w.sum()),
                                 cos_s_ramen=m.col('cos_s', 'ramen')[w][s].mean(),
                                 cos_s_dino_cm=m.col('cos_s', 'dino_cm')[w][s].mean(),
                                 trueq_w_cm=m.share('dino_cm', 'trueq')[w][s].mean(),
                                 zsq_w_cm=m.share('dino_cm', 'zsq')[w][s].mean()))
        return pd.DataFrame(rows)

    def dominant_queue(self, t=0.5):
        """Zero-shot-wrong images by which queue holds more than t of dino_cm's weight: accuracy of ramen and dino_cm."""
        rows = []
        for k, m in self.d.items():
            w = ~m.zs_ok
            tw, zw = m.share('dino_cm', 'trueq')[w], m.share('dino_cm', 'zsq')[w]
            r_ok, c_ok = m.ok('ramen')[w], m.ok('dino_cm')[w]
            for g, s in ((f'true queue > {t}', tw > t), (f'zero-shot queue > {t}', zw > t),
                         ('neither', (tw <= t) & (zw <= t))):
                rows.append(dict(Dataset=m.label, dominant=g, images=count_pct(s.sum(), w.sum()),
                                 ramen_right=count_pct((r_ok & s).sum(), s.sum()),
                                 dino_cm_right=count_pct((c_ok & s).sum(), s.sum()),
                                 net=int((c_ok & s).sum() - (r_ok & s).sum()),
                                 cos_s_ramen=m.col('cos_s', 'ramen')[w][s].mean() if s.any() else np.nan,
                                 cos_s_dino_cm=m.col('cos_s', 'dino_cm')[w][s].mean() if s.any() else np.nan))
        return pd.DataFrame(rows)
