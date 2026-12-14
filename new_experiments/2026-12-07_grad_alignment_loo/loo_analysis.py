"""
Pure tables comparing Ramen (the cached probe run `ga_probe`) with its leave-one-out version (`ga_probe_loo`) image by
image. The memory is the same in both runs (writing does not depend on adaptation), so the only difference per image
is the active set: own entry out, the zero-shot queue's next-nearest entry in.

    from loo_experiment import LOOExperiment
    from loo_analysis import LOOComparison
    c = LOOComparison(LOOExperiment('ImageNetC5K', 0))     # base='ga_probe_loo_off' for the smoke folder
    c.accuracy(); c.transitions(); c.directions(); c.paired(); c.replacement(); c.hypotheses()
"""
import numpy as np
import pandas as pd

from ga_configs import PROBE_RUN
from loo_configs import LOO_RUN, NOISE_FLOOR


def count_pct(n, N):
    return f'{int(n):,} of {int(N):,} ({n / N:.1%})' if N else '0 of 0'


def domain_acc(ok, domain):
    """Domain-averaged accuracy in %, the headline convention."""
    return float(pd.Series(np.asarray(ok, float)).groupby(np.asarray(domain)).mean().mean() * 100)


class LOOComparison:
    RUNS = ('Ramen', 'leave-one-out')

    def __init__(self, experiment, base=PROBE_RUN, loo=LOO_RUN):
        self.e = experiment
        for name in ('NoAdapt', 'Ramen', base, loo):
            self.e.run(name)
        self.base, self.loo = self.e.frame(base), self.e.frame(loo)
        assert (self.base['position'].to_numpy() == self.loo['position'].to_numpy()).all()
        assert (self.base['zs_pred'].to_numpy() == self.loo['zs_pred'].to_numpy()).all(), 'filing differs'
        self.frames = dict(zip(self.RUNS, (self.base, self.loo)))
        self.floor = NOISE_FLOOR.get(self.e.dataset)

    # ------------------------------------------------------------------ data and accuracy
    def data(self):
        b = self.base
        g = b.groupby('domain', observed=True)
        t = pd.DataFrame({'images': g.size(), 'zero-shot wrong': g['zs_ok'].apply(lambda s: int((~s).sum()))})
        t['zero-shot wrong %'] = (100 * t['zero-shot wrong'] / t['images']).round(1)
        t.loc['all'] = [len(b), int((~b['zs_ok']).sum()), round(100 * (~b['zs_ok']).mean(), 1)]
        return t.astype({'images': int, 'zero-shot wrong': int})

    def accuracy(self):
        b, l = self.base, self.loo
        rows = []
        for name, ok in (('NoAdapt (zero-shot)', b['zs_ok']), ('Ramen', b['ok']), ('leave-one-out', l['ok'])):
            rows.append({'run': name, 'correct': int(ok.sum()), 'accuracy % (domain-avg)': domain_acc(ok, b['domain']),
                         'accuracy % (pooled)': 100 * ok.mean(),
                         'fixed vs zero-shot': int((ok & ~b['zs_ok']).sum()),
                         'broken vs zero-shot': int((~ok & b['zs_ok']).sum())})
        t = pd.DataFrame(rows).set_index('run')
        t['vs Ramen (points)'] = t['accuracy % (domain-avg)'] - t.loc['Ramen', 'accuracy % (domain-avg)']
        t['vs Ramen (images)'] = t['correct'] - t.loc['Ramen', 'correct']
        t['same prediction as Ramen'] = [count_pct((b['zs_pred'] == b['pred']).sum(), len(b)), count_pct(len(b), len(b)),
                                         count_pct((l['pred'] == b['pred']).sum(), len(b))]
        return t.round(2)

    def per_domain(self):
        b, l = self.base, self.loo
        t = pd.DataFrame({'zero-shot': b.groupby('domain', observed=True)['zs_ok'].mean() * 100,
                          'Ramen': b.groupby('domain', observed=True)['ok'].mean() * 100,
                          'leave-one-out': l.groupby('domain', observed=True)['ok'].mean() * 100})
        t['LOO - Ramen'] = t['leave-one-out'] - t['Ramen']
        return t.sort_values('LOO - Ramen').round(2)

    def transitions(self):
        """Ramen vs leave-one-out per image, split by zero-shot right / wrong (counts)."""
        b, l = self.base, self.loo
        rows = {}
        for zs_name, m in (('zero-shot right', b['zs_ok']), ('zero-shot wrong', ~b['zs_ok'])):
            rb, rl = b['ok'][m], l['ok'][m]
            rows[zs_name] = {'both right': int((rb & rl).sum()), 'only Ramen right': int((rb & ~rl).sum()),
                             'only LOO right': int((~rb & rl).sum()), 'both wrong': int((~rb & ~rl).sum())}
        t = pd.DataFrame(rows).T
        t.loc['all'] = t.sum()
        t['net (LOO - Ramen)'] = t['only LOO right'] - t['only Ramen right']
        return t

    # ------------------------------------------------------------------ directions
    def directions(self):
        """Median cosines with g_ce, per run and zero-shot right / wrong (the pre-registered L1 numbers)."""
        rows = []
        for run, f in self.frames.items():
            for zs_name, m in (('zero-shot right', f['zs_ok']), ('zero-shot wrong', ~f['zs_ok'])):
                s = f[m]
                rows.append({'run': run, 'images': zs_name, 'n': len(s),
                             'own entropy grad': s['cos_self'].median(), 'update': s['cos_update'].median(),
                             'sign step': s['cos_step'].median(), 'sign agreement': s['agree_step'].median(),
                             'control (other image)': s['cos_update_shuffled'].median(),
                             'update cos > 0': count_pct((s['cos_update'] > 0).sum(), len(s))})
        return pd.DataFrame(rows).set_index(['images', 'run']).sort_index().round(4)

    def by_outcome(self, run):
        """Median cosines by outcome vs zero-shot (both right / fixed / broken / both wrong) for one run."""
        f = self.frames[run]
        g = f.groupby('outcome', observed=False)
        t = g[['cos_self', 'cos_update', 'cos_step', 'cos_update_shuffled']].median()
        t.insert(0, 'images', g.size())
        return t.round(4)

    def paired(self):
        """Per-image change LOO - Ramen of cos(sign step, g_ce), by zero-shot right / wrong and own entry stored."""
        b, l = self.base, self.loo
        d = l['cos_step'] - b['cos_step']
        rows = []
        for zs_name, m in (('zero-shot right', b['zs_ok']), ('zero-shot wrong', ~b['zs_ok'])):
            for st_name, s in (('own entry stored', l['own_stored'] == 1), ('not stored (fp16 freeze)', l['own_stored'] == 0)):
                mm = m & s
                if not mm.any():
                    continue
                rows.append({'images': zs_name, 'own entry': st_name, 'n': int(mm.sum()),
                             'median cos step, Ramen': b.loc[mm, 'cos_step'].median(),
                             'median cos step, LOO': l.loc[mm, 'cos_step'].median(),
                             'median change': d[mm].median(),
                             'change > 0': count_pct((d[mm] > 0).sum(), mm.sum())})
        return pd.DataFrame(rows).set_index(['images', 'own entry']).round(4)

    def decomposition(self, outcome_name='fixed by Ramen'):
        """Mean additive parts of cos(update, g_ce) for one outcome group, both runs (outcome taken per run)."""
        rows = {}
        for run, f in self.frames.items():
            s = f[f['outcome'] == outcome_name]
            rows[run] = {'images': len(s), **s[['part_self', 'part_true', 'part_zs', 'part_other', 'cos_update']]
                         .mean().round(4).to_dict()}
        return pd.DataFrame(rows).T

    def fix_rate_deciles(self, run):
        """Among zero-shot-wrong images: share the run fixes, per decile of cos(sign step, g_ce)."""
        f = self.frames[run]
        w = f[~f['zs_ok']].copy()
        w['decile'] = pd.qcut(w['cos_step'].rank(method='first'), 10, labels=range(1, 11))
        g = w.groupby('decile', observed=True)
        return pd.DataFrame({'images': g.size(), 'fixed': g['ok'].sum(), 'fix rate %': 100 * g['ok'].mean(),
                             'median cos step': g['cos_step'].median()}).round(3)

    # ------------------------------------------------------------------ the replacement entry
    def replacement(self):
        """
        The entry that takes the own entry's slot in the zero-shot queue under leave-one-out (k = 1): does it
        exist, is it another corruption of the same photo, does its TRUE label equal the query's (oracle measure)?
        """
        l = self.loo
        label = l['label'].to_numpy()
        rows = []
        for zs_name, m in (('zero-shot right', l['zs_ok']), ('zero-shot wrong', ~l['zs_ok'])):
            s = l[m & (l['own_stored'] == 1)]
            has = s['nn_pos'] >= 0
            same_label = label[s.loc[has, 'nn_pos'].to_numpy()] == s.loc[has, 'label'].to_numpy()
            rows.append({'images': zs_name, 'own entry stored': len(s),
                         'replacement exists': count_pct(has.sum(), len(s)),
                         'same photo (other corruption)': count_pct(s.loc[has, 'nn_same_photo'].sum(), has.sum()),
                         'same true label': count_pct(same_label.sum(), has.sum()),
                         'median distance': s.loc[has, 'nn_dist'].median(),
                         'median weight': s.loc[has, 'nn_weight'].median()})
        return pd.DataFrame(rows).set_index('images')

    def same_photo_effect(self):
        """Paired change of cos(sign step, g_ce) and outcome flips, split by whether the replacement is the same photo."""
        b, l = self.base, self.loo
        st = (l['own_stored'] == 1) & (l['nn_pos'] >= 0)
        rows = []
        for zs_name, m in (('zero-shot right', b['zs_ok']), ('zero-shot wrong', ~b['zs_ok'])):
            for sp_name, sp in (('same photo', l['nn_same_photo']), ('other photo', ~l['nn_same_photo'])):
                mm = m & st & sp
                if not mm.any():
                    continue
                rows.append({'images': zs_name, 'replacement': sp_name, 'n': int(mm.sum()),
                             'median change cos step': (l['cos_step'] - b['cos_step'])[mm].median(),
                             'only LOO right': int((l['ok'] & ~b['ok'])[mm].sum()),
                             'only Ramen right': int((~l['ok'] & b['ok'])[mm].sum())})
        return pd.DataFrame(rows).set_index(['images', 'replacement']).round(4)

    def stream(self, window):
        """Rolling (over stream position) medians on zero-shot-wrong / right images, and the same-photo share."""
        b, l = self.base, self.loo
        out = {}
        for zs_name, m in (('zero-shot right', b['zs_ok']), ('zero-shot wrong', ~b['zs_ok'])):
            pos = b.loc[m, 'position'].to_numpy()
            out[zs_name] = pd.DataFrame({
                'position': pos,
                'Ramen': b.loc[m, 'cos_step'].rolling(window, min_periods=window // 2).mean().to_numpy(),
                'leave-one-out': l.loc[m, 'cos_step'].rolling(window, min_periods=window // 2).mean().to_numpy(),
                'same photo': l.loc[m, 'nn_same_photo'].astype(float).rolling(window, min_periods=window // 2)
                .mean().to_numpy()})
        return out

    # ------------------------------------------------------------------ pre-registered tests
    def hypotheses(self):
        d = self.directions()['update']
        acc = self.accuracy()
        delta = acc.loc['leave-one-out', 'vs Ramen (points)']
        rep = self.replacement()
        r_right = (d[('zero-shot right', 'leave-one-out')], d[('zero-shot right', 'Ramen')])
        r_wrong = (d[('zero-shot wrong', 'leave-one-out')], d[('zero-shot wrong', 'Ramen')])
        return pd.DataFrame({
            'test': ['L1a zs-right: median cos(update, g_ce) drops', 'L1b zs-wrong: median cos(update, g_ce) rises',
                     f'L2 |accuracy change| > noise floor {self.floor}', 'L3 replacement is the same photo'],
            'numbers': [f'{r_right[1]:+.4f} -> {r_right[0]:+.4f}', f'{r_wrong[1]:+.4f} -> {r_wrong[0]:+.4f}',
                        f'{delta:+.2f} points ({int(acc.loc["leave-one-out", "vs Ramen (images)"]):+,} images), seed 0',
                        f'zs right {rep.loc["zero-shot right", "same photo (other corruption)"]}; '
                        f'zs wrong {rep.loc["zero-shot wrong", "same photo (other corruption)"]}'],
            'result': ['holds' if r_right[0] < r_right[1] else 'fails', 'holds' if r_wrong[0] > r_wrong[1] else 'fails',
                       ('holds' if abs(delta) > self.floor else 'fails') + ' (one seed)', 'descriptive']}).set_index('test')
