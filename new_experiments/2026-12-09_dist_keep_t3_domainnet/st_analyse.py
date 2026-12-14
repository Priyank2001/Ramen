"""
The pre-registered tests (README): S1 = dk_t3 - T3, S2 = dk_t3 - dist_keep, domain-averaged, against floor F.

    $PY st_analyse.py              # seeds 0-4: tables, verdicts; writes results/summary.csv, results/per_domain.csv
    $PY st_analyse.py --gate 0     # screen: exit 0 only if, at seed 0, dk_t3 beats both T3 and dist_keep
"""
import os
import sys

import pandas as pd

from st_configs import SEEDS
from st_experiment import HERE, StackExperiment

ARMS = ['Ramen', 'T3', 'dist_keep', 'dk_t3']
RAMEN_FLOOR = 0.08     # this server's Ramen floor (../2026-12-09_dist_keep_domainnet README)


def load(seed):
    e = StackExperiment('DomainNet', seed=seed)
    p = e.parts()
    src = {'Ramen': p, 'dist_keep': p, 'T3': e, 'dk_t3': e}
    res = {a: src[a].results(a) for a in ARMS}
    ref = res['Ramen'][['domain_idx', 'sample_idx', 'label']].to_numpy()
    for a in ARMS:
        assert (res[a][['domain_idx', 'sample_idx', 'label']].to_numpy() == ref).all(), f'{a} s{seed}: other stream'
    return e, res


def acc(r, weighted=False):
    return r.correct.mean() * 100 if weighted else r.groupby('domain', observed=True).correct.mean().mean() * 100


def seed_row(seed):
    e, res = load(seed)
    row = {'seed': seed, **{a: acc(res[a]) for a in ARMS}, **{f'{a}_w': acc(res[a], True) for a in ARMS}}
    log = e.kept_log('dk_t3')
    row.update(kept=log.n_kept.mean(), nonempty=log.n_nonempty.mean(), kept_share=(log.n_kept / log.n_nonempty).mean())
    s, t, d = res['dk_t3'], res['T3'], res['dist_keep']
    row.update(agree_T3=(s.pred.to_numpy() == t.pred.to_numpy()).mean(),
               agree_dk=(s.pred.to_numpy() == d.pred.to_numpy()).mean(),
               fixed_vs_T3=int((s.correct.to_numpy() & ~t.correct.to_numpy()).sum()),
               broken_vs_T3=int((~s.correct.to_numpy() & t.correct.to_numpy()).sum()))
    dom = pd.DataFrame({a: res[a].groupby('domain', observed=True).correct.mean() * 100 for a in ARMS})
    dom.insert(0, 'images', res['Ramen'].groupby('domain', observed=True).size())
    return row, dom.assign(seed=seed)


def verdict(g, floor):
    m, pos = g.mean(), int((g > 0).sum())
    return 'PASS' if m > floor and pos == len(g) else 'HURTS' if m < -floor else 'null'


def gate(seed):
    row, _ = seed_row(seed)
    g1, g2 = row['dk_t3'] - row['T3'], row['dk_t3'] - row['dist_keep']
    print(f"gate s{seed}: Ramen {row['Ramen']:.2f}  T3 {row['T3']:.2f}  dist_keep {row['dist_keep']:.2f}  "
          f"dk_t3 {row['dk_t3']:.2f};  dk_t3-T3 {g1:+.2f}, dk_t3-dist_keep {g2:+.2f}", flush=True)
    ok = g1 > 0 and g2 > 0
    print('GATE PASS: run seeds 1-4' if ok else 'GATE FAIL: stop at seed 0', flush=True)
    return ok


def main():
    if '--gate' in sys.argv:
        sys.exit(0 if gate(int(sys.argv[sys.argv.index('--gate') + 1])) else 1)
    rows, doms = zip(*[seed_row(s) for s in SEEDS])
    t = pd.DataFrame(rows).set_index('seed')
    t['G1'], t['G2'] = t.dk_t3 - t.T3, t.dk_t3 - t.dist_keep
    t['G_T3'], t['G_dk'], t['G_stack'] = t.T3 - t.Ramen, t.dist_keep - t.Ramen, t.dk_t3 - t.Ramen
    spread = {a: 2 * (t[a].max() - t[a].min()) for a in ARMS}
    F = max(spread['T3'], spread['dist_keep'], RAMEN_FLOOR)
    print(t[ARMS + ['G1', 'G2', 'G_T3', 'G_dk', 'G_stack']].round(3).to_string())
    print('\n2 x (max - min): ' + ', '.join(f'{a} {v:.2f}' for a, v in spread.items()) + f'  ->  F = {F:.2f}')
    for name, g in [('S1 dk_t3 - T3', t.G1), ('S2 dk_t3 - dist_keep', t.G2)]:
        print(f'{name}: {g.mean():+.2f} +- {g.std(ddof=1):.2f}, {int((g > 0).sum())}/{len(g)} positive -> '
              f'{verdict(g, F)}')
    print(f'\nvs Ramen: T3 {t.G_T3.mean():+.2f} +- {t.G_T3.std(ddof=1):.2f}, dist_keep {t.G_dk.mean():+.2f}, '
          f'stack {t.G_stack.mean():+.2f} +- {t.G_stack.std(ddof=1):.2f}; sum of parts {(t.G_T3 + t.G_dk).mean():+.2f}')
    for a in ['T3', 'dist_keep', 'dk_t3']:
        g = t[f'{a}_w'] - t.Ramen_w
        print(f'  sample-weighted {a} - Ramen: {g.mean():+.2f} +- {g.std(ddof=1):.2f}')
    print(f'kept {t.kept.mean():.1f} of {t.nonempty.mean():.1f} queues per query ({t.kept_share.mean():.1%}); '
          f'dk_t3 agrees with T3 on {t.agree_T3.mean():.2%}, with dist_keep on {t.agree_dk.mean():.2%}; vs T3 '
          f'{t.fixed_vs_T3.mean():,.0f} fixed / {t.broken_vs_T3.mean():,.0f} broken per seed')
    d = pd.concat(doms).reset_index()
    for a in ['T3', 'dist_keep', 'dk_t3']:
        d[f'G_{a}'] = d[a] - d.Ramen
    d['G1'] = d.dk_t3 - d.T3
    per = d.groupby('domain').agg(images=('images', 'first'), **{a: (a, 'mean') for a in ARMS},
                                  G_T3=('G_T3', 'mean'), G_dk=('G_dist_keep', 'mean'), G_stack=('G_dk_t3', 'mean'),
                                  G1=('G1', 'mean'), G1_pos=('G1', lambda x: int((x > 0).sum())))
    print('\nper domain (seed means):\n' + per.round(2).to_string())
    t.assign(F=F).to_csv(os.path.join(HERE, 'results', 'summary.csv'))
    per.to_csv(os.path.join(HERE, 'results', 'per_domain.csv'))


if __name__ == '__main__':
    main()
