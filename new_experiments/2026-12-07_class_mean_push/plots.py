"""
Figures for the class-mean push-vector experiment (2026-12-07).

    import plots
    fig = plots.gain_vs_floor(table, floor=0.54, dataset='ImageNetC5K')
    fig = plots.alignment_bars(table, dataset='ImageNetC5K')
    fig = plots.split_vs_ramen(exp.split_vs_ramen(), title='...')       # extra fixed vs extra broken vs Ramen
    fig = plots.per_domain_gain(exp.per_domain(), arms, title='...')    # heatmap of per-domain gain vs Ramen
    fig = plots.push_cancellation(EntryScreen(exp).decomposition(), title='...')
    fig = plots.feature_auc(EntryScreen(exp).feature_screen(), title='...')
"""
import matplotlib.pyplot as plt
import numpy as np

ORACLE_ARMS = {'oracle_cm_true', 'oracle_true_q'}
CONTROL_ARMS = {'ctrl_perm', 'zs_top1'}
HARD_ARMS = {'cm_top1', 'cm_top5'}
BASELINE_ARMS = {'ramen', 'zs_prob'}


def _arm_color(arm):
    if arm in ORACLE_ARMS:
        return '#d95f02'   # orange = ORACLE upper bound
    if arm in CONTROL_ARMS:
        return '#7f7f7f'   # grey = matched random control
    if arm in BASELINE_ARMS:
        return '#1f77b4'   # blue = baselines (Ramen / zs_prob)
    if arm in HARD_ARMS:
        return '#9467bd'   # purple = hard top-m diagnostics (known dead-end family)
    return '#2ca02c'       # green = class-mean proposals


def gain_vs_floor(tbl, floor, dataset):
    """Dot plot of accuracy gain over Ramen (domain-averaged pts) against the +/- noise floor."""
    df = tbl.copy()
    arms = list(df.index)
    y = np.arange(len(arms))

    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.45 * len(arms))))
    ax.axvspan(-floor, floor, color='#eeeeee', zorder=0, label=f'± noise floor ({floor:.2f} pts)')
    ax.axvline(0.0, color='#333333', lw=1.0, zorder=1)
    ax.axvline(floor, color='#888888', ls='--', lw=0.9, zorder=1)
    ax.axvline(-floor, color='#888888', ls='--', lw=0.9, zorder=1)

    for i, arm in enumerate(arms):
        val = df.loc[arm, 'vs_ramen']
        img = int(df.loc[arm, 'vs_ramen_img'])
        col = _arm_color(arm)
        ax.scatter(val, i, s=70, color=col, zorder=3)
        ha = 'left' if val >= 0 else 'right'
        offset = 0.04 * max(1.0, df['vs_ramen'].abs().max())
        x_txt = val + offset if val >= 0 else val - offset
        ax.text(x_txt, i, f'{val:+.2f} pts ({img:+,} img)', va='center', ha=ha, fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(arms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Domain-averaged accuracy vs Ramen (points)')
    ax.set_title(f'{dataset}: Class-mean active-set push vs Ramen (floor = {floor:.2f} pts)')
    pad = 0.35 * max(floor, df['vs_ramen'].abs().max())
    ax.set_xlim(df['vs_ramen'].min() - pad, df['vs_ramen'].max() + pad)
    ax.legend(loc='lower right', fontsize=8.5, frameon=True)
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    return fig


def alignment_bars(tbl, dataset):
    """Horizontal bar chart of median ORACLE cos(g_hat, g_ce) on zero-shot-wrong vs zero-shot-right images."""
    arms = list(tbl.index)
    y = np.arange(len(arms))
    h = 0.36

    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.48 * len(arms))))
    ax.axvline(0.0, color='#333333', lw=0.9)
    ax.barh(y - h / 2, tbl['cos_u_wrong'], height=h, color='#d62728', alpha=0.85, label='Zero-shot wrong')
    ax.barh(y + h / 2, tbl['cos_u_right'], height=h, color='#1f77b4', alpha=0.85, label='Zero-shot right')

    for i, arm in enumerate(arms):
        w_val = tbl.loc[arm, 'cos_u_wrong']
        r_val = tbl.loc[arm, 'cos_u_right']
        ax.text(w_val + (0.005 if w_val >= 0 else -0.005), i - h / 2, f'{w_val:+.3f}',
                va='center', ha='left' if w_val >= 0 else 'right', fontsize=8)
        ax.text(r_val + (0.005 if r_val >= 0 else -0.005), i + h / 2, f'{r_val:+.3f}',
                va='center', ha='left' if r_val >= 0 else 'right', fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(arms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(r'Median ORACLE $\cos(\hat g_i, g^{CE}_i)$')
    ax.set_title(f'{dataset}: Push-vector alignment with true-label CE gradient')
    ax.legend(loc='lower right', fontsize=8.5)
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    return fig


def fixed_broken_bars(tbl, dataset):
    """Diverging bar chart of images fixed vs broken relative to zero-shot (counts)."""
    arms = list(tbl.index)
    y = np.arange(len(arms))

    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.45 * len(arms))))
    ax.axvline(0, color='#333333', lw=0.9)
    ax.barh(y, tbl['fixed_vs_zs'], color='#2ca02c', alpha=0.85, label='Fixed (zs wrong → right)')
    ax.barh(y, -tbl['broken_vs_zs'], color='#d62728', alpha=0.85, label='Broken (zs right → wrong)')

    for i, arm in enumerate(arms):
        fx = int(tbl.loc[arm, 'fixed_vs_zs'])
        br = int(tbl.loc[arm, 'broken_vs_zs'])
        ax.text(fx, i, f' +{fx:,} (net {fx - br:+,})', va='center', ha='left', fontsize=8)
        ax.text(-br, i, f'-{br:,} ', va='center', ha='right', fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(arms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Images vs zero-shot (left = broken, right = fixed)')
    ax.set_title(f'{dataset}: Fixed vs broken images relative to zero-shot')
    ax.legend(loc='lower right', fontsize=8.5)
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    return fig


def split_vs_ramen(split, title):
    """Per arm, images changed relative to Ramen: extra fixed (green, right) and fewer broken (blue, right) vs
    fewer fixed / more broken (left). Image counts, pooled over the stream."""
    arms = [a for a in split.index if a not in ('ramen', 'oracle_true_q')]
    df = split.loc[arms]
    y = np.arange(len(arms))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10, max(4.2, 0.5 * len(arms))))
    ax.axvline(0, color='#333333', lw=0.9)
    ax.barh(y - h / 2, df['extra_fixed'], height=h, color='#2ca02c', alpha=0.85,
            label='extra fixed vs Ramen (zs wrong → right)')
    ax.barh(y + h / 2, -df['extra_broken'], height=h, color='#1f77b4', alpha=0.85,
            label='fewer broken vs Ramen (zs right → wrong), sign flipped')
    span = max(df['extra_fixed'].abs().max(), df['extra_broken'].abs().max())
    for i, a in enumerate(arms):
        fx, br, net = int(df.loc[a, 'extra_fixed']), int(df.loc[a, 'extra_broken']), int(df.loc[a, 'net_img'])
        for val, dy, txt in ((fx, -h / 2, f'{fx:+,}'), (-br, h / 2, f'{-br:+,}')):
            ax.text(val + (0.01 if val >= 0 else -0.01) * span, i + dy, txt, va='center',
                    ha='left' if val >= 0 else 'right', fontsize=7.5)
        ax.text(1.02, i, f'net {net:+,}', transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(arms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Images vs Ramen (right of 0 = better than Ramen)')
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc='lower left', fontsize=8)
    ax.grid(axis='x', alpha=0.25)
    ax.set_xlim(-1.25 * span, 1.25 * span)
    fig.tight_layout()
    return fig


def per_domain_gain(per_domain, arms, title):
    """Heatmap of per-domain accuracy gain vs Ramen (points) for the chosen arms; annotated cells."""
    g = per_domain[arms].sub(per_domain['cached_ramen'], axis=0)
    lim = max(0.5, float(np.nanmax(np.abs(g.to_numpy()))))
    fig, ax = plt.subplots(figsize=(1.3 * len(arms) + 2.5, 0.42 * len(g) + 1.6))
    im = ax.imshow(g.to_numpy(), cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    ax.grid(False)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.iat[i, j]
            ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(v) > 0.6 * lim else 'black')
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, rotation=30, ha='right', fontsize=9)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels(g.index, fontsize=9)
    fig.colorbar(im, ax=ax, label='accuracy vs Ramen (points)')
    ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    return fig


def push_cancellation(dec, title):
    """Gross positive, gross negative and net push along g_CE (mean per query), zs-wrong vs zs-right queries."""
    labels = list(dec.index)
    y = np.arange(len(labels))
    h = 0.26
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.axvline(0, color='#333333', lw=0.9)
    parts = (('positive', '#2ca02c', -h, 'entries pushing toward the true class'),
             ('negative', '#d62728', 0.0, 'entries pushing away'),
             ('total', '#000000', h, 'net (Ramen update)'))
    for col, c, dy, lab in parts:
        vals = dec[col].to_numpy()
        ax.barh(y + dy, vals, height=h, color=c, alpha=0.85, label=lab)
        for i, v in enumerate(vals):
            ax.text(v + (0.0008 if v >= 0 else -0.0008), i + dy, f'{v:+.4f}', va='center',
                    ha='left' if v >= 0 else 'right', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(r'mean $\langle \hat g_i, g^{CE}_i\rangle / \Vert g^{CE}_i\Vert$ contribution per query')
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=8, frameon=False)
    ax.grid(axis='x', alpha=0.25)
    m = float(np.abs(dec[['positive', 'negative', 'total']].to_numpy()).max())
    ax.set_xlim(-1.35 * m, 1.35 * m)
    fig.tight_layout()
    return fig


def feature_auc(screen, title):
    """Dot plot: AUC of each per-entry feature for 'entry pushes toward the true class', by query stratum.
    0.5 = no information. ORACLE features (use true labels) drawn as open markers."""
    t = screen.reset_index()
    feats = list(dict.fromkeys(t.sort_values('oracle')['feature']))
    y = {f: i for i, f in enumerate(feats)}
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(feats) + 1.6))
    ax.axvline(0.5, color='#333333', lw=1.0)
    for stratum, c, dy in (('zs-wrong', '#d62728', -0.15), ('zs-right', '#1f77b4', 0.15)):
        s = t[t['stratum'] == stratum]
        for _, r in s.iterrows():
            ax.scatter(r['auc'], y[r['feature']] + dy, s=40, color=c if not r['oracle'] else 'white',
                       edgecolor=c, zorder=3, label=None)
        n = int(s['entries'].iloc[0]) if len(s) else 0
        ax.scatter([], [], color=c, label=f'{stratum} queries ({n:,} entries)')
    ax.scatter([], [], color='white', edgecolor='#555555', label='ORACLE feature (uses labels)')
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontsize=9)
    ax.invert_yaxis()
    lo = min(0.4, float(t['auc'].min()) - 0.02)
    hi = max(0.6, float(t['auc'].max()) + 0.02)
    ax.set_xlim(lo, hi)
    ax.set_xlabel('AUC for proj$_{ij}$ > 0 (0.5 = no information)')
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    return fig
