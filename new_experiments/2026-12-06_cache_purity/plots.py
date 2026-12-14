"""
One function per notebook figure (repo palette from ramen_analysis).

    purity_dots(long_table, metrics)        # mean ± std over seeds per group, one panel per metric
    composition_bars(mean, std)             # stacked weight composition of the active set per group
    stream_lines(frame, metric, title)      # metric along the stream, Ramen right vs wrong
    gallery(exp, run, rows, title)          # query | top-weighted entries | same-label entries | predicted-queue entry
"""
import matplotlib.pyplot as plt
import numpy as np

from ramen_analysis import AQUA, BLUE, GRID, MUTED, ORANGE, RED, TEXT, TEXT_2, CATEGORICAL

GROUP_COLOR = {'Ramen wrong': RED, 'Ramen right': BLUE, 'all': TEXT_2,
               'fixed': AQUA, 'broken': ORANGE, 'both right': BLUE, 'both wrong': RED}
PART_COLOR = [MUTED, AQUA, BLUE, RED]
SHORT = {'f_match_ns': 'same true label as query\n(fraction of entries)', 'w_match_ns': 'same true label as query\n(share of weight)',
         'f_clean_ns': 'correctly filed entries\n(fraction of entries)', 'w_clean_ns': 'correctly filed entries\n(share of weight)',
         'f_samephoto': 'same photo, other corruption\n(fraction of entries)'}


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(GRID)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def purity_dots(long, metrics, groups, title):
    """long: analysis.by_group output. Dot = mean over seeds of the per-image mean; bar = ± std over seeds."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 0.55 * len(groups) + 1.6), sharey=True)
    for ax, (m, label) in zip(np.atleast_1d(axes), metrics.items()):
        t = long[long.metric == m].groupby('group', sort=False)['mean'].agg(['mean', 'std']).reindex(groups) * 100
        n = long[long.metric == m].groupby('group', sort=False).n.mean().reindex(groups)
        y = np.arange(len(groups))[::-1]
        for yi, g in zip(y, groups):
            ax.errorbar(t.loc[g, 'mean'], yi, xerr=t.loc[g, 'std'], fmt='o', ms=8, color=GROUP_COLOR[g],
                        mec='white', mew=1.5, ecolor=GROUP_COLOR[g], capsize=3)
            ax.annotate(f'{t.loc[g, "mean"]:.2f}%', (t.loc[g, 'mean'], yi), xytext=(0, 9),
                        textcoords='offset points', ha='center', fontsize=8, color=TEXT)
        ax.set_yticks(y, [f'{g}\n({n[g]:,.0f} imgs)' for g in groups])
        ax.set_title(SHORT.get(m, m), fontsize=9.5, color=TEXT, loc='left')
        ax.set_xlim(left=0, right=t['mean'].max() * 1.3)
        ax.set_xlabel('% (per-image mean, ± std over 5 seeds)', fontsize=8.5, color=TEXT_2)
        _style(ax)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11.5, color=TEXT)
    fig.tight_layout()
    return fig


def composition_bars(mean, std, parts, title):
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(mean) + 1.4))
    y = np.arange(len(mean))[::-1]
    left = np.zeros(len(mean))
    for p, c in zip(parts, PART_COLOR):
        v = mean[p].to_numpy() * 100
        ax.barh(y, v, left=left, color=c, edgecolor='white', linewidth=2, label=p, height=0.62)
        for yi, l, vi in zip(y, left, v):
            if vi > 4:
                ax.text(l + vi / 2, yi, f'{vi:.1f}%', ha='center', va='center', fontsize=8.5, color='white')
        left += v
    ax.set_yticks(y, mean.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel('share of the active set\'s retrieval weight (%), mean over images, then over 5 seeds',
                  fontsize=9, color=TEXT_2)
    ax.legend(ncol=4, frameon=False, fontsize=8.5, loc='upper left', bbox_to_anchor=(0, -0.22))
    ax.set_title(title, loc='left', fontsize=11, color=TEXT)
    _style(ax)
    fig.tight_layout()
    return fig


def stream_lines(frame, profiles, title):
    """profiles: {metric label: analysis.stream_profile table}; one panel each."""
    fig, axes = plt.subplots(1, len(profiles), figsize=(5.2 * len(profiles), 3.4))
    for ax, (label, t) in zip(np.atleast_1d(axes), profiles.items()):
        for g in ('Ramen right', 'Ramen wrong'):
            ax.plot(t.index, t[g] * 100, color=GROUP_COLOR[g], lw=2, label=g)
        ax.set_title(label, loc='left', fontsize=9.5, color=TEXT)
        ax.set_xlabel('stream position (images)', fontsize=9, color=TEXT_2)
        ax.set_ylabel('%', fontsize=9, color=TEXT_2)
        ax.set_ylim(bottom=0)
        _style(ax)
        ax.grid(axis='y', color=GRID, lw=0.8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11.5, color=TEXT)
    fig.tight_layout()
    return fig


def _short(name, n=17):
    return name if len(name) <= n else name[:n - 1] + '…'


def gallery(exp, run, rows, title, n_top=4, n_match=3):
    """One row per query: the query, its n_top highest-weight active-set entries, up to n_match retrieved entries
    with the query's true label, and the entry retrieved from the queue of Ramen's final prediction.
    Red title = misfiled entry (filed class != its true class). Green frame = same true label as the query."""
    df, cls = run.frame, exp.classes
    ncol = 1 + n_top + n_match + 1
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.75 * ncol, 2.9 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (_, q) in enumerate(rows.iterrows()):
        pos = int(q.position)
        tiles = [('query', pos, None)]
        tiles += [('top weight', int(j), w) for j, w in zip(run.support_ids[pos][:n_top], run.support_w[pos][:n_top])]
        tiles += [('same label', int(j), None) for j in run.match_ids[pos][:n_match]]
        tiles += [('pred. queue', int(q.predq_id), None)]
        for c, (kind, j, w) in enumerate(tiles):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < 0:
                ax.text(0.5, 0.5, f'{kind}:\nnone', ha='center', va='center', fontsize=8, color=MUTED,
                        transform=ax.transAxes)
                continue
            e = df.iloc[j]
            ax.imshow(exp._image(int(e.domain_idx), int(e.sample_idx)))
            if kind == 'query':
                ax.set_title(f'QUERY ({e.domain})\ntrue: {_short(cls[e.label])}\nzs: {_short(cls[e.zs_pred])}\n'
                             f'Ramen: {_short(cls[e.pred])}', fontsize=7.5, color=TEXT, loc='left')
                continue
            misfiled = e.zs_pred != e.label
            wtxt = f' w {w:.1%}' if w is not None else ''
            ax.set_title(f'{kind}{wtxt}\nfiled: {_short(cls[e.zs_pred])}\ntrue: {_short(cls[e.label])}',
                         fontsize=7.5, color=RED if misfiled else TEXT, loc='left')
            if kind != 'query' and e.sample_idx == q.sample_idx:
                ax.set_title(ax.get_title(loc='left') + '\n(same photo)', fontsize=7.5, loc='left',
                             color=RED if misfiled else TEXT)
            if e.label == q.label:
                for s in ax.spines.values():
                    s.set_visible(True), s.set_color(AQUA), s.set_linewidth(3)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig
