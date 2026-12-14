"""
One function per figure of 01_sink_anatomy.ipynb; each takes a table from analysis.py and a title that states the finding.

    import plots; plots.by_layer(lens, 'median_true_rank', title='...', log=True)
"""
import os
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ramen_analysis import AQUA, BLUE, MUTED, ORANGE, RED, SURFACE, TEXT, TEXT_2  # noqa: E402  (palette + rcParams)

GROUP_COLOR = {'correct': BLUE, 'sink': '#eda100', 'other': AQUA, 'clean val (all 50,000)': MUTED}


def _wrap(title, width=72):
    return textwrap.fill(title, width)


def _dot(ax, x, y, color, label=None, s=60):
    ax.scatter(x, y, s=s, color=color, edgecolor=SURFACE, linewidth=2, zorder=3, label=label)


def by_layer(t, col, title, ylabel, log=False, clean_col=None, groups=('correct', 'other', 'sink'), ref=None):
    """Line per group of `col` over the 12 layers; optional dashed line per group for its clean partners."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for g in list(groups) + (['clean val (all 50,000)'] if 'clean val (all 50,000)' in set(t.group) and not clean_col else []):
        s = t[t.group == g]
        if s[col].isna().all():
            continue
        n = int(s.images.iloc[0])
        ax.plot(s.layer, s[col], color=GROUP_COLOR[g], lw=2, marker='o', ms=5, label=f'{g} ({n:,})')
        if clean_col:
            ax.plot(s.layer, s[clean_col], color=GROUP_COLOR[g], lw=1.5, ls='--', alpha=0.8)
    if clean_col:
        ax.plot([], [], color=MUTED, ls='--', label='same images, clean partner')
    if ref is not None:
        ax.axhline(ref[0], color=MUTED, lw=1, ls=':')
        ax.text(1, ref[0], ref[1], fontsize=8, color=TEXT_2, va='bottom')
    if log:
        ax.set_yscale('log')
    ax.set_xticks(range(1, 13))
    ax.set_xlabel('block (layer) of the CLIP ViT-B/16 image encoder')
    ax.set_ylabel(ylabel)
    ax.set_title(_wrap(title))
    ax.legend(fontsize=8)
    return fig


def key_quality(kq, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot(kq.layer, kq.same_class_pct, color=ORANGE, lw=2, marker='o', ms=5, label='ImageNet-C (75,000), same photo excluded')
    ax.plot(kq.layer, kq.same_class_incl_same_photo_pct, color=ORANGE, lw=1.2, ls=':', label='ImageNet-C, same photo allowed')
    ax.plot(kq.layer, kq.clean_same_class_pct, color=MUTED, lw=2, marker='o', ms=5, label='clean val (50,000)')
    for g in ('correct', 'other', 'sink'):
        ax.plot(kq.layer, kq[f'same_class_{g}_pct'], color=GROUP_COLOR[g], lw=1.2, ls='--', label=f'IN-C {g}')
    ax.set_ylabel('same-class neighbours (% of 10)')
    ax.legend(fontsize=7)
    axes[1].plot(kq.layer, kq.same_corruption_pct, color=ORANGE, lw=2, marker='o', ms=5)
    axes[1].axhline(100 / 15, color=MUTED, lw=1, ls=':')
    axes[1].text(1, 100 / 15 + 1, 'random (1 in 15)', fontsize=8, color=TEXT_2)
    axes[1].set_ylabel('same-corruption neighbours (% of 10)')
    for ax in axes:
        ax.set_xticks(range(1, 13))
        ax.set_xlabel('layer')
    fig.suptitle(_wrap(title, 100), x=0.01, ha='left', fontweight='bold', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def dumbbell(t, a, b, label_a, label_b, title, xlabel, ref=None, fmt='{:.2f}'):
    """Per row of t (indexed by 'domain'): a -> b."""
    t = t.reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.3))
    if ref is not None:
        ax.axvline(ref[0], color=MUTED, lw=1, ls='--')
        ax.text(ref[0], len(t) - 0.4, ref[1], fontsize=8, color=TEXT_2, ha='center')
    ax.hlines(y, t[a], t[b], color=MUTED, lw=2, zorder=1)
    _dot(ax, t[a], y, BLUE, label_a)
    _dot(ax, t[b], y, '#eda100', label_b)
    ax.set_yticks(y, t.domain)
    ax.set_xlabel(xlabel)
    ax.set_title(_wrap(title))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    return fig


def patch_drop(t, title, floor=0.53):
    t = t.reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.3))
    ax.axvline(0, color=TEXT_2, lw=1)
    for f in (floor, -floor):
        ax.axvline(f, color=MUTED, lw=1, ls='--')
    ax.text(-floor, len(t) - 0.4, f'±{floor} floor', fontsize=8, color=TEXT_2, ha='right')
    _dot(ax, t.random_gain_pts, y, MUTED, 'drop 20% random patches')
    _dot(ax, t.relevance_gain_pts, y, RED, 'drop the 20% most relevant to the prediction')
    for yi, r in zip(y, t.itertuples()):
        ax.text(floor + 0.6, yi, f'{r.relevance_fixed:,} fixed / {r.relevance_broken:,} broken', va='center', fontsize=7.5, color=TEXT_2)
    ax.text(floor + 0.6, len(t) - 0.4, 'relevance drop:', fontsize=7.5, color=TEXT_2, fontweight='bold')
    ax.set_xlim(right=floor + 7.5)
    ax.set_yticks(y, t.domain)
    ax.set_xlabel('accuracy change vs zero-shot (points)')
    ax.set_title(_wrap(title))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    return fig


def _load224(path):
    from PIL import Image
    im = Image.open(path).convert('RGB')
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    w, h = im.size
    return np.asarray(im.crop(((w - 224) // 2, (h - 224) // 2, (w - 224) // 2 + 224, (h - 224) // 2 + 224)))


def _overlay(ax, img, rmap):
    m = np.clip(np.asarray(rmap, dtype=np.float32), 0, None).reshape(14, 14)
    m = m / max(m.max(), 1e-12)
    ax.imshow(img)
    ax.imshow(np.kron(m, np.ones((16, 16))), cmap='inferno', alpha=0.55, vmin=0, vmax=1)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


def gallery(a, rows_idx, title):
    """One row per corrupted image: clean | clean true-class map | corrupted | predicted (sink) map | true-class map."""
    cols = ['clean image', 'clean: true-class map', 'corrupted', 'corrupted: predicted-class map', 'corrupted: true-class map']
    fig, axes = plt.subplots(len(rows_idx), 5, figsize=(11, 2.3 * len(rows_idx)))
    for r, i in enumerate(rows_idx):
        ci = a.pair[i]
        clean_img, corr_img = _load224(a.clean.path.values[ci]), _load224(a.rows.path.values[i])
        axes[r, 0].imshow(clean_img)
        axes[r, 0].set_xticks([]), axes[r, 0].set_yticks([]), axes[r, 0].grid(False)
        _overlay(axes[r, 1], clean_img, a.C['rel_true'][ci])
        axes[r, 2].imshow(corr_img)
        axes[r, 2].set_xticks([]), axes[r, 2].set_yticks([]), axes[r, 2].grid(False)
        _overlay(axes[r, 3], corr_img, a.A['rel_pred'][i])
        _overlay(axes[r, 4], corr_img, a.A['rel_true'][i])
        axes[r, 0].set_ylabel(f'true: {a.names[a.y[i]][:22]}\n(clean pred: {a.names[a.pred_clean[ci]][:18]})', fontsize=7.5)
        axes[r, 2].set_xlabel(f'{a.domain[i]}', fontsize=7.5)
        axes[r, 3].set_xlabel(f'pred: {a.names[a.pred[i]][:24]}', fontsize=7.5)
        if r == 0:
            for c, name in enumerate(cols):
                axes[r, c].set_title(name, fontsize=8.5, fontweight='normal', loc='center')
    fig.suptitle(_wrap(title, 100), x=0.01, ha='left', fontweight='bold', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    return fig


def _diff_overlay(ax, img, d):
    """Signed 14x14 map d over a grey image: red = more relevance under Ramen, blue = less."""
    v = max(np.abs(d).max(), 1e-12)
    ax.imshow(img.mean(2), cmap='gray', vmin=0, vmax=255)
    ax.imshow(np.kron(d.reshape(14, 14), np.ones((16, 16))), cmap='RdBu_r', alpha=0.65, vmin=-v, vmax=v)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


def ramen_gallery(rm, rows_idx, title):
    """One row per captured image: clean | corrupted | zero-shot map | Ramen map | difference (Ramen - zero-shot)."""
    a, z = rm.a, rm.z
    cols = ['clean image', 'corrupted', 'zero-shot encoder,\nzero-shot class', "Ramen's adapted encoder,\nRamen's class",
            'difference\n(red = more under Ramen)']
    fig, axes = plt.subplots(len(rows_idx), 5, figsize=(11, 2.3 * len(rows_idx) + 0.6))
    p0, p1 = rm._norm(z['m0_zs']), rm._norm(z['m1_r'])
    for r, i in enumerate(rows_idx):
        p = int(rm.pos[i])
        clean_img, corr_img = _load224(a.clean.path.values[a.pair[p]]), _load224(a.rows.path.values[p])
        for c, im in ((0, clean_img), (1, corr_img)):
            axes[r, c].imshow(im)
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([]), axes[r, c].grid(False)
        _overlay(axes[r, 2], corr_img, z['m0_zs'][i])
        _overlay(axes[r, 3], corr_img, z['m1_r'][i])
        _diff_overlay(axes[r, 4], corr_img, p1[i] - p0[i])
        axes[r, 0].set_ylabel(f'true: {a.names[a.y[p]][:22]}', fontsize=7.5)
        sink = ' (sink error)' if a.group[p] == 'sink' else ''
        axes[r, 1].set_xlabel(f'{a.domain[p]}{sink}', fontsize=7.5)
        axes[r, 2].set_xlabel(f'zero-shot: {a.names[z["pred_zs"][i]][:22]}', fontsize=7.5)
        axes[r, 3].set_xlabel(f'Ramen: {a.names[z["pred_ramen"][i]][:22]}', fontsize=7.5)
        axes[r, 4].set_xlabel(f'map corr {_corr1(z["m0_zs"][i], z["m1_r"][i]):.2f}', fontsize=7.5)
        if r == 0:
            for c, name in enumerate(cols):
                axes[r, c].set_title(name, fontsize=8.5, fontweight='normal', loc='center')
    fig.suptitle(_wrap(title, 100), x=0.01, ha='left', fontweight='bold', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    return fig


def _corr1(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def category_dots(t, cols, labels, title, xlabel, ref=None):
    """Dot plot: one row per category (fixed / broken / unchanged), one dot per column."""
    colors = [BLUE, '#eda100', AQUA, MUTED]
    t = t.reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.6))
    if ref is not None:
        ax.axvline(ref[0], color=MUTED, lw=1, ls='--')
        ax.text(ref[0], len(t) - 0.55, ref[1], fontsize=8, color=TEXT_2, ha='center')
    for c, lab, col in zip(cols, labels, colors):
        _dot(ax, t[c], y, col, lab, s=80)
    ax.set_yticks(y, [f'{c} ({n:,})' for c, n in zip(t.category, t.images)])
    ax.set_ylim(-0.6, len(t) - 0.3)
    ax.set_xlabel(xlabel)
    ax.set_title(_wrap(title))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=len(cols), fontsize=8, frameon=False)
    return fig
