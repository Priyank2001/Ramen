"""Cross-dataset tables and plots for the all-dataset DINOv2 push experiment (used by the notebook).

Usage:
    from dpa_report import Report
    r = Report()                       # loads every dataset that has a finished sweep
    r.overview(); r.sanity(); r.sweep_matrix(); r.seed_summary(); r.plot_seed_gains()
    r.arm_speed(); r.plot_arm_speed(); r.timing(); r.plot_cost_vs_gain()
"""
import os
import sys

import numpy as np
import pandas as pd

from dpa_configs import DATASETS, DINO_PUSH_DIR, HELD_OUT

sys.path.insert(0, DINO_PUSH_DIR)
from speed_report import SpeedReport  # noqa: E402
from dpa_harness import AllDataset  # noqa: E402

ARM_ORDER = ['ramen', 'zs_prob', 'clip_dist_keep', 'dino_search', 'dino_dist_keep', 'dino_cm', 'dino_blend',
             'dino_blend_noself', 'dino_global_m64', 'ctrl_perm_dino', 'oracle_true_q']


class SpeedFromCsv(SpeedReport):
    """SpeedReport on an in-memory per-arm timing frame (bench_speed / SweepWithSpeed CSV)."""

    def __init__(self, dataset, df, n_images, acc_table=None):
        self.dataset, self.df, self.acc = dataset, df, acc_table
        self.n_images = n_images
        self.n_batches = int(np.ceil(n_images / 100))


class Report:
    def __init__(self, datasets=None):
        self.ds = {}
        for name in (datasets or DATASETS):
            a = AllDataset(name)
            try:
                a.load_sweep()
            except FileNotFoundError:
                continue
            self.ds[name] = a
        self._tables = {k: a.table() for k, a in self.ds.items()}

    def label(self, k):
        return DATASETS[k]['label'] + (' (held-out)' if k in HELD_OUT else '')

    # ------------------------------------------------------------------ data
    def overview(self):
        rows = []
        for k, a in self.ds.items():
            f = a.frame()
            n = len(f)
            zs = int((f['zero_shot'] == f['label']).sum())
            rm = int((f['cached_ramen'] == f['label']).sum())
            rows.append(dict(Dataset=self.label(k), Model=a.cfg['model'], Classes_present=len(a.exp.results['NoAdapt']['label'].unique()),
                             Images=f'{n:,}', Domains=f['domain'].nunique(),
                             ZeroShot_right=f'{zs:,} of {n:,} ({zs / n:.1%})', Ramen_right=f'{rm:,} of {n:,} ({rm / n:.1%})',
                             floor_server=a.floor_server, floor_3090=a.cfg['floor_3090'], floor_used=a.floor))
        return pd.DataFrame(rows).round(3)

    def sanity(self):
        rows = []
        for k, a in self.ds.items():
            out, n = a.sanity_check()
            rows.append({'Dataset': self.label(k), **{c: f'{v:,} of {n:,} ({100 * v / n:.2f}%)' for c, v in out.items()}})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ accuracy
    def sweep_matrix(self, col='vs_Ramen'):
        """Seed-0 sweep: arm x dataset of `col` (vs_Ramen in points, or Acc)."""
        m = pd.DataFrame({self.label(k): t.set_index('Arm')[col] for k, t in self._tables.items()})
        return m.reindex(['NoAdapt (zero-shot)'] + ARM_ORDER)

    def seed_summary(self):
        return pd.DataFrame([a.seed_summary() for a in self.ds.values()]).round(3)

    def seed_table(self):
        out = []
        for k, a in self.ds.items():
            t = a.seed_table()
            t.insert(0, 'Dataset', self.label(k))
            out.append(t)
        return pd.concat(out, ignore_index=True).round(2)

    def plot_seed_gains(self, title):
        import matplotlib.pyplot as plt
        s = self.seed_summary()
        s = s[s['seeds'] > 0].reset_index(drop=True)
        if not len(s):
            print('no seed runs yet')
            return
        tabs = {self.label(k): a.seed_table().dropna() for k, a in self.ds.items()}
        fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(s) + 1.4))
        for yi, row in s.iterrows():
            ax.plot([-row['floor_used'], row['floor_used']], [yi, yi], color='#d0d0d0', lw=9, solid_capstyle='butt', zorder=1)
            g = tabs[self._lab(row['Dataset'])]['gain'].to_numpy()
            ax.scatter(g, np.full(len(g), yi), color='#7f7f7f', s=14, zorder=2)
            c = '#2ca02c' if row['verdict'] == 'works' else ('#d62728' if row['verdict'] == 'hurts' else '#1f77b4')
            ax.scatter([row['gain_mean']], [yi], color=c, s=70, zorder=3)
            ax.annotate(f"{row['gain_mean']:+.2f} ± {row['gain_std']:.2f}  ({row['positive']} seeds +, floor {row['floor_used']:.2f})",
                        (row['gain_mean'], yi), xytext=(8, 7), textcoords='offset points', fontsize=8)
        ax.axvline(0, color='#333', lw=1, ls='--')
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels([self._lab(d) for d in s['Dataset']], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('dino_cm − Ramen, domain-averaged accuracy (pts); grey band = ±floor, small dots = seeds 0–4')
        ax.set_title(title, fontweight='bold')
        ax.grid(axis='x', alpha=0.25)
        fig.tight_layout()
        plt.show()

    def _lab(self, label):
        for k in self.ds:
            if DATASETS[k]['label'] == label or self.label(k) == label:
                return self.label(k)
        return label

    # ------------------------------------------------------------------ speed
    def speed_reports(self):
        out = {}
        for k, a in self.ds.items():
            df = a.speed_csv()
            if df is not None:
                out[k] = SpeedFromCsv(k, df, len(a.frame()), acc_table=self._tables[k])
        return out

    def arm_speed(self):
        """Stand-alone per-arm cost: ms per batch and ratio to Ramen, per dataset."""
        cols = {}
        for k, r in self.speed_reports().items():
            t = r.arm_table().set_index('Arm')
            cols[(self.label(k), 'ms/batch')] = t['total_ms_per_batch']
            cols[(self.label(k), 'x Ramen')] = t['x_Ramen']
        return pd.DataFrame(cols).reindex(ARM_ORDER)

    def stage_speed(self):
        return pd.DataFrame({self.label(k): r.stage_table().set_index('Stage')['ms_per_batch']
                             for k, r in self.speed_reports().items()})

    def pred_match(self):
        return pd.DataFrame({self.label(k): r.arm_table().set_index('Arm')['pred_match_%']
                             for k, r in self.speed_reports().items()}).reindex(ARM_ORDER)

    def plot_arm_speed(self, title, ncols=4):
        """Stacked per-batch cost per arm (stand-alone), one panel per dataset, ratio to Ramen in the labels."""
        import matplotlib.pyplot as plt
        reps = self.speed_reports()
        comps = [('t_fwdbwd', 'CLIP fwd+bwd', '#9e9e9e'), ('t_write', 'cache write', '#c7c7c7'),
                 ('t_dino', 'DINOv2 embed', '#2ca02c'), ('t_push', 'push vector', '#ff7f0e'),
                 ('t_step_reforward', 'step + re-forward', '#1f77b4')]
        nrows = int(np.ceil(len(reps) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.3 * nrows), squeeze=False)
        for ax in axes.flat[len(reps):]:
            ax.axis('off')
        for ax, (k, r) in zip(axes.flat, reps.items()):
            d = r._per_batch()
            d['t_dino'] = d['t_dino'] * d['uses_dino']
            m = 1000 * d.groupby('arm', sort=False)[[c for c, _, _ in comps]].mean().reindex(ARM_ORDER)
            y = np.arange(len(m))
            left = np.zeros(len(m))
            for c, name, col in comps:
                ax.barh(y, m[c], left=left, color=col, label=name)
                left += m[c].to_numpy()
            ramen = left[0]
            for yi, tot in enumerate(left):
                ax.text(tot, yi, f' {tot:.0f} ({tot / ramen:.2f}×)', va='center', fontsize=7)
            ax.set_yticks(y)
            ax.set_yticklabels(m.index, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, left.max() * 1.4)
            ax.set_xlabel('ms per 100-image batch', fontsize=8)
            ax.set_title(self.label(k), fontsize=10)
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=len(comps), fontsize=9, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(title, fontweight='bold', y=1.0)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        plt.show()

    def plot_sweep(self, title, ncols=4):
        """Seed-0 sweep: each arm's gain over Ramen vs the dataset's floor, one panel per dataset."""
        import matplotlib.pyplot as plt
        nrows = int(np.ceil(len(self.ds) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.4 * nrows), squeeze=False)
        for ax in axes.flat[len(self.ds):]:
            ax.axis('off')
        for ax, (k, a) in zip(axes.flat, self.ds.items()):
            tb = self._tables[k].set_index('Arm').reindex(ARM_ORDER[1:-1])
            y = np.arange(len(tb))
            ax.axvspan(-a.floor, a.floor, color='#e0e0e0', alpha=0.7)
            ax.axvline(0, color='#333', lw=1, ls='--')
            for yi, (arm, row) in enumerate(tb.iterrows()):
                c = '#d62728' if arm.startswith('ctrl') else ('#2ca02c' if 'dino' in arm else '#1f77b4')
                ax.scatter([row['vs_Ramen']], [yi], color=c, s=40, zorder=3)
                ax.annotate(f"{row['vs_Ramen']:+.2f}", (row['vs_Ramen'], yi), xytext=(4, 0), textcoords='offset points',
                            va='center', fontsize=7)
            ax.set_yticks(y)
            ax.set_yticklabels(tb.index, fontsize=8)
            ax.invert_yaxis()
            orc = self._tables[k].set_index('Arm').loc['oracle_true_q', 'vs_Ramen']
            ax.set_title(f'{self.label(k)}\nfloor {a.floor:.2f}, ORACLE {orc:+.1f}', fontsize=9)
            ax.set_xlabel('Δ vs Ramen (pts), seed 0', fontsize=8)
            ax.grid(axis='x', alpha=0.25)
        fig.suptitle(title, fontweight='bold', y=1.0)
        fig.tight_layout()
        plt.show()

    def timing(self):
        rows = []
        for k, a in self.ds.items():
            t = a.timing_table()
            if not len(t):
                continue
            t.insert(0, 'Dataset', self.label(k))
            rows.append(t)
        return pd.concat(rows, ignore_index=True).round(3) if rows else pd.DataFrame()

    def plot_cost_vs_gain(self, title):
        import matplotlib.pyplot as plt
        t = self.timing()
        if not len(t):
            print('no timing runs yet')
            return
        s = self.seed_summary().set_index('Dataset')
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for k, a in self.ds.items():
            lab = self.label(k)
            tt = t[(t['Dataset'] == lab) & (t['Run'] == 'dino_cm')]
            if not len(tt) or DATASETS[k]['label'] not in s.index:
                continue
            x, y = tt['x_Ramen'].values[0], s.loc[DATASETS[k]['label'], 'gain_mean']
            fl = s.loc[DATASETS[k]['label'], 'floor_used']
            ax.errorbar(x, y, yerr=fl, fmt='o', color='#2ca02c' if y > fl else ('#d62728' if y < -fl else '#1f77b4'),
                        ecolor='#bbbbbb', capsize=4)
            ax.annotate(lab, (x, y), xytext=(6, 4), textcoords='offset points', fontsize=8)
        ax.axhline(0, color='#333', lw=1, ls='--')
        ax.axvline(1, color='#999', lw=1, ls=':')
        ax.set_xlabel('dino_cm end-to-end wall-clock / Ramen (clean seed-0 pass)')
        ax.set_ylabel('dino_cm − Ramen (pts, mean of seeds 0–4); bar = ±floor')
        ax.set_title(title, fontweight='bold')
        ax.grid(alpha=0.25)
        fig.tight_layout()
        plt.show()


def domain_table(a, seeds=(0, 1, 2, 3, 4)):
    """Per-domain accuracy of Ramen and dino_cm, mean over seeds, with the paired gain and its range (counts too)."""
    rows = []
    for s in seeds:
        r = pd.read_pickle(a._cache('Ramen', s))
        d = pd.read_pickle(a._cache('dino_cm', s))
        for dom, gr in r.groupby('domain', observed=True):
            gd = d[d['domain'] == dom]
            rows.append(dict(domain=dom, seed=s, images=len(gr), Ramen=100 * gr['correct'].mean(),
                             dino_cm=100 * gd['correct'].mean(), ramen_right=int(gr['correct'].sum()),
                             dino_right=int(gd['correct'].sum())))
    t = pd.DataFrame(rows)
    t['gain'] = t['dino_cm'] - t['Ramen']
    out = t.groupby('domain', sort=False).agg(images=('images', 'first'), Ramen=('Ramen', 'mean'), dino_cm=('dino_cm', 'mean'),
                                              gain=('gain', 'mean'), gain_min=('gain', 'min'), gain_max=('gain', 'max'),
                                              extra_right_s0=('dino_right', 'first'))
    s0 = t[t['seed'] == seeds[0]].set_index('domain')
    out['extra_right_s0'] = (s0['dino_right'] - s0['ramen_right']).reindex(out.index)
    return out.round(2)
