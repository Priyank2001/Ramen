"""Per-arm wall-clock tables and plots from bench_speed.py output (speed/<dataset>_..._speed.csv).

Usage:
    from speed_report import SpeedReport
    sr = SpeedReport('ImageNetC5K', acc_table=e.table())   # acc_table optional: adds vs_Ramen accuracy
    sr.stage_table(); sr.arm_table(); sr.log_check()
    SpeedReport.plot(reports)
"""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SPEED_DIR = os.path.join(HERE, 'speed')
LOG_DIR = os.path.join(HERE, 'logs')
LOG_OF = {'EuroSAT': 'full_gpu0.log', 'ImageNetC5K': 'full_gpu0.log', 'ImageNetVariants': 'full_inv_gpu1.log'}
STAGES = [('t_fwdbwd', 'CLIP forward + entropy backward + per-sample grads'),
          ('t_write', 'cache write (CLIP + DINO key)'),
          ('t_dino', 'DINOv2 ViT-B/14 embed (DINO arms only)'),
          ('t_step_reforward', 'sign step + adapted CLIP forward'),
          ('t_noadapt', 'zero-shot CLIP forward (NoAdapt)')]


class SpeedReport:
    def __init__(self, dataset, acc_table=None):
        paths = glob.glob(os.path.join(SPEED_DIR, f'{dataset}_*_nall_*_speed.csv'))
        assert paths, f'no speed CSV for {dataset}'
        self.dataset = dataset
        self.df = pd.read_csv(paths[0])
        self.acc = acc_table
        self.n_images = int(pd.read_pickle(paths[0].replace('_speed_bench_speed.csv', '_speed_bench.pkl')).shape[0])
        self.n_batches = int(np.ceil(self.n_images / 100))

    def _per_batch(self):
        d = self.df.copy()
        d['t_total'] = (d['t_fwdbwd'] + d['t_write'] + d['t_push'] + d['t_step_reforward']
                        + d['t_dino'] * d['uses_dino'])
        return d

    def stage_table(self):
        """Shared stages, mean ms per 100-image batch over the timed batches."""
        b = self.df.drop_duplicates('batch')
        rows = [dict(Stage=desc, ms_per_batch=1000 * b[k].mean()) for k, desc in STAGES if k != 't_step_reforward']
        rows.insert(3, dict(Stage=dict(STAGES)['t_step_reforward'],
                            ms_per_batch=1000 * self.df['t_step_reforward'].mean()))
        return pd.DataFrame(rows).round(1)

    def arm_table(self):
        d = self._per_batch()
        g = d.groupby('arm', sort=False)
        ramen_tot = g['t_total'].mean()['ramen']
        out = pd.DataFrame({
            'DINO': g['uses_dino'].first().map({True: 'yes', False: ''}),
            'push_ms': 1000 * g['t_push'].mean(),
            'push_ms_last': 1000 * d[d['batch'] == d['batch'].max()].set_index('arm')['t_push'],
            'total_ms_per_batch': 1000 * g['t_total'].mean(),
            'img_per_s': 100.0 / g['t_total'].mean(),
            'x_Ramen': g['t_total'].mean() / ramen_tot,
            'stream_min': g['t_total'].mean() * self.n_batches / 60.0,
            'pred_match_%': 100 * g['pred_match'].mean(),
        })
        if self.acc is not None:
            out['vs_Ramen_acc'] = self.acc.set_index('Arm')['vs_Ramen']
        out.index.name = 'Arm'
        return out.reset_index().round({'push_ms': 1, 'push_ms_last': 1, 'total_ms_per_batch': 1, 'img_per_s': 1,
                                        'x_Ramen': 2, 'stream_min': 1, 'pred_match_%': 2})

    def log_check(self):
        """Throughput of the real full runs (tqdm totals; includes data loading) vs this benchmark's estimate."""
        text = open(os.path.join(LOG_DIR, LOG_OF[self.dataset])).read().replace('\r', '\n')
        rows = []
        for name in ('NoAdapt', 'Ramen', 'dino_push_sweep'):
            hits = re.findall(rf'^{name}: 100%\|[^|]*\| {self.n_batches}/{self.n_batches} \[([\d:]+)<', text, re.M)
            if not hits:
                continue
            secs = sum(int(x) * 60 ** i for i, x in enumerate(reversed(hits[-1].split(':'))))
            rows.append(dict(Run=name, logged_min=secs / 60, logged_ms_per_batch=1000 * secs / self.n_batches))
        t = self.arm_table().set_index('Arm')
        b = self.df.drop_duplicates('batch')
        bench = {'NoAdapt': 1000 * b['t_noadapt'].mean(), 'Ramen': t.loc['ramen', 'total_ms_per_batch']}
        out = pd.DataFrame(rows)
        out['bench_ms_per_batch'] = out['Run'].map(bench)
        return out.round(1)

    @staticmethod
    def plot(reports, labels, title='Per-arm cost per 100-image batch'):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(reports), figsize=(5.2 * len(reports), 4.6), sharey=True)
        comps = [('t_fwdbwd', 'CLIP fwd+bwd', '#9e9e9e'), ('t_write', 'cache write', '#c7c7c7'),
                 ('t_dino', 'DINOv2 embed', '#2ca02c'), ('t_push', 'push vector', '#ff7f0e'),
                 ('t_step_reforward', 'step + re-forward', '#1f77b4')]
        for ax, r, lab in zip(axes, reports, labels):
            d = r._per_batch()
            d['t_dino'] = d['t_dino'] * d['uses_dino']
            m = 1000 * d.groupby('arm', sort=False)[[c for c, _, _ in comps]].mean()
            y = np.arange(len(m))
            left = np.zeros(len(m))
            for c, name, col in comps:
                ax.barh(y, m[c], left=left, color=col, label=name)
                left += m[c].to_numpy()
            ramen = left[list(m.index).index('ramen')]
            for yi, tot in enumerate(left):
                ax.text(tot, yi, f' {tot:.0f} ms ({tot / ramen:.2f}×)', va='center', fontsize=8)
            ax.set_yticks(y)
            ax.set_yticklabels(m.index, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, left.max() * 1.35)
            ax.set_xlabel('ms per 100-image batch (A5000)')
            ax.set_title(lab)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=len(comps), fontsize=9, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(title, fontweight='bold', y=1.02)
        fig.tight_layout()
        plt.show()
