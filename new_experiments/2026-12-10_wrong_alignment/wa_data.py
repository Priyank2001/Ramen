"""Cached inputs of the wrong-image alignment analysis (read-only, CPU only).

Usage:
    from wa_data import DATASETS, CachedRun
    run = CachedRun('ImageNetC5K')
    frame = run.frame()                  # one row per image, stream order: label, domain, Ramen pred, probe fields
    p0, p1 = run.probs()                 # (N, C) float32 memmaps: zero-shot (NoAdapt) and Ramen softmax

All inputs come from the October 3090 cache in ../results/ (seed 0). The `ga_probe` run (2026-11-18_grad_alignment)
predicts exactly what Ramen predicts on every image (checked in `frame`), so its oracle cosines belong to these logits.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), 'results')

# model, noise floor (2 x range of Ramen accuracy over seeds 0-4, domain-averaged, 3090 cache)
DATASETS = {
    'ImageNetC5K': dict(model='clip_vitbase16', floor=0.54, label='ImageNet-C 5K'),
    'DomainNet': dict(model='clip_vitbase32', floor=0.11, label='DomainNet'),
    'EuroSAT': dict(model='clip_vitbase16', floor=1.51, label='EuroSAT'),
}
PROBE_FIELDS = ('cos_step', 'cos_update', 'cos_update_shuffled', 'cos_self', 'norm_ce', 'p_true_zs', 'zs_pred',
                'part_true', 'part_zs', 'part_other', 'part_self')


class CachedRun:
    """The seed-0 NoAdapt / Ramen / ga_probe caches of one dataset, aligned by stream position."""

    def __init__(self, dataset, seed=0, results_dir=RESULTS):
        self.dataset = dataset
        self.spec = DATASETS[dataset]
        self.prefix = os.path.join(results_dir, f"{dataset}_{self.spec['model']}_mixed_nall_bs100_s{seed}_")

    def _pkl(self, name):
        return pd.read_pickle(self.prefix + name + '.pkl')

    def probs(self):
        return (np.load(self.prefix + 'NoAdapt_probs.npy', mmap_mode='r'),
                np.load(self.prefix + 'Ramen_probs.npy', mmap_mode='r'))

    def probe_table(self):
        stats = pd.read_pickle(self.prefix + 'ga_probe_stats.pkl')['probe']
        return pd.DataFrame({k: np.concatenate([b[k] for b in stats]) for k in PROBE_FIELDS + ('label',)})

    def frame(self):
        """One row per image in stream order. zs_pred_probe = the class Ramen filed the image under."""
        ramen, zs, probe = self._pkl('Ramen'), self._pkl('NoAdapt'), self._pkl('ga_probe')
        for df in (ramen, zs, probe):
            assert (df['position'].to_numpy() == np.arange(len(df))).all(), 'cache not in stream order'
        assert (probe['pred'].to_numpy() == ramen['pred'].to_numpy()).all(), 'ga_probe != Ramen'
        rec = self.probe_table()
        assert (rec['label'].to_numpy() == ramen['label'].to_numpy()).all(), 'probe log not in stream order'
        out = ramen[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        out['ramen_pred'] = ramen['pred'].to_numpy()
        out['noadapt_pred'] = zs['pred'].to_numpy()
        for k in PROBE_FIELDS:
            out[k if k != 'zs_pred' else 'zs_pred_probe'] = rec[k].to_numpy()
        return out
