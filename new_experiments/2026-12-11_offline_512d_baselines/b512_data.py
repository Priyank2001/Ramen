"""Read-only loader for cached 512-D features, text heads, and exact batch-100 fp16 logits.

Usage:
    from b512_data import CachedFeatures
    data = CachedFeatures('EuroSAT', limit=500)
    frame = data.frame()
    feats, logits = data.features_and_logits('NoAdapt', device='cuda')
"""
import os
import numpy as np
import pandas as pd
import torch

from b512_configs import CACHE_DIR, DATASETS, SOURCES, TEXT_DIR


class CachedFeatures:
    """Seed-0 cached NoAdapt and Ramen 512-D embeddings + text head, aligned by stream position."""

    def __init__(self, dataset, seed=0, cache_dir=CACHE_DIR, text_dir=TEXT_DIR, limit=None):
        self.dataset = dataset
        self.seed = seed
        self.limit = limit
        self.spec = DATASETS[dataset]
        self.prefix = os.path.join(
            cache_dir, f"{dataset}_{self.spec['model']}_mixed_nall_bs100_s{seed}_"
        )
        # Keep exact head as used by Ramen (no renormalisation) so fp16 logits match 100.00%.
        self.text_head = np.load(os.path.join(text_dir, f'{dataset}_text_features.npy')).astype(np.float32)
        self.num_classes, self.feat_dim = self.text_head.shape

    def _rows(self):
        return slice(None, self.limit)

    def _pkl(self, name):
        return pd.read_pickle(self.prefix + name + '.pkl').iloc[self._rows()].reset_index(drop=True)

    def frame(self):
        """Stream-ordered DataFrame with label, domain, cached NoAdapt and Ramen predictions."""
        ramen = self._pkl('Ramen')
        zs = self._pkl('NoAdapt')
        assert (ramen['position'].to_numpy() == np.arange(len(ramen))).all(), 'Ramen cache not in stream order'
        assert (zs['domain_idx'].to_numpy() == ramen['domain_idx'].to_numpy()).all()
        assert (zs['sample_idx'].to_numpy() == ramen['sample_idx'].to_numpy()).all()
        out = ramen[['position', 'batch', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        out['ramen_pred'] = ramen['pred'].to_numpy()
        out['zs_pred'] = zs['pred'].to_numpy()
        return out

    def features_and_logits(self, source, device='cuda', chunk=100):
        """Return unit-norm float32 features (N, D) and exact fp16-matched float32 logits (N, C).

        Computes 100 * feats @ W.T in fp16 batches of 100 on GPU (identical to CLIPModelForBySampleTTA)
        so argmax reproduces the cached NoAdapt/Ramen predictions on 100.00% of images.
        """
        assert source in SOURCES, source
        feats_mm = np.load(self.prefix + source + '_feats.npy', mmap_mode='r')[self._rows()]
        feats_f16 = np.array(feats_mm, dtype=np.float16)
        n = len(feats_f16)
        use_dev = device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu'
        W_h = torch.from_numpy(self.text_head).to(use_dev).half()
        logits = np.empty((n, self.num_classes), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, n, chunk):
                x = torch.from_numpy(feats_f16[a:a + chunk]).to(use_dev)
                logits[a:a + chunk] = (100.0 * x @ W_h.T).float().cpu().numpy()
        feats_f32 = feats_f16.astype(np.float32)
        # Normalise to exact unit norm for fp32 cosine/distance ops (cached fp16 norms are ~1.000).
        norms = np.linalg.norm(feats_f32, axis=1, keepdims=True)
        feats_f32 = feats_f32 / np.maximum(norms, 1e-8)
        return feats_f32, logits
