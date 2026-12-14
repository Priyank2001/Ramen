"""
Re-runs Ramen (seed 0, ImageNet-C 5K mixed stream, the cached run's config) and records, for chosen stream positions,
the per-image adapted LayerNorm parameters that produced Ramen's prediction. Ramen itself is unchanged: RamenCapture
only reads the parameters after the optimizer step and before Ramen resets them.

    CUDA_VISIBLE_DEVICES=2 setsid nohup python ramen_capture.py > logs/ramen_capture.log 2>&1 &   # ~15 min

Chosen positions (fixed seed 0, from the cached NoAdapt / Ramen predictions): 200 fixed (zero-shot wrong, Ramen right),
200 broken (zero-shot right, Ramen wrong), 200 unchanged (Ramen prediction == zero-shot prediction).
Writes OUT/ramen_capture.npz: position, category, names (26 LayerNorms), weight / bias (n, 26, 768) fp16.
Sanity: the re-run's predictions must equal the cached Ramen run's (printed).
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis (puts src/ on the path)
from ramen_analysis import EXPERIMENTS  # noqa: E402
from methods.Ramen import Ramen  # noqa: E402
from models.ModelForBySampleTTA import BySampleLayerNorm  # noqa: E402

from pairs import NOADAPT, OUT, RESULTS  # noqa: E402

RAMEN = os.path.join(RESULTS, 'ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s0_Ramen.pkl')
RUN = 'sink_anatomy_ramen_capture'
N_PER = 200


def choose_positions(seed=0):
    zs, ra = pd.read_pickle(NOADAPT), pd.read_pickle(RAMEN)
    y, pz, pr = zs.label.values, zs.pred.values, ra.pred.values
    cats = {'fixed': (pz != y) & (pr == y), 'broken': (pz == y) & (pr != y), 'unchanged': pr == pz}
    rng = np.random.default_rng(seed)
    pos, cat = [], []
    for c, m in cats.items():
        p = np.sort(rng.choice(np.flatnonzero(m), N_PER, replace=False))
        pos.append(p)
        cat += [c] * N_PER
    return np.concatenate(pos), np.array(cat)


class RamenCapture(Ramen):
    """Ramen, plus a read-out of the per-sample LayerNorm parameters after the step for chosen stream positions."""

    def __init__(self, model, datasets, args, positions):
        super().__init__(model, datasets, args)
        self.wanted = {int(p): i for i, p in enumerate(positions)}
        self.norms = [(n, m) for n, m in self.model.model.named_modules() if isinstance(m, BySampleLayerNorm)]
        n, d = len(positions), self.norms[0][1].weight.shape[0]
        self.W = np.zeros((n, len(self.norms), d), np.float16)
        self.B = np.zeros_like(self.W)
        self.preds = []
        step = self.model.step_and_zero_grad

        def step_then_read():
            step()
            start = self.counter - self.norms[0][1].recent_B   # counter was advanced by B before the step
            for b in range(self.norms[0][1].recent_B):
                i = self.wanted.get(start + b)
                if i is not None:
                    for j, (_, m) in enumerate(self.norms):
                        self.W[i, j] = m.weight_by_sample[b].detach().float().cpu().numpy()
                        self.B[i, j] = m.bias_by_sample[b].detach().float().cpu().numpy()

        self.model.step_and_zero_grad = step_then_read

    def forward(self, x):
        logits = super().forward(x)
        self.preds.append(logits.argmax(-1).cpu().numpy())
        return logits


class CaptureMixin:
    positions = None
    method = None

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg('Ramen'), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        self.method = RamenCapture(deepcopy(self.clip), self.datasets, args, self.positions)
        return self.method


def main():
    pos, cat = choose_positions()
    base = EXPERIMENTS['ImageNetC5K']
    exp = type('CaptureImageNetC5K', (CaptureMixin, base), {})(tta_mode='mixed', batch_size=100, seed=0,
                                                               model='clip_vitbase16', num_workers=16)
    exp.positions = pos
    exp.load()
    res = exp.run('Ramen', name=RUN, use_cache=False)
    cached = pd.read_pickle(RAMEN)
    same = (res.pred.values == cached.pred.values).mean()
    print(f're-run vs cached Ramen predictions: {100 * same:.2f}% identical of {len(cached):,}', flush=True)
    m = exp.method
    np.savez(os.path.join(OUT, 'ramen_capture.npz'), position=pos, category=cat, names=np.array([n for n, _ in m.norms]),
             weight=m.W, bias=m.B)
    print(f'wrote {len(pos)} images x {len(m.norms)} LayerNorms; unfilled rows: {int((np.abs(m.W).sum((1, 2)) == 0).sum())}')


if __name__ == '__main__':
    main()
