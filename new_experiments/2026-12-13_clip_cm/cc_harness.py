"""Runs, gates and seed-0 comparison tables for clip_cm vs dino_cm vs Ramen.

Usage:
    from cc_harness import ClipCMDataset
    d = ClipCMDataset('EuroSAT')
    d.run(CLIP_CM_RUN, 0)    # deployed clip_cm, seed 0 (skipped if cached)
    d.run(GATE_RUN, 0); d.gate()   # zs_prob through clip_cm's code path == the sweep's zs_prob column (100.00%)
    d.summary()              # one row: accuracies, gains, retained share of dino_cm's gain, floor, offline readouts

NoAdapt, Ramen and dino_cm (seeds 0-4) and the seed-0 sweep (pkl + _dp.npz) are symlinked read-only from
2026-12-12_dino_push_all/results (or smoke/).
"""
import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from cc_configs import (CLIP_CM_ALGO, CLIP_CM_CFG, CLIP_CM_RUN, DATASETS, DINO_CM_RUN, DPA_RESULTS, DPA_SMOKE, GATE_ALGO,
                        GATE_CFG, GATE_RUN, RESULTS_DIR, SEEDS, SMOKE_DIR, SWEEP_RUN)
from cc_methods import CC_METHODS
from dpa_configs import DATA_ROOT
from dpa_datasets import EXPERIMENT_CLASSES
from dpa_harness import AllDataset, LocalMethodsMixin, StreamClock, domain_avg

ALGO = {CLIP_CM_RUN: (CLIP_CM_ALGO, CLIP_CM_CFG), GATE_RUN: (GATE_ALGO, GATE_CFG)}


class ClipCMMethodsMixin(LocalMethodsMixin):
    """Builds CC_METHODS locally (Ramen.yaml config, StreamClock-wrapped); everything else as 12-12 does."""

    def build_method(self, algo, cfg=None):
        if algo not in CC_METHODS:
            return super().build_method(algo, cfg)
        cls = type(f'Clocked{CC_METHODS[algo].__name__}', (StreamClock, CC_METHODS[algo]), {})
        args = SimpleNamespace(config={**self._load_cfg('Ramen'), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return cls(deepcopy(self.clip), self.datasets, args)


def make_cc_exp(dataset, seed=0, results_dir=RESULTS_DIR, n_per_domain=None):
    d = DATASETS[dataset]
    base = EXPERIMENT_CLASSES[dataset]
    cls = type(f'CC{base.__name__}', (ClipCMMethodsMixin, base), {})
    os.makedirs(results_dir, exist_ok=True)
    return cls(data_root=DATA_ROOT, results_dir=results_dir, model=d['model'], num_workers=d['num_workers'],
               tta_mode='mixed', batch_size=100, n_per_domain=n_per_domain, seed=seed)


class ClipCMDataset:
    def __init__(self, dataset, n_per_domain=None):
        self.dataset = dataset
        self.label = DATASETS[dataset]['label']
        self.n_per_domain = n_per_domain
        smoke = n_per_domain is not None
        self.results_dir = SMOKE_DIR if smoke else RESULTS_DIR
        self.src_dir = DPA_SMOKE if smoke else DPA_RESULTS
        os.makedirs(self.results_dir, exist_ok=True)
        self._link_baselines()

    # ------------------------------------------------------------------ caches
    def path(self, run, seed):
        return make_cc_exp(self.dataset, seed, self.results_dir, self.n_per_domain)._cache_path(run)

    def _link_baselines(self):
        dsts = [self.path(r, s) for s in SEEDS for r in ('NoAdapt', 'Ramen', DINO_CM_RUN)]
        sweep = self.path(SWEEP_RUN, 0)
        dsts += [sweep, sweep[:-4] + '_dp.npz']
        for dst in dsts:
            src = os.path.realpath(os.path.join(self.src_dir, os.path.basename(dst)))
            if os.path.exists(src) and not os.path.lexists(dst):
                os.symlink(src, dst)

    def frame(self, run, seed):
        p = self.path(run, seed)
        return pd.read_pickle(p).sort_values('position').reset_index(drop=True) if os.path.exists(p) else None

    def log(self, run, seed, suffix):
        """A run's per-image npz log, reordered to position order (as run_dino_push.frame does)."""
        p = self.path(run, seed)
        q = p[:-4] + suffix
        if not (os.path.exists(p) and os.path.exists(q)):
            return None
        order = pd.read_pickle(p)['position'].to_numpy().argsort()
        L = dict(np.load(q, allow_pickle=True))
        return {k: (v[order] if v.ndim and len(v) == len(order) else v) for k, v in L.items()}

    # ------------------------------------------------------------------ runs
    def run(self, run, seed, use_cache=True):
        e = make_cc_exp(self.dataset, seed, self.results_dir, self.n_per_domain)
        if use_cache and os.path.exists(e._cache_path(run)):
            return pd.read_pickle(e._cache_path(run))
        algo, cfg = ALGO[run]
        e.load()
        df = e.run(algo, name=run, cfg=cfg, use_cache=False)
        del e
        torch.cuda.empty_cache()
        return df

    # ------------------------------------------------------------------ gate
    def gate(self):
        """Seed 0: gate run == sweep zs_prob column; labels == Ramen's; stored second key == CLIP key (both runs)."""
        ramen, sw = self.frame('Ramen', 0), self.log(SWEEP_RUN, 0, '_dp.npz')
        n = len(ramen)
        out = {}
        g = self.frame(GATE_RUN, 0)
        if g is not None and sw is not None:
            j = [str(a) for a in sw['arms']].index('zs_prob')
            out['gate (zs_prob path) == sweep zs_prob'] = int((g['pred'].to_numpy() == sw['pred'][:, j]).sum())
            out['gate labels == Ramen labels'] = int((g['label'].to_numpy() == ramen['label'].to_numpy()).sum())
        for run in (GATE_RUN, CLIP_CM_RUN):
            L = self.log(run, 0, '_cc.npz')
            if L is not None:
                out[f'{run}: second key == CLIP key in every slot'] = n if bool(L['keys_identical']) else 0
        for k, v in out.items():
            print(f'  [GATE {self.dataset}] {k}: {v:,} of {n:,} ({100 * v / n:.4f}%)', flush=True)
        return out, n

    # ------------------------------------------------------------------ tables
    def acc(self, run, seed):
        f = self.frame(run, seed)
        return None if f is None else domain_avg(f['pred'].to_numpy() == f['label'].to_numpy(), f['domain'].to_numpy())

    def floor(self):
        return AllDataset(self.dataset).floor if self.n_per_domain is None else np.nan

    def summary(self, seed=0):
        """One row: seed-0 accuracies, gains, retained share, floor, screen verdict and offline/queue-weight readouts."""
        f = {r: self.frame(r, seed) for r in ('NoAdapt', 'Ramen', DINO_CM_RUN, CLIP_CM_RUN)}
        if f[CLIP_CM_RUN] is None:
            return dict(Dataset=self.label, verdict='incomplete')
        y, dom = f['Ramen']['label'].to_numpy(), f['Ramen']['domain'].to_numpy()
        acc = {r: domain_avg(f[r]['pred'].to_numpy() == y, dom) for r in f}
        fl = self.floor()
        g_clip, g_dino = acc[CLIP_CM_RUN] - acc['Ramen'], acc[DINO_CM_RUN] - acc['Ramen']
        verdict = 'above floor' if g_clip > fl else ('below -floor' if g_clip < -fl else 'null')
        ok_r = f['Ramen']['pred'].to_numpy() == y
        ok_c = f[CLIP_CM_RUN]['pred'].to_numpy() == y
        zs_wrong = f['NoAdapt']['pred'].to_numpy() != y
        row = dict(Dataset=self.label, N=len(y), NoAdapt=acc['NoAdapt'], Ramen=acc['Ramen'], dino_cm=acc[DINO_CM_RUN],
                   clip_cm=acc[CLIP_CM_RUN], clip_vs_ramen=g_clip, dino_vs_ramen=g_dino,
                   dino_vs_clip=acc[DINO_CM_RUN] - acc[CLIP_CM_RUN],
                   retained=g_clip / g_dino if g_dino > 0 else np.nan, floor=fl, verdict=verdict,
                   fixed_vs_ramen=int((ok_c & ~ok_r).sum()), broken_vs_ramen=int((~ok_c & ok_r).sum()))
        L, sw = self.log(CLIP_CM_RUN, seed, '_cc.npz'), self.log(SWEEP_RUN, 0, '_dp.npz') if seed == 0 else None
        if L is not None:
            true_w = (L['top_w'] * (L['top_c'] == y[:, None])).sum(1)     # 0 when the true class is not in the top n
            row.update(clip_cm_top1=100 * (L['cm_top1'] == y).mean(), zs_top1=100 * (~zs_wrong).mean(),
                       clip_true_w_zswrong=true_w[zs_wrong].mean(), clip_neff=float(np.median(L['neff'])),
                       clip_w_zs=float(L['w_zs'].mean()))
        if sw is not None:
            arms = [str(a) for a in sw['arms']]
            jd, jz = arms.index('dino_cm'), arms.index('zs_prob')
            row.update(dino_cm_top1=100 * (sw['dino_cm_pred'] == y).mean(),
                       dino_true_w_zswrong=sw['true_w'][zs_wrong, jd].mean(),
                       zsprob_true_w_zswrong=sw['true_w'][zs_wrong, jz].mean(),
                       dino_neff=float(np.median(sw['neff'][:, jd])))
        return row
