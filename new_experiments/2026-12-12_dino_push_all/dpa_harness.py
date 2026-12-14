"""Harness for the all-dataset DINOv2 push experiment: runs, baselines, floors, sanity checks, tables.

Usage:
    from dpa_harness import AllDataset
    a = AllDataset('DomainNet')
    a.run_sweep()                 # seed 0: NoAdapt, Ramen (or symlinked caches), 11-arm sweep (+ inline per-arm timing)
    a.run_seed('Ramen', 3)        # Ramen seed 3 (skipped if cached)
    a.run_seed('dino_cm', 3)      # deployed dino_cm seed 3
    a.run_timing()                # clean wall-clock pass: NoAdapt, Ramen, dino_cm (seed 0, nothing else on the machine)
    a.sanity_check(); a.table(); a.seed_table(); a.timing_table()

Every method run here is wrapped in StreamClock: wall time from the first batch's forward to the last batch's forward
end (CUDA-synced, data loading between batches included), batches, and peak GPU memory from the first batch on
(so the init-time duplicate PriorityCache that RamenDinoCM replaces is not counted). Written as <run>_clock.json.
"""
import glob
import json
import os
import sys
import time
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dpa_configs import (DATA_ROOT, DATASETS, DINO_CM_RUN, DINO_PUSH_DIR, RESULTS_DIR, SEEDS, SWEEP_RUN, TIMING_DIR)
from dpa_datasets import EXPERIMENT_CLASSES
from dpa_methods import LOCAL_METHODS

sys.path.insert(0, DINO_PUSH_DIR)
from dp_configs import ARMS  # noqa: E402
from run_dino_push import DinoPushExperiment, domain_avg  # noqa: E402
from methods import get_method_class as repo_method_class  # noqa: E402

RUN_ALGO = {'NoAdapt': 'NoAdapt', 'Ramen': 'Ramen', DINO_CM_RUN: 'RamenDinoCM'}
RUN_CFG = {DINO_CM_RUN: {'dino_T': 3.0}}


class StreamClock:
    """Mixin: wall-clock of the stream and peak GPU memory from the first batch; save_log writes _clock.json."""

    def forward(self, x, *a, **k):
        if getattr(self, '_clk', None) is None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._clk = dict(start=time.perf_counter(), end=None, batches=0, images=0)
        out = super().forward(x, *a, **k)
        torch.cuda.synchronize()
        self._clk['end'] = time.perf_counter()
        self._clk['batches'] += 1
        self._clk['images'] += int(x.shape[0])
        return out

    def save_log(self, prefix):
        c = self._clk
        rec = dict(stream_s=c['end'] - c['start'], batches=c['batches'], images=c['images'],
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   gpu=torch.cuda.get_device_name(), host_cpu_count=os.cpu_count())
        with open(prefix + '_clock.json', 'w') as f:
            json.dump(rec, f, indent=1)
        parent = super()
        if hasattr(parent, 'save_log'):
            parent.save_log(prefix)


class LocalMethodsMixin:
    def build_method(self, algo, cfg=None):
        base = LOCAL_METHODS.get(algo) or repo_method_class(algo)
        cls = type(f'Clocked{base.__name__}', (StreamClock, base), {})
        cfg_name = 'Ramen' if algo in LOCAL_METHODS else algo
        args = SimpleNamespace(config={**self._load_cfg(cfg_name), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return cls(deepcopy(self.clip), self.datasets, args)


def make_exp(dataset, seed=0, results_dir=RESULTS_DIR, n_per_domain=None):
    d = DATASETS[dataset]
    base = EXPERIMENT_CLASSES[dataset]
    cls = type(f'DPA{base.__name__}', (LocalMethodsMixin, base), {})
    os.makedirs(results_dir, exist_ok=True)
    return cls(data_root=DATA_ROOT, results_dir=results_dir, model=d['model'], num_workers=d['num_workers'],
               tta_mode='mixed', batch_size=100, n_per_domain=n_per_domain, seed=seed)


def _link(src, dst_dir):
    dst = os.path.join(dst_dir, os.path.basename(src))
    if os.path.exists(src) and not os.path.lexists(dst):
        os.symlink(src, dst)


class AllDataset(DinoPushExperiment):
    """DinoPushExperiment's tables on any registered dataset, plus seeds, floors and timing."""

    def __init__(self, dataset, results_dir=RESULTS_DIR, n_per_domain=None, arms=ARMS):
        self.dataset = dataset
        self.seed = 0
        self.cfg = DATASETS[dataset]
        self.results_dir = results_dir
        self.n_per_domain = n_per_domain
        self.exp = make_exp(dataset, 0, results_dir, n_per_domain)
        self.arms = list(arms)
        self.run_name = SWEEP_RUN
        self.loaded = False
        self.dp = None
        self._floor = None
        if n_per_domain is None:
            self._link_external()

    # ------------------------------------------------------------------ caches
    def _cache(self, name, seed, results_dir=None):
        e = make_exp(self.dataset, seed, results_dir or self.results_dir, self.n_per_domain)
        return e._cache_path(name)

    def _link_external(self):
        for src_dir in self.cfg['ramen_dirs']:
            for s in SEEDS:
                for name in ('NoAdapt', 'Ramen'):
                    _link(os.path.join(src_dir, os.path.basename(self._cache(name, s))), self.results_dir)
        if self.cfg['sweep_dir']:
            sd = self.cfg['sweep_dir']
            for name in ('NoAdapt', 'Ramen', SWEEP_RUN):
                _link(os.path.join(sd, os.path.basename(self._cache(name, 0))), self.results_dir)
            _link(os.path.join(sd, os.path.basename(self._cache(SWEEP_RUN, 0))[:-4] + '_dp.npz'), self.results_dir)
            for p in glob.glob(os.path.join(DINO_PUSH_DIR, 'speed', f'{self.dataset}_*_nall_*_speed.csv')):
                _link(p, self.results_dir)

    # ------------------------------------------------------------------ runs
    def run_sweep(self):
        for name in ('NoAdapt', 'Ramen'):
            if not os.path.exists(self.exp._cache_path(name)):
                self._ensure_loaded()
                self.exp.run(name, use_cache=False)
        if not os.path.exists(self._npz_path()):
            self._ensure_loaded()
            n_batches = int(np.ceil(sum(len(d) for d in self.exp.datasets.datasets) / 100))
            cfg = {'arms': self.arms, 'ctrl_seed': 0, 'bench_every': max(1, n_batches // 30), 'bench_reps': 3}
            self.exp.run('SweepWithSpeed', name=SWEEP_RUN, cfg=cfg, use_cache=False)
        return self.load_sweep()

    def load_sweep(self):
        for name in ('NoAdapt', 'Ramen', SWEEP_RUN):
            self.exp.results[name] = pd.read_pickle(self.exp._cache_path(name))
        self.dp = dict(np.load(self._npz_path(), allow_pickle=True))
        return self

    def run_seed(self, run, seed, results_dir=None, use_cache=True):
        e = make_exp(self.dataset, seed, results_dir or self.results_dir, self.n_per_domain)
        if use_cache and os.path.exists(e._cache_path(run)):
            return pd.read_pickle(e._cache_path(run))
        e.load()
        df = e.run(RUN_ALGO[run], name=run, cfg=RUN_CFG.get(run), use_cache=False)
        del e
        torch.cuda.empty_cache()
        return df

    def run_timing(self):
        """Clean benchmark pass, seed 0, into timing/: NoAdapt, Ramen, dino_cm (fresh runs, never cached)."""
        for run in ('NoAdapt', 'Ramen', DINO_CM_RUN):
            self.run_seed(run, 0, results_dir=TIMING_DIR, use_cache=False)

    # ------------------------------------------------------------------ accuracy
    def _acc(self, run, seed, results_dir=None):
        p = self._cache(run, seed, results_dir)
        if not os.path.exists(p):
            return None
        df = pd.read_pickle(p)
        return domain_avg(df['pred'].to_numpy() == df['label'].to_numpy(), df['domain'].to_numpy())

    @property
    def floor_server(self):
        accs = [self._acc('Ramen', s) for s in SEEDS]
        accs = [a for a in accs if a is not None]
        return 2 * (max(accs) - min(accs)) if len(accs) == len(SEEDS) else None

    @property
    def floor(self):
        if self._floor is None:
            vals = [v for v in (self.floor_server, self.cfg['floor_3090']) if v is not None]
            self._floor = max(vals) if vals else float('nan')
        return self._floor

    def seed_table(self):
        """Paired per-seed gain of the deployed dino_cm over Ramen (same seed = same stream order)."""
        rows = []
        for s in SEEDS:
            r, d = self._acc('Ramen', s), self._acc(DINO_CM_RUN, s)
            rows.append(dict(seed=s, Ramen=r, dino_cm=d, gain=None if r is None or d is None else d - r))
        return pd.DataFrame(rows)

    def seed_summary(self):
        t = self.seed_table().dropna()
        g = t['gain'].to_numpy(dtype=float)
        fl = self.floor
        if len(g) == 0:
            return dict(Dataset=self.cfg['label'], seeds=0, Ramen_mean=np.nan, dino_cm_mean=np.nan, gain_mean=np.nan,
                        gain_std=np.nan, positive='0 of 0', floor_server=self.floor_server,
                        floor_3090=self.cfg['floor_3090'], floor_used=fl, verdict='incomplete')
        verdict = ('works' if g.mean() > fl else ('hurts' if g.mean() < -fl else 'null')) if len(g) == 5 else 'incomplete'
        return dict(Dataset=self.cfg['label'], seeds=len(g), Ramen_mean=t['Ramen'].mean(), dino_cm_mean=t['dino_cm'].mean(),
                    gain_mean=g.mean(), gain_std=g.std(ddof=1) if len(g) > 1 else np.nan,
                    positive=f'{int((g > 0).sum())} of {len(g)}', floor_server=self.floor_server,
                    floor_3090=self.cfg['floor_3090'], floor_used=fl, verdict=verdict)

    def sanity_check(self):
        """Sweep's run and ramen column == this server's Ramen s0; deployed dino_cm s0 == sweep's dino_cm column."""
        out = {}
        f = self.frame()
        n = len(f)
        for col in ('run', 'ramen'):
            out[f'{col}==Ramen'] = int((f[col].to_numpy() == f['cached_ramen'].to_numpy()).sum())
        p = self._cache(DINO_CM_RUN, 0)
        if os.path.exists(p):
            dc = pd.read_pickle(p).sort_values('position')['pred'].to_numpy()
            out['dino_cm_s0==sweep dino_cm'] = int((dc == f['dino_cm'].to_numpy()).sum())
        tp = self._cache(DINO_CM_RUN, 0, TIMING_DIR)
        if os.path.exists(tp):
            dc = pd.read_pickle(tp).sort_values('position')['pred'].to_numpy()
            out['timing dino_cm==sweep dino_cm'] = int((dc == f['dino_cm'].to_numpy()).sum())
        tr = self._cache('Ramen', 0, TIMING_DIR)
        if os.path.exists(tr):
            rr = pd.read_pickle(tr).sort_values('position')['pred'].to_numpy()
            out['timing Ramen==Ramen'] = int((rr == f['cached_ramen'].to_numpy()).sum())
        for k, v in out.items():
            print(f'  [SANITY {self.dataset}] {k}: {v:,} of {n:,} ({100 * v / n:.4f}%)', flush=True)
        return out, n

    # ------------------------------------------------------------------ speed
    def speed_csv(self):
        p = glob.glob(os.path.join(self.results_dir, f'{self.dataset}_*_nall_*_speed.csv'))
        return pd.read_csv(p[0]) if p else None

    def timing_table(self):
        rows = []
        for run in ('NoAdapt', 'Ramen', DINO_CM_RUN):
            p = self._cache(run, 0, TIMING_DIR)[:-4] + '_clock.json'
            if os.path.exists(p):
                c = json.load(open(p))
                rows.append(dict(Run=run, stream_min=c['stream_s'] / 60, ms_per_batch=1000 * c['stream_s'] / c['batches'],
                                 img_per_s=c['images'] / c['stream_s'], peak_mem_gb=c['peak_mem_gb'],
                                 batches=c['batches'], images=c['images']))
        t = pd.DataFrame(rows)
        if len(t) and (t['Run'] == 'Ramen').any():
            ram = t.loc[t['Run'] == 'Ramen', 'stream_min'].values[0]
            t['x_Ramen'] = t['stream_min'] / ram
        return t
