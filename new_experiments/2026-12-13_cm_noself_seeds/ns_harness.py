"""Runs, gates and paired seed tables for cm_noself vs dino_cm vs Ramen.

Usage:
    from ns_harness import NoSelfDataset
    d = NoSelfDataset('EuroSAT')
    d.run_seed(3)            # deployed cm_noself, seed 3 (skipped if cached)
    d.gate()                 # seed 0: deployed cm_noself == the probe's cm_noself column (100.00%)
    d.seed_table(); d.summary()

Ramen and dino_cm seeds 0-4 are symlinked read-only from 2026-12-12_dino_push_all/results (or smoke/). Seed 0 of
cm_noself is the deployed run where it exists, else the probe's cm_noself column (allowed only after the gates pass).
"""
import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ns_configs import (DATASETS, DINO_CM_RUN, DPA_RESULTS, DPA_SMOKE, MECH_RESULTS, MECH_SMOKE, NOSELF_ALGO,
                        NOSELF_CFG, NOSELF_RUN, RESULTS_DIR, SEEDS, SMOKE_DIR)
from dpa_harness import AllDataset, LocalMethodsMixin, StreamClock, domain_avg
from dpa_configs import DATA_ROOT
from dpa_datasets import EXPERIMENT_CLASSES
from mech_experiment import MechExperiment
from ns_methods import NS_METHODS


class NoSelfMethodsMixin(LocalMethodsMixin):
    """Builds NS_METHODS locally (Ramen.yaml config, StreamClock-wrapped), everything else as 12-12 does."""

    def build_method(self, algo, cfg=None):
        if algo not in NS_METHODS:
            return super().build_method(algo, cfg)
        cls = type(f'Clocked{NS_METHODS[algo].__name__}', (StreamClock, NS_METHODS[algo]), {})
        args = SimpleNamespace(config={**self._load_cfg('Ramen'), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return cls(deepcopy(self.clip), self.datasets, args)


def make_ns_exp(dataset, seed=0, results_dir=RESULTS_DIR, n_per_domain=None):
    d = DATASETS[dataset]
    base = EXPERIMENT_CLASSES[dataset]
    cls = type(f'NS{base.__name__}', (NoSelfMethodsMixin, base), {})
    os.makedirs(results_dir, exist_ok=True)
    return cls(data_root=DATA_ROOT, results_dir=results_dir, model=d['model'], num_workers=d['num_workers'],
               tta_mode='mixed', batch_size=100, n_per_domain=n_per_domain, seed=seed)


class NoSelfDataset:
    RUNS = ('Ramen', DINO_CM_RUN, NOSELF_RUN)

    def __init__(self, dataset, results_dir=None, n_per_domain=None):
        self.dataset = dataset
        self.label = DATASETS[dataset]['label']
        self.n_per_domain = n_per_domain
        smoke = n_per_domain is not None
        self.results_dir = results_dir or (SMOKE_DIR if smoke else RESULTS_DIR)
        self.src_dir = DPA_SMOKE if smoke else DPA_RESULTS
        self.mech_dir = MECH_SMOKE if smoke else MECH_RESULTS
        os.makedirs(self.results_dir, exist_ok=True)
        self._link_baselines()

    # ------------------------------------------------------------------ caches
    def path(self, run, seed):
        return make_ns_exp(self.dataset, seed, self.results_dir, self.n_per_domain)._cache_path(run)

    def _link_baselines(self):
        for s in SEEDS:
            for run in ('NoAdapt', 'Ramen', DINO_CM_RUN):
                dst = self.path(run, s)
                for d in (self.src_dir, self.mech_dir):
                    src = os.path.realpath(os.path.join(d, os.path.basename(dst)))
                    if os.path.exists(src) and not os.path.lexists(dst):
                        os.symlink(src, dst)

    def frame(self, run, seed):
        p = self.path(run, seed)
        return pd.read_pickle(p).sort_values('position').reset_index(drop=True) if os.path.exists(p) else None

    # ------------------------------------------------------------------ runs
    def run_seed(self, seed, use_cache=True):
        e = make_ns_exp(self.dataset, seed, self.results_dir, self.n_per_domain)
        if use_cache and os.path.exists(e._cache_path(NOSELF_RUN)):
            return pd.read_pickle(e._cache_path(NOSELF_RUN))
        e.load()
        df = e.run(NOSELF_ALGO, name=NOSELF_RUN, cfg=NOSELF_CFG, use_cache=False)
        del e
        torch.cuda.empty_cache()
        return df

    # ------------------------------------------------------------------ gate
    def probe_column(self):
        """The probe's seed-0 cm_noself predictions in stream order, or None."""
        m = MechExperiment(self.dataset, results_dir=self.mech_dir, n_per_domain=self.n_per_domain)
        if not os.path.exists(m.npz_path()):
            return None
        L = m.log()
        return L['pred'][:, list(L['arms']).index('cm_noself')].astype(int)

    def gate(self):
        """Seed 0: deployed cm_noself == probe column; and Ramen's labels / order agree."""
        mine, probe, ramen = self.frame(NOSELF_RUN, 0), self.probe_column(), self.frame('Ramen', 0)
        assert mine is not None and probe is not None, 'need the deployed seed-0 run and the probe log'
        n = len(mine)
        out = {'cm_noself == probe cm_noself': int((mine['pred'].to_numpy() == probe).sum()),
               'labels == Ramen labels': int((mine['label'].to_numpy() == ramen['label'].to_numpy()).sum())}
        for k, v in out.items():
            print(f'  [GATE {self.dataset}] {k}: {v:,} of {n:,} ({100 * v / n:.4f}%)', flush=True)
        return out, n

    # ------------------------------------------------------------------ accuracy
    def acc(self, run, seed):
        f = self.frame(run, seed)
        if f is not None:
            return domain_avg(f['pred'].to_numpy() == f['label'].to_numpy(), f['domain'].to_numpy()), 'run'
        if run == NOSELF_RUN and seed == 0:
            probe, ramen = self.probe_column(), self.frame('Ramen', 0)
            if probe is not None and ramen is not None:
                return domain_avg(probe == ramen['label'].to_numpy(), ramen['domain'].to_numpy()), 'probe'
        return None, None

    def seed_table(self):
        rows = []
        for s in SEEDS:
            r, d, (c, src) = self.acc('Ramen', s)[0], self.acc(DINO_CM_RUN, s)[0], self.acc(NOSELF_RUN, s)
            rows.append(dict(Dataset=self.label, seed=s, Ramen=r, dino_cm=d, cm_noself=c, noself_source=src,
                             noself_vs_cm=None if c is None or d is None else c - d,
                             noself_vs_ramen=None if c is None or r is None else c - r))
        return pd.DataFrame(rows)

    def floors(self):
        """Ramen floor (12-12: max of this server's and the 3090 floor) and dino_cm's own 2 x (max - min)."""
        ramen_floor = AllDataset(self.dataset).floor if self.n_per_domain is None else np.nan
        cm = [self.acc(DINO_CM_RUN, s)[0] for s in SEEDS]
        cm_floor = 2 * (max(cm) - min(cm)) if all(v is not None for v in cm) else np.nan
        return ramen_floor, cm_floor

    def summary(self):
        """Pre-registered verdict (README): paired Δ = cm_noself − dino_cm over seeds 0-4 (and held-out seeds 1-4)."""
        t = self.seed_table()
        rf, cf = self.floors()
        bar = np.nanmax([rf, cf])
        full = t.dropna(subset=['noself_vs_cm'])
        d = full['noself_vs_cm'].to_numpy(dtype=float)
        d14 = full.loc[full['seed'] > 0, 'noself_vs_cm'].to_numpy(dtype=float)
        if len(d) == len(SEEDS):
            v = 'works' if d.mean() > bar else ('hurts' if d.mean() < -bar else 'null')
        else:
            v = 'incomplete'
        return dict(Dataset=self.label, seeds=len(d), Ramen=t['Ramen'].mean(), dino_cm=t['dino_cm'].mean(),
                    cm_noself=full['cm_noself'].mean() if len(full) else np.nan,
                    d_vs_cm=d.mean() if len(d) else np.nan, d_vs_cm_std=d.std(ddof=1) if len(d) > 1 else np.nan,
                    d_vs_cm_pos=f'{int((d > 0).sum())} of {len(d)}',
                    d_vs_cm_s1_4=d14.mean() if len(d14) else np.nan, d14_pos=f'{int((d14 > 0).sum())} of {len(d14)}',
                    d_vs_ramen=full['noself_vs_ramen'].mean() if len(full) else np.nan,
                    floor_ramen=rf, floor_dino_cm=cf, bar=bar, verdict=v)
