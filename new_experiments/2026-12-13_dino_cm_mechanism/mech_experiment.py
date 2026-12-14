"""Run (or load) the dino_cm mechanism probe on one dataset, check it against Ramen and the 12-12 sweep, build the frame.

    from mech_experiment import MechExperiment
    e = MechExperiment('ImageNetC5K')            # n_per_domain=200, results_dir=SMOKE_DIR for a smoke run
    e.run()                                      # GPU; Ramen s0 must be cached (symlinked from 2026-12-12_dino_push_all)
    e.sanity()                                   # ramen column == Ramen; dino_cm / dino_search / ctrl_perm == sweep
    log = e.log()                                # dict of per-image arrays (the _mech.npz), stream order

Nothing in src/, cfg/, the shared harness or earlier experiment folders is edited. The probe is built by a local
build_method (same four lines as the harness's, config from the dataset's Ramen.yaml) that also injects the stream
metadata (true label, domain, photo per position) read from this seed's cached Ramen run.
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

from mech_configs import (DATA_ROOT, DATASETS, DPA_DIR, DPA_RESULTS, DPA_SMOKE, PROBE_RUN, RESULTS_DIR, SWEEP_RUN)

sys.path.insert(0, DPA_DIR)
from dpa_datasets import EXPERIMENT_CLASSES  # noqa: E402  (puts new_experiments/ and src/ on sys.path)
from dpa_methods import LOCAL_METHODS as DPA_METHODS  # noqa: E402
from mech_methods import ActiveSetProbe  # noqa: E402

PROBE_ALGO = 'ActiveSetProbe'


class ProbeMethodsMixin:
    """build_method for the probe (and dpa's RamenDinoCM for smoke checks); everything else is the harness's own."""

    stream_meta = None

    def build_method(self, algo, cfg=None):
        local = {PROBE_ALGO: ActiveSetProbe, **DPA_METHODS}
        if algo not in local:
            return super().build_method(algo, cfg)
        args = SimpleNamespace(config={**self._load_cfg('Ramen'), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        method = local[algo](deepcopy(self.clip), self.datasets, args)
        if algo == PROBE_ALGO:
            method.set_stream_meta(**self.stream_meta)
        return method


def domain_avg(correct, domain):
    return float(100.0 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean())


class MechExperiment:
    def __init__(self, dataset, results_dir=RESULTS_DIR, n_per_domain=None, seed=0):
        self.dataset, self.seed, self.n_per_domain = dataset, seed, n_per_domain
        self.cfg = DATASETS[dataset]
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        base = EXPERIMENT_CLASSES[dataset]
        cls = type(f'Mech{base.__name__}', (ProbeMethodsMixin, base), {})
        self.exp = cls(data_root=DATA_ROOT, results_dir=results_dir, model=self.cfg['model'],
                       num_workers=self.cfg['num_workers'], tta_mode='mixed', batch_size=100,
                       n_per_domain=n_per_domain, seed=seed)
        self.sweep_dir = DPA_SMOKE if n_per_domain else DPA_RESULTS
        self._link_baselines()
        self.loaded = False

    # ------------------------------------------------------------------ caches
    def path(self, name):
        return self.exp._cache_path(name)

    def _link_baselines(self):
        """Symlink (read-only) NoAdapt / Ramen s0 and the 12-12 sweep (pkl + _dp.npz) from 2026-12-12_dino_push_all."""
        for name in ('NoAdapt', 'Ramen', SWEEP_RUN):
            for suffix in ('.pkl', '_dp.npz'):
                fn = os.path.basename(self.path(name))[:-4] + suffix
                src, dst = os.path.join(self.sweep_dir, fn), os.path.join(self.results_dir, fn)
                if os.path.exists(src) and not os.path.lexists(dst):
                    os.symlink(os.path.realpath(src), dst)

    def _ensure_loaded(self):
        if not self.loaded:
            self.exp.load()
            self.loaded = True

    def frame_of(self, name):
        return pd.read_pickle(self.path(name)).sort_values('position').reset_index(drop=True)

    # ------------------------------------------------------------------ runs
    def run(self, use_cache=True):
        for name in ('NoAdapt', 'Ramen'):
            if not os.path.exists(self.path(name)):
                self._ensure_loaded()
                self.exp.run(name, use_cache=False)
        if use_cache and os.path.exists(self.npz_path()):
            return self
        ramen = self.frame_of('Ramen')
        self.exp.stream_meta = dict(label=ramen['label'].to_numpy(), domain_idx=ramen['domain_idx'].to_numpy(),
                                    sample_idx=ramen['sample_idx'].to_numpy(), twins=self.cfg['twins'])
        self._ensure_loaded()
        self.exp.run(PROBE_ALGO, name=PROBE_RUN, cfg={'ctrl_seed': 0, 'randq_seed': 1}, use_cache=False)
        return self

    def run_dino_cm(self):
        """Smoke only: the deployed RamenDinoCM, for the dino_cm column check when no sweep exists."""
        if not os.path.exists(self.path('dino_cm')):
            self._ensure_loaded()
            self.exp.run('RamenDinoCM', name='dino_cm', cfg={'dino_T': 3.0}, use_cache=False)
        return self.frame_of('dino_cm')

    # ------------------------------------------------------------------ outputs
    def npz_path(self):
        return self.path(PROBE_RUN)[:-4] + '_mech.npz'

    def log(self):
        return dict(np.load(self.npz_path(), allow_pickle=True))

    def sweep(self):
        p = self.path(SWEEP_RUN)[:-4] + '_dp.npz'
        return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None

    def sanity(self):
        """Gate: probe == Ramen; ramen column == Ramen; dino_cm / dino_search / ctrl_perm columns == the sweep's."""
        L, ramen, probe = self.log(), self.frame_of('Ramen'), self.frame_of(PROBE_RUN)
        arms = list(L['arms'])
        n = len(ramen)
        out = {'probe output == Ramen': int((probe['pred'].to_numpy() == ramen['pred'].to_numpy()).sum()),
               'ramen column == Ramen': int((L['pred'][:, arms.index('ramen')] == ramen['pred'].to_numpy()).sum()),
               'labels in stream order': int((L['label'] == ramen['label'].to_numpy()).sum())}
        sw = self.sweep()
        if sw is not None:
            sarms = list(sw['arms'])
            for mine, theirs in (('dino_cm', 'dino_cm'), ('dino_search', 'dino_search'), ('ctrl_perm', 'ctrl_perm_dino')):
                out[f'{mine} == sweep {theirs}'] = int((L['pred'][:, arms.index(mine)]
                                                        == sw['pred'][:, sarms.index(theirs)]).sum())
        elif os.path.exists(self.path('dino_cm')):
            out['dino_cm == RamenDinoCM'] = int((L['pred'][:, arms.index('dino_cm')]
                                                 == self.frame_of('dino_cm')['pred'].to_numpy()).sum())
        for k, v in out.items():
            print(f'  [SANITY {self.dataset}] {k}: {v:,} of {n:,} ({100 * v / n:.4f}%)', flush=True)
        return out, n

    def accuracy_table(self):
        """Domain-averaged accuracy of every arm, and its gain over ramen."""
        L, ramen = self.log(), self.frame_of('Ramen')
        dom, y = ramen['domain'].to_numpy(), L['label'].astype(int)
        zs = domain_avg(L['zs_pred'] == y, dom)
        rows = [dict(arm=a, acc=domain_avg(L['pred'][:, j] == y, dom)) for j, a in enumerate(L['arms'])]
        t = pd.DataFrame(rows)
        t['vs_ramen'] = t['acc'] - t.loc[t['arm'] == 'ramen', 'acc'].values[0]
        t.attrs['zero_shot'] = zs
        return t
