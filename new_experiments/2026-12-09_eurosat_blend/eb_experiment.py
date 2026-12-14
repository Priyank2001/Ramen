"""
EuroSAT blend check on one dataset and seed: the recorder run, sanity checks, and offline knn / pc stacking of
every logged arm.

    from eb_experiment import BlendExperiment
    e = BlendExperiment('EuroSAT', seed=0)        # smoke=True: 200 images per domain, results in ./smoke
    e.run()                                       # RamenBlendRecorder (cached as 'blend_rec')
    e.sanity_check()                              # recorder == this server's Ramen seed 0 (100.00%), etc.
    e.table()                                     # arm x {'', +knn, +pc, +knn+pc}: domain-avg accuracy, vs Ramen
Offline transforms are stack.py's (knn K=10, temp 0.01, mix 0.5, keys = zero-shot features; pc lam=2, m=0.99).
They use the GPU if one is visible: run analysis with CUDA_VISIBLE_DEVICES="" while GPU jobs are running.
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis (puts src/ on the path)
from ramen_analysis import EXPERIMENTS  # noqa: E402

sys.path.insert(0, HERE)
from eb_configs import DATA_ROOT, DATASETS, REC_CFG, RUN_NAME, STACK_DIR, TRANSFORMS  # noqa: E402
from eb_registry import config_name, get_method_class  # noqa: E402

sys.path.insert(0, STACK_DIR)
import stack  # noqa: E402  (neighbours, smooth, prior_correct with the pre-registered PRE settings)


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups use eb_registry."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def softmax(logits):
    x = logits.astype(np.float64)
    x -= x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def domain_avg(correct, domain):
    return 100.0 * pd.Series(np.asarray(correct, dtype=float)).groupby(np.asarray(domain)).mean().mean()


class BlendExperiment:
    def __init__(self, dataset, seed=0, smoke=False):
        self.dataset, self.seed, self.smoke = dataset, seed, smoke
        d = DATASETS[dataset]
        self.floor, self.ramen_s0_dir = d['floor'], d['ramen_s0']
        self.results_dir = os.path.join(HERE, 'smoke' if smoke else 'results')
        base = EXPERIMENTS[dataset]
        self.exp = type(f'EB{base.__name__}', (LocalMethodsMixin, base), {})(
            model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
            n_per_domain=200 if smoke else None, seed=seed, data_root=DATA_ROOT, results_dir=self.results_dir)
        # smoke: no queue can exceed the subset's 200 x n_domains images; keeps the preallocated cache small
        self.cfg_override = {'max_capacity': 3000} if smoke else {}
        self._log = self._df = self._preds = None

    # ------------------------------------------------------------------ running
    def path(self, name):
        return self.exp._cache_path(name)

    def run(self, use_cache=True):
        npz = self.path(RUN_NAME)[:-len('.pkl')] + '_blend.npz'
        if not (use_cache and os.path.exists(npz)):
            self.exp.load()
            self.exp.run('RamenBlendRecorder', name=RUN_NAME, cfg={**REC_CFG, **self.cfg_override}, use_cache=False)
        return self

    # ------------------------------------------------------------------ data
    @property
    def df(self):
        if self._df is None:
            df = pd.read_pickle(self.path(RUN_NAME))
            assert (df.position.to_numpy() == np.arange(len(df))).all(), 'pickle rows must be in stream order'
            self._df = df
        return self._df

    @property
    def log(self):
        if self._log is None:
            self._log = dict(np.load(self.path(RUN_NAME)[:-len('.pkl')] + '_blend.npz'))
            assert (self._log['label'] == self.df.label.to_numpy()).all(), 'log and pickle out of step'
        return self._log

    @property
    def arms(self):
        return [str(a) for a in self.log['arms']]

    def logits(self, arm):
        return self.log['logits'][:, self.arms.index(arm)].astype(np.float32)

    def preds(self):
        """{(arm, transform): per-image prediction} for every arm and every offline transform."""
        if self._preds is None:
            Z = self.log['z0']
            idx, w = stack.neighbours(Z)
            batch = np.arange(len(Z)) // 100
            out = {}
            for arm in self.arms:
                P = softmax(self.logits(arm))
                Pk = stack.smooth(P, idx, w)
                out[(arm, '')] = P.argmax(1)
                out[(arm, '+knn')] = Pk.argmax(1)
                out[(arm, '+pc')] = stack.prior_correct(P, batch)
                out[(arm, '+knn+pc')] = stack.prior_correct(Pk, batch)
            self._preds = out
        return self._preds

    def accuracy(self, arm, transform=''):
        return domain_avg(self.preds()[(arm, transform)] == self.df.label.to_numpy(), self.df.domain_idx)

    # ------------------------------------------------------------------ checks and tables
    def sanity_check(self):
        """(1) the harness pickle == the logged Ramen arm; (2) seed 0: == this server's cached Ramen (100.00%),
        zero-shot arm vs cached NoAdapt, zs_g arms vs the ClassStats sweep's cls_M1_g arms (reported)."""
        n = len(self.df)
        same = int((self.df.pred.to_numpy() == self.logits('ramen').argmax(1)).sum())
        print(f'{self.dataset} s{self.seed}: pickle == logged ramen arm on {same:,} of {n:,}')
        ok = same == n
        if self.seed == 0 and not self.smoke:
            pat = os.path.join(self.ramen_s0_dir, os.path.basename(self.path('{}')))
            for col, arm, strict in (('Ramen', 'ramen', True), ('NoAdapt', 'zero_shot', False)):
                ref = pd.read_pickle(pat.format(col)).sort_values('position')
                k = int((ref.pred.to_numpy() == self.logits(arm).argmax(1)).sum())
                print(f'  {arm} == cached {col} on {k:,} of {n:,} ({k / n:.2%})' + (' [must be 100%]' if strict else ''))
                ok &= (k == n) or not strict
            sweep = dict(np.load(pat.format('cs_pta_sweep')[:-len('.pkl')] + '_cs.npz'))
            sw_arms = [str(a) for a in sweep['arms']]
            for g in REC_CFG['gammas']:
                k = int((sweep['pred'][:, sw_arms.index(f'cls_M1_g{g:g}')] == self.logits(f'zs_g{g:g}').argmax(1)).sum())
                print(f'  zs_g{g:g} == sweep cls_M1_g{g:g} on {k:,} of {n:,} ({k / n:.2%})')
        print('SANITY', 'OK' if ok else 'FAILED')
        return ok

    def table(self):
        y = self.df.label.to_numpy()
        base = self.accuracy('ramen')
        best = self.accuracy('ramen', '+knn+pc')
        rows = []
        for arm in self.arms:
            for t in TRANSFORMS:
                p = self.preds()[(arm, t)]
                acc = self.accuracy(arm, t)
                rows.append(dict(arm=arm, transform=t or '-', correct=int((p == y).sum()), n=len(y), accuracy=acc,
                                 vs_ramen=acc - base, vs_ramen_knn_pc=acc - best))
        return pd.DataFrame(rows)


def seed_table(dataset, seeds, rows):
    """Per-seed accuracy of (arm, transform) pairs; rows = [(arm, transform), ...]."""
    out = {}
    for s in seeds:
        e = BlendExperiment(dataset, seed=s)
        out[s] = {f'{a}{t}': e.accuracy(a, t) for a, t in rows}
    return pd.DataFrame(out).T.rename_axis('seed')
