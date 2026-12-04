"""
Update-direction experiment on one dataset and seed: run (or load) variants, check dir_off == Ramen, tabulate.

    from dir_experiment import DirectionExperiment
    e = DirectionExperiment('ImageNetC5K', seed=0)        # n_per_domain=200, results_dir=... for a smoke run
    e.run('dir_entry_l2')                                  # cached runs load; others run on the GPU
    e.sanity_check('dir_off')                              # must be 100.00% identical predictions to Ramen
    e.table(['NoAdapt', 'Ramen', 'dir_entry_l2'])

Nothing in src/, cfg/ or the shared harness is edited: RamenDirection is built through a local build_method override
(identical to RamenExperiment.build_method apart from the class and base-config lookups).
"""
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # new_experiments/, for ramen_analysis (puts src/ on the path)
from ramen_analysis import EXPERIMENTS  # noqa: E402

sys.path.insert(0, HERE)
from dir_configs import DATASETS, VARIANTS  # noqa: E402
from dir_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    """Same as RamenExperiment.build_method; only the class and base-config lookups differ (dir_registry)."""

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    """Mean over domains of the per-domain accuracy, in % (the headline metric)."""
    return 100 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean()


class DirectionExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=None, device=None):
        self.dataset, self.seed = dataset, seed
        d = DATASETS[dataset]
        kwargs = dict(model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
                      n_per_domain=n_per_domain, seed=seed, device=device)
        if results_dir is not None:
            kwargs['results_dir'] = results_dir
        base = EXPERIMENTS[dataset]
        self.exp = type(f'Dir{base.__name__}', (LocalMethodsMixin, base), {})(**kwargs)
        self.floor = d['floor']
        self.loaded = False

    @property
    def results(self):
        return self.exp.results

    def is_cached(self, name):
        return os.path.exists(self.exp._cache_path(name))

    def run(self, name, use_cache=True):
        if use_cache and self.is_cached(name):
            # Only the per-image table; the harness would also load NoAdapt/Ramen's large cached feature arrays
            self.exp.results[name] = pd.read_pickle(self.exp._cache_path(name))
            return self.exp.results[name]
        if not self.loaded:
            self.exp.load()
            self.loaded = True
        if name in ('NoAdapt', 'Ramen'):
            return self.exp.run(name, use_cache=use_cache)
        algo, cfg = VARIANTS[name]
        return self.exp.run(algo, name=name, cfg=cfg, use_cache=use_cache)

    def aligned(self, names):
        """Predictions of several runs side by side, in stream order; checks the streams are the same images."""
        ref = self.results[names[0]].sort_values('position').reset_index(drop=True)
        out = ref[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        for n in names:
            df = self.results[n].sort_values('position').reset_index(drop=True)
            assert (df['sample_idx'].to_numpy() == ref['sample_idx'].to_numpy()).all(), f'{n}: different stream'
            assert (df['domain_idx'].to_numpy() == ref['domain_idx'].to_numpy()).all(), f'{n}: different stream'
            out[n] = df['pred'].to_numpy()
        return out

    def sanity_check(self, name='dir_off'):
        al = self.aligned([name, 'Ramen'])
        same = int((al[name] == al['Ramen']).sum())
        print(f'{self.dataset}: {name} == Ramen on {same:,} of {len(al):,} images ({same / len(al):.2%})')
        return same == len(al)

    def table(self, names):
        names = list(names)
        al = self.aligned(['NoAdapt', 'Ramen', *[n for n in names if n not in ('NoAdapt', 'Ramen')]])
        zs_ok, ramen_ok = al['NoAdapt'] == al['label'], al['Ramen'] == al['label']
        ramen_acc = domain_avg(ramen_ok, al['domain'])
        rows = []
        for n in names:
            ok = al[n] == al['label']
            acc = domain_avg(ok, al['domain'])
            rows.append(dict(run=n, acc=acc, vs_ramen=acc - ramen_acc, correct=int(ok.sum()), images=len(al),
                             vs_ramen_images=int(ok.sum() - ramen_ok.sum()),
                             fixed_vs_zs=int((ok & ~zs_ok).sum()), broken_vs_zs=int((~ok & zs_ok).sum()),
                             same_pred_as_ramen=float((al[n] == al['Ramen']).mean())))
        t = pd.DataFrame(rows).set_index('run')
        t['clears_floor'] = t['vs_ramen'] > self.floor
        t['hurts'] = t['vs_ramen'] < -self.floor
        return t

    def per_domain(self, names):
        al = self.aligned(['NoAdapt', 'Ramen', *[n for n in names if n not in ('NoAdapt', 'Ramen')]])
        return pd.DataFrame({n: (al[n] == al['label']).groupby(al['domain'], observed=True).mean() * 100
                             for n in ['NoAdapt', 'Ramen', *names]})
