"""
DINO-keys experiment: Ramen with retrieval distances measured in DINOv2 space instead of CLIP space.

    from dk_experiment import DinoKeysExperiment
    e = DinoKeysExperiment('DomainNet', seed=0)          # n_per_domain=200, results_dir=... for a smoke run
    e.run('dk_dino')                                     # cached runs load; others run on the GPU
    e.sanity_check('dk_off', 'Ramen')                    # must be 100.00% identical predictions
    e.table(['NoAdapt', 'Ramen', 'dk_dino'])

Nothing in src/, cfg/ or the shared harness is edited: RamenDinoKeys is built through a local build_method override
(identical to RamenExperiment.build_method apart from the class / base-config lookup and the injected key spaces).
"""
import json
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
from dk_configs import DATASETS, DINO_ARCH, variants  # noqa: E402
from dk_registry import config_name, get_method_class  # noqa: E402

BETA_FILE = os.path.join(HERE, 'beta_matched.json')


class LocalMethodsMixin:
    """RamenExperiment.build_method with the local class lookup; the DINOv2 encoder is built once and injected."""

    _key_spaces = None

    def key_spaces(self):
        if self._key_spaces is None:
            from dk_spaces import DinoV2KeySpace
            self._key_spaces = {'dino': DinoV2KeySpace(DINO_ARCH, device=self.device)}
        return self._key_spaces

    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(config={**self._load_cfg(config_name(algo)), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        if algo == 'RamenDinoKeys' and 'dino' in (args.config.get('search_space'), args.config.get('weight_space')):
            args.key_spaces = self.key_spaces()
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    return 100 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean()


def load_beta_file():
    """(beta_matched, beta_sharp) from the smoke-run distance medians; (None, None) before the smoke run."""
    if not os.path.exists(BETA_FILE):
        return None, None
    with open(BETA_FILE) as f:
        b = json.load(f)
    return b['beta_matched'], b['base_beta'] * b['dino_median_dist'] / b['clip_median_dist']


class DinoKeysExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=None, device=None):
        self.dataset, self.seed = dataset, seed
        d = DATASETS[dataset]
        kwargs = dict(model=d['model'], num_workers=d['num_workers'], tta_mode='mixed', batch_size=100,
                      n_per_domain=n_per_domain, seed=seed, device=device)
        if results_dir is not None:
            kwargs['results_dir'] = results_dir
        base = EXPERIMENTS[dataset]
        self.exp = type(f'DK{base.__name__}', (LocalMethodsMixin, base), {})(**kwargs)
        beta_matched, beta_sharp = load_beta_file()
        self.variants = variants(dataset, beta_matched=beta_matched, beta_sharp=beta_sharp)
        self.floor = d['floor']
        self.loaded = False

    @property
    def results(self):
        return self.exp.results

    @property
    def stats(self):
        return self.exp.method_stats

    def is_cached(self, name):
        return os.path.exists(self.exp._cache_path(name))

    def run(self, name, use_cache=True):
        if use_cache and self.is_cached(name):
            # per-image table and stats only; skip the large cached feature arrays the harness would also read
            path = self.exp._cache_path(name)
            self.exp.results[name] = pd.read_pickle(path)
            stats = path[:-len('.pkl')] + '_stats.pkl'
            if os.path.exists(stats):
                self.exp.method_stats[name] = pd.read_pickle(stats)
            return self.exp.results[name]
        if not self.loaded:
            self.exp.load()
            self.loaded = True
        if name in ('NoAdapt', 'Ramen'):
            return self.exp.run(name, use_cache=use_cache)
        algo, cfg = self.variants[name]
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

    def sanity_check(self, a='dk_off', b='Ramen'):
        al = self.aligned([a, b])
        same = int((al[a] == al[b]).sum())
        print(f'{self.dataset}: {a} == {b} on {same:,} of {len(al):,} images ({same / len(al):.2%})')
        return same == len(al)

    def stat(self, name, key):
        """Per-sample array of a logged quantity, in stream order (one entry per image)."""
        return np.concatenate(self.stats[name][key])

    def table(self, names):
        names = list(names)
        al = self.aligned(['NoAdapt', 'Ramen', *[n for n in names if n not in ('NoAdapt', 'Ramen')]])
        ramen_ok = al['Ramen'] == al['label']
        ramen_acc = domain_avg(ramen_ok, al['domain'])
        rows = []
        for n in names:
            ok = al[n] == al['label']
            s = self.stats.get(n, {})
            acc = domain_avg(ok, al['domain'])
            rows.append(dict(run=n, search=s.get('search_space', '-' if n == 'NoAdapt' else 'clip'),
                             weight=s.get('weight_space', '-' if n == 'NoAdapt' else 'clip'),
                             beta=s.get('beta', np.nan), correct=int(ok.sum()), images=len(al), acc=acc,
                             vs_ramen=acc - ramen_acc, vs_ramen_images=int(ok.sum() - ramen_ok.sum()),
                             fixed_vs_ramen=int((ok & ~ramen_ok).sum()), broken_vs_ramen=int((~ok & ramen_ok).sum()),
                             true_share=float(self.stat(n, 'true_share').mean()) if 'true_share' in s else np.nan))
        return pd.DataFrame(rows).set_index('run')
