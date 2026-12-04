"""
GPU runs: Ramen on the three CIFAR-10-C noise corruptions under different stream protocols.

    CUDA_VISIBLE_DEVICES=1 python run_noise_streams.py 0 seq_GSI      # seed, run name (see RUNS)
    CUDA_VISIBLE_DEVICES=1 python run_noise_streams.py --smoke        # subset class == harness, 200 per corruption

Run names -> (algo, cfg overrides, tta_mode, corruption order, cache tag):
    independent     reset at every corruption (= the paper's "single-domain" protocol, Fig. 2 / App. C.3)
    seq_GSI         gaussian -> shot -> impulse, never reset (continual)
    seq_ISG         impulse -> shot -> gaussian, never reset (order control)
    mixed_noise     one shuffled stream of the 30,000 noise images
    *_fp32          same with fp32 eviction priorities (the bird queue fills: 10,561 zero-shot bird predictions > K=7,500)
    NoAdapt         zero-shot CLIP; per-image deterministic, so one run serves every protocol
The paper's own protocol (15-corruption mixed stream) is the cached harness run ..._mixed_nall_..._Ramen.pkl.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_streams import NOISE, NUM_WORKERS, CorruptionSubsetExperiment  # noqa: E402

GSI = NOISE
ISG = tuple(reversed(NOISE))
FP32 = {'priority_fp32': True}
RUNS = {
    'NoAdapt': ('NoAdapt', None, 'mixed', GSI, 'noise'),
    'independent': ('Ramen', None, 'single', GSI, 'noise'),
    'seq_GSI': ('Ramen', None, 'sequential', GSI, 'noiseGSI'),
    'seq_ISG': ('Ramen', None, 'sequential', ISG, 'noiseISG'),
    'mixed_noise': ('Ramen', None, 'mixed', GSI, 'noise'),
    'independent_fp32': ('Ramen', FP32, 'single', GSI, 'noise'),
    'seq_GSI_fp32': ('Ramen', FP32, 'sequential', GSI, 'noiseGSI'),
    'mixed_noise_fp32': ('Ramen', FP32, 'mixed', GSI, 'noise'),
}


def run(seed, name):
    algo, cfg, mode, order, tag = RUNS[name]
    exp = CorruptionSubsetExperiment(corruptions=order, tag=tag, tta_mode=mode, batch_size=100, seed=seed,
                                     num_workers=NUM_WORKERS).load()
    df = exp.run(algo, name=name, cfg=cfg, capture_probs=True)
    acc = df.groupby('domain', observed=True).correct.mean() * 100
    print(f'CIFAR10C-noise {mode} seed {seed} {name}: avg {acc.mean():.2f} | ' +
          ', '.join(f'{d} {a:.2f}' for d, a in acc.items()), flush=True)


def smoke():
    """The subclass must not change the harness: all 15 corruptions, mixed, 200 per corruption, Ramen + NoAdapt."""
    from ramen_analysis import CIFAR10CExperiment
    kw = dict(tta_mode='mixed', batch_size=100, seed=0, n_per_domain=200, num_workers=NUM_WORKERS,
              results_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'smoke_results'))
    base = CIFAR10CExperiment(**kw).load()
    sub = CorruptionSubsetExperiment(corruptions=None, tag='smokesubset', **kw).load()
    for algo in ('NoAdapt', 'Ramen'):
        a = base.run(algo, name=f'smoke_base_{algo}', use_cache=False)
        b = sub.run(algo, name=f'smoke_sub_{algo}', use_cache=False)
        same = (a[['domain_idx', 'sample_idx', 'pred']].values == b[['domain_idx', 'sample_idx', 'pred']].values).all(1)
        print(f'smoke {algo}: {same.sum()} of {len(same)} identical (domain, sample, pred); '
              f'acc {a.correct.mean() * 100:.2f} vs {b.correct.mean() * 100:.2f}', flush=True)
        assert same.all()
    # subset construction: noise-only, ordered
    noise = CorruptionSubsetExperiment(corruptions=ISG, tag='x', n_per_domain=200, seed=0).load()
    assert noise.environments == list(ISG), noise.environments
    assert np.array_equal(noise.datasets[0].Y, base.datasets[base.environments.index(ISG[0])].Y)
    print('smoke OK', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed', nargs='?', type=int)
    p.add_argument('name', nargs='?', choices=list(RUNS))
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    smoke() if a.smoke else run(a.seed, a.name)
