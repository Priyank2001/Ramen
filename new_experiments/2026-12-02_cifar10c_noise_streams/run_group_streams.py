"""
GPU runs: Ramen on one CIFAR-10-C corruption group (blur / weather / digital) under different stream protocols.
Follow-up to run_noise_streams.py (noise group, cached runs reused as they are).

    CUDA_VISIBLE_DEVICES=1 python run_group_streams.py 0 blur seq_fwd     # seed, group, protocol
    CUDA_VISIBLE_DEVICES=1 python run_group_streams.py --smoke            # first corruption of seq == independent

Protocols (same harness modes as the noise runs, via CorruptionSubsetExperiment):
    independent   each corruption alone, method reset between              tta_mode single
    seq_fwd       group order (GROUPS), each shuffled, never reset         tta_mode sequential
    seq_rev       reversed order (order control)                           tta_mode sequential
    mixed         one shuffled stream of the group's 40,000 images         tta_mode mixed
    mixed_fp32    mixed with fp32 eviction priorities (seed-0 check)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_streams import NOISE, NUM_WORKERS, CorruptionSubsetExperiment  # noqa: E402

GROUPS = {
    'noise': NOISE,
    'blur': ('defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur'),
    'weather': ('snow', 'frost', 'fog', 'brightness'),
    'digital': ('contrast', 'elastic_transform', 'pixelate', 'jpeg_compression'),
}
FP32 = {'priority_fp32': True}
# protocol -> (cfg overrides, tta_mode, reversed order?, cache-tag suffix)
PROTOCOLS = {
    'independent': (None, 'single', False, ''),
    'seq_fwd': (None, 'sequential', False, 'FWD'),
    'seq_rev': (None, 'sequential', True, 'REV'),
    'mixed': (None, 'mixed', False, ''),
    'mixed_fp32': (FP32, 'mixed', False, ''),
}


def experiment(seed, group, protocol, **kw):
    cfg, mode, rev, suffix = PROTOCOLS[protocol]
    order = tuple(reversed(GROUPS[group])) if rev else GROUPS[group]
    exp = CorruptionSubsetExperiment(corruptions=order, tag=group + suffix, tta_mode=mode, batch_size=100, seed=seed,
                                     num_workers=NUM_WORKERS, **kw).load()
    return exp, cfg


def run(seed, group, protocol):
    exp, cfg = experiment(seed, group, protocol)
    df = exp.run('Ramen', name=f'{group}_{protocol}', cfg=cfg)
    acc = df.groupby('domain', observed=True).correct.mean() * 100
    print(f'CIFAR10C-group {group} {protocol} seed {seed}: avg {acc.mean():.2f} | ' +
          ', '.join(f'{d} {a:.2f}' for d, a in acc.items()), flush=True)


def smoke():
    """200 per corruption, blur: the first corruption of seq_fwd / seq_rev must match independent exactly."""
    kw = dict(n_per_domain=200, results_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'smoke_results'))
    out = {}
    for proto in ('independent', 'seq_fwd', 'seq_rev'):
        exp, cfg = experiment(0, 'blur', proto, **kw)
        out[proto] = exp.run('Ramen', name=f'smoke_blur_{proto}', cfg=cfg, use_cache=False)
    ind = out['independent'].set_index(['domain', 'sample_idx']).sort_index()
    for proto, first in (('seq_fwd', GROUPS['blur'][0]), ('seq_rev', GROUPS['blur'][-1])):
        s = out[proto].set_index(['domain', 'sample_idx']).sort_index()
        a, b = s.loc[first].pred, ind.loc[first].pred
        print(f'smoke {proto} vs independent on {first}: {(a == b).sum()} of {len(a)} identical', flush=True)
        assert (a == b).all()
    assert list(out['seq_rev'].domain.unique()) == list(reversed(GROUPS['blur'])), out['seq_rev'].domain.unique()
    print('smoke OK', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed', nargs='?', type=int)
    p.add_argument('group', nargs='?', choices=[g for g in GROUPS if g != 'noise'])
    p.add_argument('protocol', nargs='?', choices=list(PROTOCOLS))
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    smoke() if a.smoke else run(a.seed, a.group, a.protocol)
