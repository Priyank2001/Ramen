"""
Our cached benchmark runs next to the published numbers (no GPU).

    python results_table.py            # seed 0; prints accuracy table, gains over our zero-shot, and the literature rows
    from results_table import our_results; our_results(seeds=[0])   # DataFrame: run x dataset (mean over seeds given)
    from results_table import paired_vs_ramen; paired_vs_ramen('active_prob_T3', bs=1, seed=0)   # per-dataset paired table
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from literature import CROSS, IMAGENET, LITERATURE, add_averages  # noqa: E402

RESULTS = os.path.join(os.path.dirname(HERE), 'results')
OUR_RUNS = {'Zero-shot (ours)': ('NoAdapt', 100), 'Ramen bs1': ('Ramen', 1), 'Ramen bs100': ('Ramen', 100),
            'T3 bs1': ('active_prob_T3', 1), 'T3 bs100': ('active_prob_T3', 100)}


def _load(dataset, run, bs, seed):
    path = os.path.join(RESULTS, f'VLMB_{dataset}_clip_vitbase16_mixed_nall_bs{bs}_s{seed}_{run}.pkl')
    return pd.read_pickle(path).sort_values('sample_idx').reset_index(drop=True) if os.path.exists(path) else None


def paired_vs_ramen(run, bs=1, seed=0, n_boot=2000):
    """
    Per dataset, `run` vs Ramen on the same stream (same bs, seed), paired by image: accuracy gain, counts of images
    fixed (Ramen wrong -> run right) and broken (Ramen right -> run wrong), and a 95% bootstrap CI of the gain over
    images. The CI is within-stream sampling only; it is not a noise floor over seeds.
    """
    rng = np.random.default_rng(0)
    rows = []
    for d in IMAGENET + CROSS:
        a, b = _load(d, 'Ramen', bs, seed), _load(d, run, bs, seed)
        if a is None or b is None:
            continue
        assert (a.sample_idx.values == b.sample_idx.values).all()
        diff = b.correct.values.astype(float) - a.correct.values.astype(float)
        boot = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1) * 100
        rows.append({'dataset': d, 'images': len(diff), 'Ramen': a.correct.mean() * 100, run: b.correct.mean() * 100,
                     'gain': diff.mean() * 100, 'CI low': np.percentile(boot, 2.5), 'CI high': np.percentile(boot, 97.5),
                     'fixed': int((diff > 0).sum()), 'broken': int((diff < 0).sum()),
                     'same pred %': (a.pred.values == b.pred.values).mean() * 100})
    return pd.DataFrame(rows).set_index('dataset')


def _accuracy(dataset, run, bs, seed):
    path = os.path.join(RESULTS, f'VLMB_{dataset}_clip_vitbase16_mixed_nall_bs{bs}_s{seed}_{run}.pkl')
    return pd.read_pickle(path).correct.mean() * 100 if os.path.exists(path) else float('nan')


def our_results(seeds=(0,)):
    rows = {label: {d: pd.Series([_accuracy(d, run, bs, s) for s in seeds]).mean() for d in IMAGENET + CROSS}
            for label, (run, bs) in OUR_RUNS.items()}
    table = pd.DataFrame(rows).T
    return table.dropna(how='all')


def main(seeds=(0,)):
    ours = add_averages(our_results(seeds))
    pd.set_option('display.width', 250)
    print(f'Our runs (seeds {list(seeds)}), accuracy %:')
    print(ours.round(2).to_string())
    if 'Zero-shot (ours)' in ours.index:
        print('\nGain over our zero-shot:')
        print((ours.drop('Zero-shot (ours)') - ours.loc['Zero-shot (ours)']).round(2).to_string())
    for bs in (1, 100):
        paired = paired_vs_ramen('active_prob_T3', bs, seeds[0])
        if len(paired):
            print(f'\nT3 vs Ramen, bs {bs}, seed {seeds[0]}, paired by image (CI = bootstrap over images, not a seed floor):')
            print(paired.round(2).to_string())
    lit = add_averages(LITERATURE)
    print('\nLiterature (PTA Tables 1-2, ViT-B/16, batch 1):')
    print(lit.round(2).to_string())
    print('\nGain over own CLIP baseline in the literature (cross-domain vs "CLIP dagger", ImageNet vs single-prompt CLIP):')
    base = lit.loc['CLIP dagger'].combine_first(lit.loc['CLIP (single prompt)'])
    print((lit - base).drop(['CLIP dagger', 'CLIP (single prompt)']).round(2).to_string())


if __name__ == '__main__':
    main(tuple(int(s) for s in sys.argv[1:]) or (0,))
