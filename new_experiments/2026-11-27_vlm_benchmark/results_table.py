"""
Our cached benchmark runs next to the published numbers (no GPU).

    python results_table.py            # seed 0; prints accuracy table, gains over our zero-shot, and the literature rows
    from results_table import our_results; our_results(seeds=[0])   # DataFrame: run x dataset (mean over seeds given)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from literature import CROSS, IMAGENET, LITERATURE, add_averages  # noqa: E402

RESULTS = os.path.join(os.path.dirname(HERE), 'results')
OUR_RUNS = {'Zero-shot (ours)': ('NoAdapt', 100), 'Ramen bs1': ('Ramen', 1), 'Ramen bs100': ('Ramen', 100),
            'T3 bs1': ('active_prob_T3', 1)}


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
    lit = add_averages(LITERATURE)
    print('\nLiterature (PTA Tables 1-2, ViT-B/16, batch 1):')
    print(lit.round(2).to_string())
    print('\nGain over own CLIP baseline in the literature (cross-domain vs "CLIP dagger", ImageNet vs single-prompt CLIP):')
    base = lit.loc['CLIP dagger'].combine_first(lit.loc['CLIP (single prompt)'])
    print((lit - base).drop(['CLIP dagger', 'CLIP (single prompt)']).round(2).to_string())


if __name__ == '__main__':
    main(tuple(int(s) for s in sys.argv[1:]) or (0,))
