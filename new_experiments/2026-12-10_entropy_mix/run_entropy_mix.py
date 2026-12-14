"""CLI: apply every rule to the cached softmax pairs and cache per-image predictions.

    python run_entropy_mix.py <dataset,...> <seed,...> [--T 0.25,0.5,1,2]

Output: results/<ds>_s<seed>_mix.pkl (label, domain, zs_pred, H0, H1, one '<rule>' prediction column and '<rule>_w1' per
rule). Rows are processed in chunks; const_mix uses the stream-mean w1 of ent_mix (T = 1) and of each ent_mix_T.
"""
import argparse
import os

import numpy as np

from em_combiners import ConstantMix, EntropyMix, MinEntropy, RamenOnly, entropy
from em_data import PredictionPair

HERE = os.path.dirname(os.path.abspath(__file__))


def apply(rule, p0, p1, chunk=50_000):
    preds, w = [], []
    for lo in range(0, len(p0), chunk):
        a, b = np.asarray(p0[lo:lo + chunk], np.float32), np.asarray(p1[lo:lo + chunk], np.float32)
        pr, wi = rule(a, b)
        preds.append(pr), w.append(wi)
    return np.concatenate(preds), np.concatenate(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets'), ap.add_argument('seeds')
    ap.add_argument('--T', default='0.25,0.5,1,2')
    args = ap.parse_args()
    for ds in args.datasets.split(','):
        for seed in map(int, args.seeds.split(',')):
            pair = PredictionPair(ds, seed)
            if not pair.available():
                print(f'{ds} s{seed}: no cached Ramen softmax, skipped')
                continue
            frame, p0, p1 = pair.load()
            out = frame.copy()
            rules = [RamenOnly(), MinEntropy()] + [EntropyMix(float(t)) for t in args.T.split(',')]
            for rule in rules:
                out[rule.name], out[f'{rule.name}_w1'] = apply(rule, p0, p1)
            for rule in [r for r in rules if isinstance(r, EntropyMix)]:
                ctrl = ConstantMix(out[f'{rule.name}_w1'].mean(), name=rule.name.replace('ent_mix', 'const_mix'))
                out[ctrl.name], out[f'{ctrl.name}_w1'] = apply(ctrl, p0, p1)
            out['zs_pred'] = apply(type('ZS', (), {'__call__': lambda s, a, b: (a.argmax(1), np.zeros(len(a)))})(), p0, p1)[0]
            h0, h1 = [], []
            for lo in range(0, len(p0), 50_000):
                h0.append(entropy(np.asarray(p0[lo:lo + 50_000], np.float32)))
                h1.append(entropy(np.asarray(p1[lo:lo + 50_000], np.float32)))
            out['H0'], out['H1'] = np.concatenate(h0), np.concatenate(h1)
            same = (out['ramen'] == out['ramen_pred']).mean()
            print(f'{ds} s{seed}: {len(out):,} images; ramen rule == cached Ramen pred on {same:.4%}')
            assert same == 1.0, 'ramen rule does not reproduce the cached Ramen predictions'
            out.to_pickle(os.path.join(HERE, 'results', f'{ds}_s{seed}_mix.pkl'))


if __name__ == '__main__':
    main()
