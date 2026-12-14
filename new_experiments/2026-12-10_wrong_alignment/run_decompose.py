"""CLI: compute the per-image decomposition for one or more datasets and cache it in results/.

    python run_decompose.py ImageNetC5K,DomainNet,EuroSAT [--smoke]

--smoke uses the first 3,000 images and checks the decomposition by hand on 20 of them.
Output: results/<dataset>_s0_decomposition.pkl (frame of wa_data.CachedRun joined with LogitDecomposition.table()).
"""
import argparse
import os
import time

import numpy as np

from wa_data import CachedRun
from wa_decompose import LogitDecomposition, centred_logits

HERE = os.path.dirname(os.path.abspath(__file__))


def check_by_hand(p0, p1, y, dom, B, table, n=20):
    """Recompute A, M, pi of every part for n images with plain loops; return the max absolute difference."""
    worst = 0.0
    for i in range(n):
        s0, s1 = centred_logits(p0[i:i + 1])[0].astype(np.float64), centred_logits(p1[i:i + 1])[0].astype(np.float64)
        d = s1 - s0
        a = d @ s0 / (s0 @ s0)
        parts = dict(delta=d, S=a * s0, B=B[dom[i]].astype(np.float64), R=d - a * s0 - B[dom[i]])
        assert np.allclose(parts['S'] + parts['B'] + parts['R'], d, atol=1e-4)
        yh = int(s0.argmax())
        for k, v in parts.items():
            A = v[y[i]] - float(np.dot(p0[i].astype(np.float64), v))
            M = v[y[i]] - v[yh]
            pi = sum(v[c] < v[y[i]] for c in range(len(v))) / (len(v) - 1)
            worst = max(worst, abs(A - table[f'A_{k}'][i]), abs(M - table[f'M_{k}'][i]), abs(pi - table[f'pi_{k}'][i]))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    for ds in args.datasets.split(','):
        t = time.time()
        run = CachedRun(ds)
        frame = run.frame()
        p0, p1 = run.probs()
        if args.smoke:
            frame, p0, p1 = frame.iloc[:3000].reset_index(drop=True), p0[:3000], p1[:3000]
        dec = LogitDecomposition(p0, p1, frame['label'].to_numpy(), frame['domain_idx'].to_numpy())
        table = dec.table()
        out = frame.join(table)
        # Sanity: Ramen's argmax from the cached softmax equals the cached prediction; parts add up
        same = int((out['ramen_pred_logits'] == out['ramen_pred']).sum())
        zs_same = int((out['zs_pred'] == out['noadapt_pred']).sum())
        filed = int((out['zs_pred'] == out['zs_pred_probe']).sum())
        add = np.abs(out['A_S'] + out['A_B'] + out['A_R'] - out['A_delta']).max()
        print(f'{ds}: {len(out):,} images, {dec.C} classes, {dec.n_floored:,} probabilities floored')
        print(f'  Ramen argmax(softmax) == cached Ramen pred: {same:,} of {len(out):,}')
        print(f'  zero-shot argmax == cached NoAdapt pred: {zs_same:,} of {len(out):,}; '
              f'== class Ramen filed under (probe): {filed:,} of {len(out):,}')
        print(f'  max |A_S + A_B + A_R - A_delta| = {add:.2e}')
        if args.smoke:
            B = dec.shared_shift()
            print(f'  by-hand check on 20 images: max abs diff {check_by_hand(p0, p1, out.label.to_numpy(), out.domain_idx.to_numpy(), B, out):.2e}')
        else:
            out.to_pickle(os.path.join(HERE, 'results', f'{ds}_s0_decomposition.pkl'))
        print(f'  {time.time() - t:.0f} s')


if __name__ == '__main__':
    main()
