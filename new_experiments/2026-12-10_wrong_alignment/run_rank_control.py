"""CLI: post-hoc control C1 (rank-adjusted change Q), cached in results/.

    python run_rank_control.py ImageNetC5K,DomainNet,EuroSAT

Output: results/<ds>_s0_rankcontrol.pkl (A_Q, M_Q, pi_Q per image, stream order) and results/<ds>_s0_rankprofile.npy
(f_d(r), n_domains x C). Checks 20 images by hand against a loop implementation.
"""
import os
import sys

import numpy as np
import pandas as pd

from wa_data import CachedRun
from wa_decompose import LogitDecomposition, centred_logits

HERE = os.path.dirname(os.path.abspath(__file__))

for ds in sys.argv[1].split(','):
    run = CachedRun(ds)
    frame = run.frame()
    p0, p1 = run.probs()
    y, dom = frame['label'].to_numpy(), frame['domain_idx'].to_numpy()
    dec = LogitDecomposition(p0, p1, y, dom)
    table, f, G = dec.rank_control_table()
    worst = 0.0
    for i in range(20):
        s0, s1 = centred_logits(p0[i:i + 1])[0], centred_logits(p1[i:i + 1])[0]
        d, order = s1 - s0, np.argsort(-s0, kind='stable')
        q = d.copy()
        for r, c in enumerate(order):
            q[c] -= f[dom[i], r]
        q2 = q - G[dom[i]]
        pi = sum(q[c] < q[y[i]] for c in range(len(q))) / (len(q) - 1)
        pi2 = sum(q2[c] < q2[y[i]] for c in range(len(q2))) / (len(q2) - 1)
        worst = max(worst, abs(pi - table['pi_Q'][i]), abs(pi2 - table['pi_Q2'][i]),
                    abs(q[y[i]] - q[order[0]] - table['M_Q'][i]))
    A_delta = pd.read_pickle(os.path.join(HERE, 'results', f'{ds}_s0_decomposition.pkl'))['A_delta'].to_numpy()
    add = np.abs(table['A_F'] + table['A_G'] + table['A_Q2'] - A_delta).max()
    print(f'{ds}: by-hand check on 20 images, max abs diff {worst:.2e}; |A_F+A_G+A_Q2 - A_Δ| max {add:.1e}; '
          f'rank profile f_d(1..5) domain 0: {np.round(f[0, :5], 3)}, f_d at rank 100: {f[0, min(99, f.shape[1] - 1)]:.3f}')
    table.to_pickle(os.path.join(HERE, 'results', f'{ds}_s0_rankcontrol.pkl'))
    np.save(os.path.join(HERE, 'results', f'{ds}_s0_rankprofile.npy'), f)
    np.save(os.path.join(HERE, 'results', f'{ds}_s0_classoffset.npy'), G)
