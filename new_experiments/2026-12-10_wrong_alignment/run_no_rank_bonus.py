"""CLI: exploratory E2 (README), predictions without the rank effect F, cached in results/.

    python run_no_rank_bonus.py ImageNetC5K,DomainNet,EuroSAT

Output: results/<ds>_s0_noF.pkl with columns noF_dom_pred (f per domain) and noF_pool_pred (f pooled over the stream).
Not causal (f uses the whole stream); exploratory only.
"""
import os
import sys

import numpy as np
import pandas as pd

from wa_data import CachedRun
from wa_decompose import LogitDecomposition

HERE = os.path.dirname(os.path.abspath(__file__))

for ds in sys.argv[1].split(','):
    run = CachedRun(ds)
    frame = run.frame()
    p0, p1 = run.probs()
    dom = frame['domain_idx'].to_numpy()
    dec = LogitDecomposition(p0, p1, frame['label'].to_numpy(), dom)
    f_dom = np.load(os.path.join(HERE, 'results', f'{ds}_s0_rankprofile.npy'))
    counts = np.bincount(dom)
    f_pool = (f_dom * counts[:, None]).sum(0) / counts.sum()
    out = {k: np.empty(dec.n, np.int64) for k in ('noF_dom_pred', 'noF_pool_pred')}
    for sl, p0c, p1c, s0, s1, delta, a in dec._chunks():
        order = np.argsort(-s0, axis=1, kind='stable')
        for key, prof in (('noF_dom_pred', f_dom[dom[sl]]), ('noF_pool_pred', np.broadcast_to(f_pool, s0.shape))):
            F = np.empty_like(delta)
            np.put_along_axis(F, order, prof, 1)
            out[key][sl] = (s1 - F).argmax(1)
    pd.DataFrame(out).to_pickle(os.path.join(HERE, 'results', f'{ds}_s0_noF.pkl'))
    print(ds, 'done')
