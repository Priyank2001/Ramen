"""POST-HOC checks on the same-step arms (decided after seeing the pre-registered share; label them so in any report).

1. Continuous share. The pre-registered share uses the median of pi(Q2) on W. With 10 classes (EuroSAT) pi takes values
   k/9, so the median saturates; the mean of pi and the mean of M(Q2) are continuous companions.
2. Shuffled partner domain. Batches mix domains, so the step that `shuffled` borrows (from stream row i-1 of the same
   batch of 100, wrapping) can come from another domain. Splitting W by whether the partner shares the domain asks
   whether a same-domain step carries more of the true-class lift.

Usage:
    from ss_analysis import ArmAnalysis
    from ss_posthoc import continuous_share, partner_domain_split
    a = ArmAnalysis('DomainNet').compute()
    continuous_share(a.frame); partner_domain_split(a.frame)
"""
import numpy as np
import pandas as pd

from ss_experiment import ARMS

BATCH = 100


def wrong_set(frame):
    return frame[frame.zs_pred != frame.label]


def continuous_share(frame):
    """Per arm: mean pi(Q2) on W, its share vs Ramen, and mean M(Q2) on W as a fraction of Ramen's."""
    w = wrong_set(frame)
    mean_pi_r, m_r = w['ramen_pi_Q2'].mean(), w['ramen_M_Q2'].mean()
    rows = []
    for arm in ARMS:
        mean_pi = w[f'{arm}_pi_Q2'].mean()
        rows.append({'arm': arm, 'mean π(Q²) on W': mean_pi, 'share (mean π)': (mean_pi - 0.5) / (mean_pi_r - 0.5),
                     'M(Q²) as fraction of Ramen': w[f'{arm}_M_Q2'].mean() / m_r})
    return pd.DataFrame(rows).set_index('arm')


def partner_rows(n, batch=BATCH):
    """Row whose step image i receives under torch.roll(g, 1, dims=0) inside its batch (stream order)."""
    i = np.arange(n)
    start = (i // batch) * batch
    size = np.minimum(batch, n - start)
    return start + (i - start - 1) % size


def partner_domain_split(frame):
    """Shuffled arm on W, split by whether the borrowed step came from an image of the same domain."""
    frame = frame.reset_index(drop=True)
    dom = frame['domain_idx'].to_numpy()
    same = dom == dom[partner_rows(len(frame))]
    wmask = (frame.zs_pred != frame.label).to_numpy()
    pi_r = frame.loc[wmask, 'ramen_pi_Q2'].median()
    rows = []
    for label, m in (('same domain', same), ('other domain', ~same)):
        sel = frame[wmask & m]
        pi = sel['shuffled_pi_Q2'].median()
        rows.append({'partner': label, 'images in W': len(sel), 'of W (%)': 100 * len(sel) / wmask.sum(),
                     'median π(Q²) shuffled': pi, 'share s': (pi - 0.5) / (pi_r - 0.5),
                     'mean M(Q²) shuffled / Ramen (same images)':
                         sel['shuffled_M_Q2'].mean() / sel['ramen_M_Q2'].mean()})
    return pd.DataFrame(rows).set_index('partner')
