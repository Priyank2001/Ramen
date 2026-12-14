"""
Idea 1 probe: how much of a query's class weight lands on the queue of its TRUE class (uses true labels: a
measurement, not a method).

For query i, with C_i the class queues that are non-empty when i retrieves and log w[i, c] from a ClassWeights family:

    pi[i, c] = w[i, c] / sum_{c' in C_i} w[i, c']          (c in C_i; 0 otherwise)
    true_mass = pi[i, y_i]        own_mass = pi[i, yhat_i]       n_eff = 1 / sum_c pi[i, c]^2
    true_rank = 1 + #{c in C_i : pi[i, c] > pi[i, y_i]} + (#ties)/2   (mid-rank; nan if y_i's queue is empty)

    probe = QueueMassProbe(stream)
    per_image = probe.per_image(SemanticSoft(50))   # DataFrame, one row per stream image
    row = probe.summary(SemanticSoft(50))           # dict of pooled means, split zero-shot right / wrong

Ignored on purpose (class level only): the per-entry factor e^{-H_j} e^{-beta d_ij}, which entry of a queue is
retrieved, and whether that entry's true label equals its queue's class.
"""
import numpy as np
import pandas as pd
import torch


class QueueMassProbe:

    def __init__(self, stream, chunk=5000):
        self.s, self.chunk = stream, chunk

    @torch.no_grad()
    def per_image(self, weights):
        s = self.s
        out = {k: np.empty(s.n, np.float32) for k in ('true_mass', 'own_mass', 'n_eff', 'true_rank')}
        label = torch.tensor(s.label, device=s.logp.device)
        pred = torch.tensor(s.pred, device=s.logp.device)
        for a in range(0, s.n, self.chunk):
            sl = slice(a, min(a + self.chunk, s.n))
            logw = weights(s.logp[sl], s.T).float()
            mask = s.nonempty(sl)
            pi = logw.masked_fill(~mask, -torch.inf).softmax(dim=1)
            y, yh = label[sl], pred[sl]
            t = pi.gather(1, y[:, None]).squeeze(1)
            # mid-rank among non-empty queues, so ties (e.g. uniform weights) do not count as rank 1
            ties = ((pi == t[:, None]) & mask).sum(1).float() - 1
            rank = (pi > t[:, None]).sum(1).float() + 1 + ties / 2
            rank[~mask.gather(1, y[:, None]).squeeze(1)] = torch.nan
            out['true_mass'][sl] = t.cpu().numpy()
            out['own_mass'][sl] = pi.gather(1, yh[:, None]).squeeze(1).cpu().numpy()
            out['n_eff'][sl] = (1.0 / (pi ** 2).sum(1)).cpu().numpy()
            out['true_rank'][sl] = rank.cpu().numpy()
        df = pd.DataFrame(out)
        df['correct'] = s.correct
        df['domain'] = s.domain
        return df

    def summary(self, weights):
        d = self.per_image(weights)
        row = {'name': weights.name, 'family': weights.family, 'param': weights.param,
               'median_n_eff': float(d.n_eff.median()), 'mean_n_eff': float(d.n_eff.mean())}
        for tag, g in (('wrong', d[~d.correct]), ('right', d[d.correct])):
            row[f'M_true_{tag}'] = float(g.true_mass.mean())
            row[f'M_own_{tag}'] = float(g.own_mass.mean())
            row[f'top1_{tag}'] = float((g.true_rank == 1).mean())
            row[f'top10_{tag}'] = float((g.true_rank <= 10).mean())
            row[f'n_{tag}'] = len(g)
        row['true_queue_empty_wrong'] = float(d[~d.correct].true_rank.isna().mean())
        return row


def matched(frontier, ref_n_eff, family):
    """
    The grid point of `family` whose median n_eff is nearest the reference's (in log n_eff), plus the log-linear
    interpolation of M_true_wrong / M_true_right at exactly the reference n_eff (pre-registered rule G1).
    """
    f = frontier[frontier.family == family].sort_values('median_n_eff')
    x = np.log(f.median_n_eff.values)
    nearest = f.iloc[int(np.argmin(np.abs(x - np.log(ref_n_eff))))]
    interp = {k: float(np.interp(np.log(ref_n_eff), x, f[k].values)) if x.min() <= np.log(ref_n_eff) <= x.max()
              else np.nan for k in ('M_true_wrong', 'M_true_right')}
    return nearest, interp


def versus_zs_prob_curve(frontier, ys=('M_true_wrong', 'M_true_right')):
    """
    Descriptive (not pre-registered): for each grid point of every non-zs_prob family, the zs_prob curve's value at
    exactly the same median n_eff (log-linear interpolation over the T sweep) and the ratio variant / zs_prob.
    NaN when the point's n_eff lies outside the range the T sweep covers.
    """
    zs = frontier[frontier.family == 'zs_prob'].sort_values('median_n_eff')
    x = np.log(zs.median_n_eff.values)
    rows = frontier[~frontier.family.isin(['zs_prob', 'uniform'])].copy()
    lx = np.log(rows.median_n_eff.values)
    inside = (lx >= x.min()) & (lx <= x.max())
    for y in ys:
        ref = np.interp(lx, x, zs[y].values)
        rows[f'zs_curve_{y}'] = np.where(inside, ref, np.nan)
        rows[f'ratio_{y}'] = rows[y] / rows[f'zs_curve_{y}']
    return rows
