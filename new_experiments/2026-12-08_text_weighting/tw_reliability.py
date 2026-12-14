"""
Idea 3 screen: does the text margin rank cache entries by "zero-shot label is right" better than Ramen's entropy?

Scores per image (all from the same zero-shot logits l_c = 100 z^T t_c):
    neg_entropy  -H = sum_c p_c log p_c                      Ramen's weight is e^{-H}, monotone in this
    max_prob     p_(1)
    text_margin  m = z^T (t_(1) - t_(2)) = (l_(1) - l_(2)) / 100 = (log p_(1) - log p_(2)) / 100   (idea 3)

    r = ReliabilityScreen(stream)
    r.scores()                    # DataFrame: one row per image, the three scores + correct + domain
    r.auroc_table()               # AUROC of each score for zero-shot correctness, pooled and per domain
    r.retention_table()           # % wrong among the q% most confident images by each score
"""
import numpy as np
import pandas as pd
import torch

SCORES = ('neg_entropy', 'max_prob', 'text_margin')


def auroc(score, positive):
    """Mann-Whitney AUROC with average ranks for ties (no sklearn in this env)."""
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(score).rank(method='average').values
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


class ReliabilityScreen:

    def __init__(self, stream, chunk=20000):
        self.s, self.chunk = stream, chunk
        self._scores = None

    @torch.no_grad()
    def scores(self):
        if self._scores is not None:
            return self._scores
        s = self.s
        parts = {k: [] for k in SCORES}
        for a in range(0, s.n, self.chunk):
            lp = s.logp[a:a + self.chunk]
            p = lp.exp()
            top2 = lp.topk(2, dim=1).values
            parts['neg_entropy'].append((p * lp).sum(1).cpu())
            parts['max_prob'].append(top2[:, 0].exp().cpu())
            parts['text_margin'].append(((top2[:, 0] - top2[:, 1]) / 100).cpu())
        df = pd.DataFrame({k: torch.cat(v).numpy() for k, v in parts.items()})
        df['correct'] = s.correct
        df['domain'] = [s.domain_names[d] for d in s.domain]
        self._scores = df
        return df

    def auroc_table(self):
        df = self.scores()
        rows = [{'domain': 'pooled', 'n': len(df), 'n_correct': int(df.correct.sum()),
                 **{k: auroc(df[k], df.correct) for k in SCORES}}]
        for dom, g in df.groupby('domain', sort=True):
            rows.append({'domain': dom, 'n': len(g), 'n_correct': int(g.correct.sum()),
                         **{k: auroc(g[k], g.correct) for k in SCORES}})
        t = pd.DataFrame(rows)
        t['margin_minus_entropy'] = t.text_margin - t.neg_entropy
        return t

    def retention_table(self, keep=(0.05, 0.1, 0.2, 0.5)):
        """Among the `q` share of images each score calls most reliable: how many are zero-shot wrong."""
        df = self.scores()
        rows = []
        for q in keep:
            n_keep = int(round(q * len(df)))
            row = {'keep': q, 'n_keep': n_keep}
            for k in SCORES:
                top = np.argsort(-df[k].values, kind='stable')[:n_keep]
                row[f'{k}_wrong'] = int((~df.correct.values[top]).sum())
            rows.append(row)
        return pd.DataFrame(rows)

    def rank_correlation(self):
        df = self.scores()
        return df[list(SCORES)].rank().corr().loc['text_margin', 'neg_entropy']
