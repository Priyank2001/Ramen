"""
Descriptive hubness analysis on the ImageNet family (pure functions over an ImageNetView; no GPU, no side effects).

    from data import ImageNetView
    from analysis import HubProfile, SinkAlignment, SinkErrors, RamenOnSinks
    v = ImageNetView('ImageNetC5K')
    HubProfile(v).table()                                 # hubness per domain (zero-shot)
    SinkAlignment(v, clean_mean=ImageNetView('ImageNet').Z.mean(0)).table()
    SinkErrors(v).table(); SinkErrors(v).class_matched()  # sink-absorbed errors vs the other errors
    RamenOnSinks(v).table()                               # what Ramen does to them, per seed

Definitions (per domain d, zero-shot predictions):
- hubs H_d = the k = 10 most-predicted classes (top 1% of the 1,000).
- sink error: wrong, predicted class in H_d, true class not in H_d. other error: wrong, predicted class not in H_d.
  (Wrong with both in H_d is counted apart and left out of both groups.)
- rank of the true class: 1 + number of classes with a larger cosine.
"""
import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr

HUB_K = 10


def hubs_of(pred, C, k=HUB_K):
    n = np.bincount(pred, minlength=C)
    return np.argsort(-n, kind='stable')[:k], n


def true_rank(cos, y):
    return (cos > cos[np.arange(len(y)), y][:, None]).sum(1) + 1


class HubProfile:
    """How concentrated the predictions are, per domain: skew of N_1, share of the top-1% classes vs their true share."""

    def __init__(self, view, pred=None):
        self.v, self.pred = view, view.zs_pred if pred is None else pred

    def row(self, domain):
        v, m = self.v, self.v.rows(domain)
        y, p = v.label[m], self.pred[m]
        hubs, n = hubs_of(p, v.C)
        t = np.bincount(y, minlength=v.C)
        top = hubs[0]
        return dict(domain=domain or 'all', images=int(m.sum()), classes_present=int((t > 0).sum()),
                    correct=int((p == y).sum()), acc=100 * (p == y).mean(), skew_N1=skew(n),
                    hub_share_pct=100 * n[hubs].sum() / m.sum(), hub_true_share_pct=100 * t[hubs].sum() / m.sum(),
                    never_predicted=int((n == 0).sum()), pred_outside_present_pct=100 * (t[p] == 0).mean(),
                    top_hub=v.names[top], top_hub_pred=int(n[top]), top_hub_true=int(t[top]))

    def table(self, with_all=True):
        rows = [self.row(d) for d in self.v.domains]
        if with_all and len(self.v.domains) > 1:
            rows.append(self.row(None))
        return pd.DataFrame(rows)

    def top_hubs(self, domain, k=HUB_K):
        v, m = self.v, self.v.rows(domain)
        hubs, n = hubs_of(self.pred[m], v.C, k)
        t = np.bincount(v.label[m], minlength=v.C)
        return pd.DataFrame(dict(rank=np.arange(1, k + 1), cls=v.names[hubs], predicted=n[hubs], true=t[hubs]))


class SinkAlignment:
    """
    Is the hub the class whose text embedding is most aligned with the domain's mean image feature? Label-free:
    a_c = w_c . mu_d (mu_d = mean zero-shot feature of domain d) and b_c = w_c . (mu_d - mu_clean).
    Rank 1 = most aligned of 1,000; a random class has median rank ~500.
    """

    def __init__(self, view, clean_mean):
        self.v, self.mu0 = view, clean_mean

    def row(self, domain):
        v, m = self.v, self.v.rows(domain)
        hubs, n = hubs_of(v.zs_pred[m], v.C)
        mu = v.Z[m].mean(0)
        a, b = v.W @ mu, v.W @ (mu - self.mu0)
        rank = lambda s, c: int((s > s[c]).sum() + 1)
        top_a = set(np.argsort(-a)[:HUB_K])
        return dict(domain=domain, top_hub=v.names[hubs[0]], top_hub_pred=int(n[hubs[0]]),
                    rank_by_mean=rank(a, hubs[0]), rank_by_shift=rank(b, hubs[0]),
                    most_aligned_class=v.names[a.argmax()],
                    hubs_in_top10_aligned=len(top_a & set(hubs)),  # random expectation 10 * 10 / 1000 = 0.1
                    median_rank_of_10_hubs=float(np.median([rank(a, c) for c in hubs])),
                    spearman_align_vs_count=spearmanr(a, n)[0])

    def table(self):
        return pd.DataFrame([self.row(d) for d in self.v.domains])


class SinkErrors:
    """Splits each domain's zero-shot errors into sink errors and other errors and compares what is left in them."""

    def __init__(self, view):
        self.v = view
        self.rank = true_rank(view.cos, view.label)
        self.group = np.full(len(view.label), 'correct', dtype=object)
        self.hubs = {}
        for d in view.domains:
            m = view.rows(d)
            hubs, _ = hubs_of(view.zs_pred[m], view.C)
            self.hubs[d] = hubs
            wrong = m & (view.zs_pred != view.label)
            ph, th = np.isin(view.zs_pred, hubs), np.isin(view.label, hubs)
            self.group[wrong & ph & ~th] = 'sink'
            self.group[wrong & ~ph] = 'other'
            self.group[wrong & ph & th] = 'hub-to-hub'

    def _rank_without_hubs(self, idx, hubs):
        cos = self.v.cos[idx].copy()
        cos[:, hubs] = -np.inf
        return true_rank(cos, self.v.label[idx])

    def row(self, d):
        v, m = self.v, self.v.rows(d)
        sink, other = m & (self.group == 'sink'), m & (self.group == 'other')
        wrong = m & (v.zs_pred != v.label)
        r_nohub = self._rank_without_hubs(np.flatnonzero(sink), self.hubs[d])
        W = v.W
        return dict(domain=d, wrong=int(wrong.sum()), sink=int(sink.sum()), other=int(other.sum()),
                    hub_to_hub=int((m & (self.group == 'hub-to-hub')).sum()),
                    sink_pct_of_wrong=100 * sink.sum() / wrong.sum(),
                    sink_source_classes=len(np.unique(v.label[sink])),
                    median_rank_sink=float(np.median(self.rank[sink])), median_rank_other=float(np.median(self.rank[other])),
                    top5_other_pct=100 * (self.rank[other] <= 5).mean(),
                    top1_after_hub_removal_pct=100 * (r_nohub == 1).mean(),
                    top5_after_hub_removal_pct=100 * (r_nohub <= 5).mean(),
                    true_is_runner_up_pct=100 * (self.rank[sink] == 2).mean(),
                    textcos_true_vs_pred_sink=float(np.median((W[v.label[sink]] * W[v.zs_pred[sink]]).sum(1))),
                    textcos_true_vs_pred_other=float(np.median((W[v.label[other]] * W[v.zs_pred[other]]).sum(1))),
                    conf_sink=float(v.df.conf.values[sink].mean()), conf_other=float(v.df.conf.values[other].mean()))

    def table(self):
        return pd.DataFrame([self.row(d) for d in self.v.domains])

    def class_matched(self):
        """
        Control for 'sink images come from harder classes': within each (domain, true class) that has both a sink
        and an other error, mean log2 rank of sink errors minus that of other errors. > 0 = sink errors keep less
        class evidence than other errors of the same class in the same corruption.
        """
        v = self.v
        df = pd.DataFrame(dict(d=v.domain, y=v.label, g=self.group, lr=np.log2(self.rank)))
        df = df[df.g.isin(['sink', 'other'])]
        piv = df.groupby(['d', 'y', 'g']).lr.mean().unstack('g').dropna()
        diff = (piv['sink'] - piv['other']).groupby(level='d')
        return pd.DataFrame(dict(pairs=diff.size(), median_log2_rank_diff=diff.median(),
                                 sink_worse_pct=diff.apply(lambda s: 100 * (s > 0).mean()))).reindex(v.domains)

    def clean_inflow(self, d, k=5, sources=3):
        """For each of the top-k hubs: wrong images it absorbs, how many source classes, the largest sources."""
        v, m = self.v, self.v.rows(d)
        rows = []
        for c in self.hubs[d][:k]:
            w = m & (v.zs_pred == c) & (v.label != c)
            cls, cnt = np.unique(v.label[w], return_counts=True)
            o = np.argsort(-cnt)[:sources]
            rows.append(dict(hub=v.names[c], wrong_absorbed=int(w.sum()), source_classes=len(cls),
                             largest_sources=', '.join(f'{v.names[cls[i]]} ({cnt[i]})' for i in o),
                             median_textcos=float(np.median(v.W[v.label[w]] @ v.W[c]))))
        return pd.DataFrame(rows)


class RamenOnSinks:
    """Cached Ramen predictions on the zero-shot sink and other errors, per domain and seed (fix = Ramen right)."""

    def __init__(self, view, sink_errors=None):
        self.v = view
        self.se = sink_errors or SinkErrors(view)

    def table(self):
        v, rows = self.v, []
        for s, rp in v.ramen_pred.items():
            for d in v.domains:
                m = v.rows(d)
                sink, other = m & (self.se.group == 'sink'), m & (self.se.group == 'other')
                right = m & (self.se.group == 'correct')
                top = self.se.hubs[d][0]
                hubs = self.se.hubs[d]
                rows.append(dict(seed=s, domain=d, sink=int(sink.sum()), other=int(other.sum()),
                                 sink_fixed=int((rp[sink] == v.label[sink]).sum()),
                                 other_fixed=int((rp[other] == v.label[other]).sum()),
                                 sink_still_in_hubs=int(np.isin(rp[sink], hubs).sum()),
                                 right_broken=int((rp[right] != v.label[right]).sum()), right=int(right.sum()),
                                 top_hub=v.names[top], top_hub_pred_zs=int((v.zs_pred[m] == top).sum()),
                                 top_hub_pred_ramen=int((rp[m] == top).sum()),
                                 hub_share_ramen_pct=100 * np.isin(rp[m], hubs).mean(),
                                 hub_share_zs_pct=100 * np.isin(v.zs_pred[m], hubs).mean()))
        t = pd.DataFrame(rows)
        t['sink_fix_pct'] = 100 * t.sink_fixed / t.sink
        t['other_fix_pct'] = 100 * t.other_fixed / t.other
        return t


def mask_hubs_gain(view, sink_errors):
    """
    Most that removing each domain's hubs could give: predict argmax over classes not in H_d (H_d from the whole
    domain, so it uses the domain id and the full stream: optimistic). Fixed = sink errors whose true class becomes
    the top; broken = correct images whose true class is a hub (they can no longer be predicted).
    """
    rows = []
    for d in view.domains:
        m, hubs = view.rows(d), sink_errors.hubs[d]
        cos = view.cos[m].copy()
        cos[:, hubs] = -np.inf
        p, y = cos.argmax(1), view.label[m]
        zs_right = view.zs_pred[m] == y
        fixed, broken = int((~zs_right & (p == y)).sum()), int((zs_right & (p != y)).sum())
        rows.append(dict(domain=d, images=int(m.sum()), fixed=fixed, broken=broken, net=fixed - broken,
                         gain_pts=100 * (fixed - broken) / m.sum()))
    return pd.DataFrame(rows)


def fix_by_rank(view, sink_errors, seed=0, bins=(2, 6, 21, 101, 1001)):
    """
    Ramen fix rate of sink vs other errors within bins of the zero-shot true-class rank (pooled over domains).
    Rank 1 errors (28 on ImageNet-C, all 'other') are exact fp16 cosine ties and are left out.
    """
    rp, g, r = view.ramen_pred[seed], sink_errors.group, sink_errors.rank
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        for grp in ('sink', 'other'):
            s = (g == grp) & (r >= lo) & (r < hi)
            rows.append(dict(rank_bin=f'{lo}-{hi - 1}', group=grp, errors=int(s.sum()),
                             fixed=int((rp[s] == view.label[s]).sum())))
    t = pd.DataFrame(rows)
    t['fix_pct'] = 100 * t.fixed / t.errors.clip(lower=1)
    return t
