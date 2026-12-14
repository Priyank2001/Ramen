"""
Analyses over the arrays written by extract.py (no image loading except ImageStats; GPU optional for kNN / probes).

    from analysis import Anatomy
    a = Anatomy()                       # 75,000 corrupted rows + 50,000 clean rows, zero-shot groups per corruption
    a.logit_lens('cls')                 # M1: per layer x group, accuracy and median rank of the true / final class
    a.divergence('cls')                 # M2: per layer x group, cos(corrupted, clean partner)
    a.key_quality('cls')                # M3: per layer, 10-NN same-class / same-corruption share (corrupted and clean)
    a.probes('cls')                     # M4: per layer, clean-trained linear probe top-1 per group (USES clean labels)
    a.heatmaps()                        # M5: concentration and overlap with the clean true-class map, per group
    a.patch_drop()                      # M6: relevance-guided vs random patch dropping, per corruption

Groups (per corruption, from the layer-12 zero-shot prediction of these features): correct, sink (wrong, predicted
into one of the corruption's 10 most-predicted classes, true class not one of them), other (wrong, predicted outside
them), hub-to-hub (left out). Labels are used to describe; nothing here is a method except M6, which is label-free.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pairs import OUT, clean_rows, corrupted_rows  # noqa: E402

TEXT_HEAD = os.path.join(os.path.dirname(HERE), '2026-11-21_hubness', 'results', 'ImageNetC5K_text_features.npy')
HUB_K, LAYERS = 10, 12
GROUPS = ['correct', 'sink', 'other']
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def class_names():
    from datasets.corruption.utils import read_classnames
    n = read_classnames(os.path.expanduser('~/data/corruption/ImageNet-C/classnames.txt'))
    return np.array([n[w] for w in sorted(n)])


def ranks_of(scores, cls):
    """1 + number of classes scored above class cls[i], for each row (scores (n, C) numpy or torch)."""
    s = torch.as_tensor(scores, device=DEV, dtype=torch.float32)
    c = torch.as_tensor(cls, device=DEV)
    return ((s > s.gather(1, c[:, None])).sum(1) + 1).cpu().numpy()


class Anatomy:

    def __init__(self):
        self.rows = corrupted_rows()
        self.clean = clean_rows()
        self.names = class_names()
        W = np.load(TEXT_HEAD).astype(np.float32)
        self.W = W / np.linalg.norm(W, axis=1, keepdims=True)
        self.Wt = torch.tensor(self.W, device=DEV)
        self.A = {k: np.load(os.path.join(OUT, f'inc_{k}.npy'), mmap_mode='r') for k in
                  ('cls', 'patch_mean', 'rel_pred', 'rel_true', 'drop_rel', 'drop_rand')}
        self.C = {k: np.load(os.path.join(OUT, f'clean_{k}.npy'), mmap_mode='r') for k in
                  ('cls', 'patch_mean', 'rel_pred', 'rel_true', 'drop_rel', 'drop_rand')}
        self.y = self.rows.label.values
        self.domain = self.rows.domain.values
        self.domains = list(dict.fromkeys(sorted(set(self.domain), key=list(self.rows.domain.unique()).index)))
        self.pair = self.rows.clean_idx.values
        self.yc = self.clean.label.values
        self.pred = self.predict(self.A['cls'][:, -1])
        self.pred_clean = self.predict(self.C['cls'][:, -1])
        self._groups()

    # ------------------------------------------------------------------ basics
    def scores(self, feats):
        return torch.as_tensor(np.asarray(feats, dtype=np.float32), device=DEV) @ self.Wt.T

    def predict(self, feats, chunk=25000):
        return np.concatenate([self.scores(feats[i:i + chunk]).argmax(1).cpu().numpy()
                               for i in range(0, len(feats), chunk)])

    def _groups(self):
        g = np.full(len(self.y), 'correct', dtype=object)
        self.hubs = {}
        for d in self.domains:
            m = self.domain == d
            n = np.bincount(self.pred[m], minlength=len(self.W))
            hubs = np.argsort(-n, kind='stable')[:HUB_K]
            self.hubs[d] = hubs
            wrong = m & (self.pred != self.y)
            ph, th = np.isin(self.pred, hubs), np.isin(self.y, hubs)
            g[wrong & ph & ~th], g[wrong & ~ph], g[wrong & ph & th] = 'sink', 'other', 'hub-to-hub'
        self.group = g
        self.held_out_clean = ~np.isin(np.arange(len(self.yc)), np.unique(self.pair))  # 45,000 probe-training rows

    def group_counts(self):
        t = pd.crosstab(self.domain, self.group).reindex(self.domains)
        t['images'] = t.sum(1)
        return t

    def _layer_ranks(self, kind, clean=False, chunk=25000):
        """(n, 12) rank of the true class and (n, 12) rank of the layer-12 prediction, per layer."""
        F, y, p = (self.C[kind], self.yc, self.pred_clean) if clean else (self.A[kind], self.y, self.pred)
        rt, rp = np.zeros((len(y), LAYERS), np.int32), np.zeros((len(y), LAYERS), np.int32)
        for i in range(0, len(y), chunk):
            for l in range(LAYERS):
                s = self.scores(F[i:i + chunk, l])
                rt[i:i + chunk, l] = ranks_of(s, y[i:i + chunk])
                rp[i:i + chunk, l] = ranks_of(s, p[i:i + chunk])
        return rt, rp

    # ------------------------------------------------------------------ M1
    def logit_lens(self, kind='cls'):
        if not hasattr(self, '_lens'):
            self._lens = {}
        if kind not in self._lens:
            self._lens[kind] = (self._layer_ranks(kind), self._layer_ranks(kind, clean=True))
        (rt, rp), (rtc, _) = self._lens[kind]
        rows = []
        for l in range(LAYERS):
            for g in GROUPS:
                m = self.group == g
                rows.append(dict(layer=l + 1, group=g, images=int(m.sum()), top1_pct=100 * (rt[m, l] == 1).mean(),
                                 median_true_rank=float(np.median(rt[m, l])),
                                 median_final_pred_rank=float(np.median(rp[m, l])),
                                 clean_partner_top1_pct=100 * (rtc[self.pair[m], l] == 1).mean(),
                                 clean_partner_median_true_rank=float(np.median(rtc[self.pair[m], l]))))
            rows.append(dict(layer=l + 1, group='clean val (all 50,000)', images=len(self.yc),
                             top1_pct=100 * (rtc[:, l] == 1).mean(), median_true_rank=float(np.median(rtc[:, l]))))
        return pd.DataFrame(rows)

    def best_layer_rank(self, kind='cls'):
        """Per group: median over images of min_l rank_l / rank_12 (how much the best layer per image improves)."""
        (rt, _), _ = self._lens[kind]
        return pd.DataFrame([dict(group=g, median_rank_12=float(np.median(rt[self.group == g, -1])),
                                  median_best_layer_rank=float(np.median(rt[self.group == g].min(1))))
                             for g in GROUPS])

    # ------------------------------------------------------------------ M2
    def divergence(self, kind='cls'):
        F = self.A[kind]
        u = np.unique(self.pair)
        Fc = dict(zip(u, np.asarray(self.C[kind][u], dtype=np.float32)))  # the 5,000 clean partners only
        cos = np.zeros((len(self.y), LAYERS), np.float32)
        for i in range(0, len(self.y), 25000):
            a = np.asarray(F[i:i + 25000], dtype=np.float32)
            b = np.stack([Fc[j] for j in self.pair[i:i + 25000]])
            cos[i:i + 25000] = (a * b).sum(-1)
        # centred: subtract each layer's mean clean-partner feature first (early-layer read-outs share a large common
        # direction, which pushes the raw cosine of any two images towards 1)
        mu = np.stack(list(Fc.values())).mean(0)  # (12, 512)
        cc = np.zeros_like(cos)
        for i in range(0, len(self.y), 25000):
            a = np.asarray(F[i:i + 25000], dtype=np.float32) - mu
            b = np.stack([Fc[j] for j in self.pair[i:i + 25000]]) - mu
            cc[i:i + 25000] = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        self._cos, self._ccos = cos, cc
        return pd.DataFrame([dict(layer=l + 1, group=g, median_cos=float(np.median(cos[self.group == g, l])),
                                  median_centred_cos=float(np.median(cc[self.group == g, l])))
                             for l in range(LAYERS) for g in GROUPS])

    # ------------------------------------------------------------------ M3
    @staticmethod
    def _knn(X, k=10, chunk=4096, photo=None):
        """Indices of the k nearest rows by cosine, excluding the row itself and, if photo is given, every row made
        from the same underlying photo (ImageNet-C holds each val image once per corruption)."""
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=DEV)
        X = X / X.norm(dim=1, keepdim=True)
        ph = torch.as_tensor(photo, device=DEV) if photo is not None else None
        out = []
        for i in range(0, len(X), chunk):
            s = X[i:i + chunk] @ X.T
            s[torch.arange(s.shape[0]), torch.arange(i, i + s.shape[0])] = -2  # exclude self
            if ph is not None:
                s[ph[i:i + chunk, None] == ph[None, :]] = -2  # exclude the same photo under other corruptions
            out.append(s.topk(k, dim=1).indices.cpu())
        return torch.cat(out).numpy()

    def key_quality(self, kind='cls', k=10):
        rows, self._knn_same = [], {}
        dom = pd.factorize(self.domain)[0]
        for l in range(LAYERS):
            nn = self._knn(self.A[kind][:, l], k, photo=self.pair)
            same = (self.y[nn] == self.y[:, None]).mean(1)
            self._knn_same[l] = same
            leak = self._knn(self.A[kind][:, l], k)
            nnc = self._knn(self.C[kind][:, l], k)
            row = dict(layer=l + 1, same_class_pct=100 * same.mean(),
                       same_corruption_pct=100 * (dom[nn] == dom[:, None]).mean(),
                       clean_same_class_pct=100 * (self.yc[nnc] == self.yc[:, None]).mean(),
                       same_class_incl_same_photo_pct=100 * (self.y[leak] == self.y[:, None]).mean(),
                       same_photo_neighbours_pct=100 * (self.pair[leak] == self.pair[:, None]).mean())
            for g in GROUPS:
                row[f'same_class_{g}_pct'] = 100 * same[self.group == g].mean()
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ M4 (uses clean labels)
    def _fit_probe(self, X, y, epochs=300, wd=1e-4, lr=1e-2):
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=DEV)
        y = torch.as_tensor(y, device=DEV)
        lin = torch.nn.Linear(X.shape[1], len(self.W)).to(DEV)
        opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
        g = torch.Generator(device='cpu').manual_seed(0)
        for _ in range(epochs):
            perm = torch.randperm(len(X), generator=g).to(DEV)
            for j in range(0, len(X), 4096):
                b = perm[j:j + 4096]
                loss = torch.nn.functional.cross_entropy(lin(X[b] * 10), y[b])
                opt.zero_grad(), loss.backward(), opt.step()
        return lin

    def probes(self, kind='cls', layers=range(LAYERS)):
        tr = self.held_out_clean
        rows = []
        for l in layers:
            lin = self._fit_probe(self.C[kind][tr, l], self.yc[tr])
            with torch.no_grad():
                p = torch.cat([lin(torch.as_tensor(np.asarray(self.A[kind][i:i + 25000, l], dtype=np.float32),
                                                   device=DEV) * 10).argmax(1).cpu()
                               for i in range(0, len(self.y), 25000)]).numpy()
                pc = lin(torch.as_tensor(np.asarray(self.C[kind][~tr, l], dtype=np.float32), device=DEV) * 10
                         ).argmax(1).cpu().numpy()
            row = dict(layer=l + 1, clean_pairs_top1_pct=100 * (pc == self.yc[~tr]).mean())
            for g in GROUPS:
                m = self.group == g
                row[f'{g}_top1_pct'] = 100 * (p[m] == self.y[m]).mean()
            row['all_corrupted_top1_pct'] = 100 * (p == self.y).mean()
            rows.append(row)
            if l == LAYERS - 1:
                self.probe12_pred = p
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ M5
    @staticmethod
    def top_share(R, frac=0.10):
        R = np.clip(np.asarray(R, dtype=np.float32), 0, None)
        k = int(round(R.shape[1] * frac))
        return np.sort(R, axis=1)[:, -k:].sum(1) / np.maximum(R.sum(1), 1e-12)

    @staticmethod
    def overlap(R, Rref, frac=0.20):
        """Share of R's mass inside Rref's top-frac patches (uniform R gives frac)."""
        R = np.clip(np.asarray(R, dtype=np.float32), 0, None)
        k = int(round(Rref.shape[1] * frac))
        top = np.argsort(-np.asarray(Rref), axis=1)[:, :k]
        return np.take_along_axis(R, top, 1).sum(1) / np.maximum(R.sum(1), 1e-12)

    def heatmaps(self):
        rp, rt = self.A['rel_pred'], self.A['rel_true']
        clean_true = np.asarray(self.C['rel_true'])[self.pair]
        conc_pred, conc_true = self.top_share(rp), self.top_share(rt)
        ov_pred, ov_true = self.overlap(rp, clean_true), self.overlap(rt, clean_true)
        self._maps = dict(conc_pred=conc_pred, conc_true=conc_true, ov_pred=ov_pred, ov_true=ov_true)
        rows = []
        for d in self.domains + [None]:
            for g in GROUPS:
                m = (self.group == g) & ((self.domain == d) if d else True)
                rows.append(dict(domain=d or 'all', group=g, images=int(m.sum()),
                                 conc_pred_map=float(np.median(conc_pred[m])), conc_true_map=float(np.median(conc_true[m])),
                                 overlap_pred_map_with_clean_object=float(np.median(ov_pred[m])),
                                 overlap_true_map_with_clean_object=float(np.median(ov_true[m]))))
        clean_conc = self.top_share(np.asarray(self.C['rel_true'])[np.unique(self.pair)])
        rows.append(dict(domain='clean pairs', group='all', images=len(clean_conc), conc_true_map=float(np.median(clean_conc))))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ M6 (label-free)
    def patch_drop(self):
        rows = []
        pr, pn = self.predict(self.A['drop_rel']), self.predict(self.A['drop_rand'])
        self.pred_drop_rel, self.pred_drop_rand = pr, pn
        for d in self.domains + [None]:
            m = (self.domain == d) if d else np.ones(len(self.y), bool)
            zs = self.pred[m] == self.y[m]
            row = dict(domain=d or 'all (pooled)', images=int(m.sum()), zs_correct=int(zs.sum()))
            for name, p in (('relevance', pr), ('random', pn)):
                ok = p[m] == self.y[m]
                row[f'{name}_fixed'], row[f'{name}_broken'] = int((~zs & ok).sum()), int((zs & ~ok).sum())
                row[f'{name}_gain_pts'] = 100 * (ok.sum() - zs.sum()) / m.sum()
            row['relevance_minus_random_pts'] = row['relevance_gain_pts'] - row['random_gain_pts']
            rows.append(row)
        cr, cn = self.predict(self.C['drop_rel']), self.predict(self.C['drop_rand'])
        zc = self.pred_clean == self.yc
        rows.append(dict(domain='clean val', images=len(self.yc), zs_correct=int(zc.sum()),
                         relevance_fixed=int((~zc & (cr == self.yc)).sum()), relevance_broken=int((zc & (cr != self.yc)).sum()),
                         relevance_gain_pts=100 * ((cr == self.yc).mean() - zc.mean()),
                         random_fixed=int((~zc & (cn == self.yc)).sum()), random_broken=int((zc & (cn != self.yc)).sum()),
                         random_gain_pts=100 * ((cn == self.yc).mean() - zc.mean())))
        rows[-1]['relevance_minus_random_pts'] = rows[-1]['relevance_gain_pts'] - rows[-1]['random_gain_pts']
        return pd.DataFrame(rows)

    def sink_after_drop(self):
        """For sink errors: where the dropped prediction goes (true class / still a hub / unchanged), relevance vs random."""
        rows = []
        for d in self.domains:
            m = (self.domain == d) & (self.group == 'sink')
            row = dict(domain=d, sink=int(m.sum()))
            for name, p in (('relevance', self.pred_drop_rel[m]), ('random', self.pred_drop_rand[m])):
                row[f'{name}_to_true'] = int((p == self.y[m]).sum())
                row[f'{name}_still_in_hubs'] = int(np.isin(p, self.hubs[d]).sum())
                row[f'{name}_same_pred'] = int((p == self.pred[m]).sum())
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ what kind of images
    def sink_sources(self, d, k=3):
        """For each of the corruption's 3 top hubs: absorbed sink errors, source classes, clean partner right?"""
        rows = []
        for c in self.hubs[d][:k]:
            m = (self.domain == d) & (self.group == 'sink') & (self.pred == c)
            cls, cnt = np.unique(self.y[m], return_counts=True)
            o = np.argsort(-cnt)[:4]
            cr = self.pred_clean[self.pair[m]] == self.y[m]
            rows.append(dict(corruption=d, hub=self.names[c], sink_errors=int(m.sum()), source_classes=len(cls),
                             clean_partner_correct=f'{cr.sum():,} of {m.sum():,} ({cr.mean():.0%})',
                             largest_sources=', '.join(f'{self.names[cls[i]]} ({cnt[i]})' for i in o)))
        return pd.DataFrame(rows)


class ImageStats:
    """Low-level statistics of the 5,000 clean partner images (224 x 224 centre crop, as CLIP sees them)."""

    def __init__(self, clean_paths):
        self.paths = clean_paths

    @staticmethod
    def stats(path):
        from PIL import Image
        im = Image.open(path).convert('RGB')
        w, h = im.size
        s = 224 / min(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        w, h = im.size
        im = np.asarray(im.crop(((w - 224) // 2, (h - 224) // 2, (w - 224) // 2 + 224, (h - 224) // 2 + 224)),
                        dtype=np.float32) / 255
        lum = im @ np.array([0.299, 0.587, 0.114], np.float32)
        rg, yb = im[..., 0] - im[..., 1], 0.5 * (im[..., 0] + im[..., 1]) - im[..., 2]
        lap = lum[1:-1, 1:-1] * 4 - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:]
        return dict(luminance=lum.mean(), rms_contrast=lum.std(),
                    colourfulness=np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()),
                    high_freq=lap.var())

    def table(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as ex:
            return pd.DataFrame(list(ex.map(self.stats, self.paths)))


def auroc(score, positive):
    """P(score of a positive > score of a negative), ties counted half (Mann-Whitney)."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return (r[positive].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def image_stats_by_group(anatomy, stats):
    """Per corruption: clean-partner stat medians for sink / other errors, and AUROC of each stat for sink vs other."""
    s = stats.set_index('clean_idx').loc[anatomy.pair]
    cols = [c for c in stats.columns if c != 'clean_idx']
    rows = []
    for d in anatomy.domains:
        m = anatomy.domain == d
        sink, other = m & (anatomy.group == 'sink'), m & (anatomy.group == 'other')
        both = sink | other
        row = dict(domain=d, sink=int(sink.sum()), other=int(other.sum()))
        for c in cols:
            v = s[c].values
            row[f'{c}_sink'], row[f'{c}_other'] = float(np.median(v[sink])), float(np.median(v[other]))
            row[f'{c}_auroc'] = auroc(v[both], sink[both])
        rows.append(row)
    return pd.DataFrame(rows)


def _row_corr(x, y):
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))


def map_specificity(a, seed=0):
    """Is the relevance map class-specific? Median Pearson correlation between maps (196 patches) for:
    predicted vs true class of the same wrong image; the true-class map vs the clean partner's true-class map; and
    random image pairs (chance)."""
    P, T, C = np.asarray(a.A['rel_pred']), np.asarray(a.A['rel_true']), np.asarray(a.C['rel_true'])
    rng = np.random.default_rng(seed)
    c = _row_corr(P, T)
    rows = [dict(pair=f'same image, predicted vs true class ({g} errors)', images=int((a.group == g).sum()),
                 median_corr=float(np.median(c[a.group == g]))) for g in ('sink', 'other')]
    rows.append(dict(pair='corrupted true-class map vs its clean partner\'s', images=len(T),
                     median_corr=float(np.median(_row_corr(T, C[a.pair])))))
    rows.append(dict(pair='two random corrupted images (chance)', images=len(P),
                     median_corr=float(np.median(_row_corr(P, P[rng.permutation(len(P))])))))
    return pd.DataFrame(rows)


def corruption_alignment_screen(a, layers=(1, 2, 3, 6, 9, 11, 12)):
    """POST-HOC, label-free signal: t_i = cos(u_i^(l), mean of u^(l) over image i's corruption). Does it flag zero-shot
    errors (AUROC per corruption, averaged), also within deciles of zero-shot confidence (= beyond what Ramen's
    confidence already gives)? Labels are used only to score the signal; the corruption id is given (oracle domain)."""
    S = a.scores(a.A['cls'][:, -1])
    conf = torch.softmax(S, 1).max(1).values.cpu().numpy()
    wrong = a.pred != a.y
    q = pd.qcut(conf, 10, labels=False)
    sk = np.isin(a.group, ['sink', 'correct'])
    per_dom = lambda s, pos, base: np.mean([auroc(s[base & (a.domain == d)], pos[base & (a.domain == d)]) for d in a.domains])
    every = np.ones(len(wrong), bool)
    rows = [dict(signal='zero-shot confidence (low = flagged)', auroc_wrong=per_dom(-conf, wrong, every),
                 auroc_wrong_within_conf_decile=0.5, auroc_sink_vs_correct=per_dom(-conf, a.group == 'sink', sk))]
    for l in layers:
        F = np.asarray(a.A['cls'][:, l - 1], dtype=np.float32)
        t = np.zeros(len(F), np.float32)
        for d in a.domains:
            m = a.domain == d
            mu = F[m].mean(0)
            t[m] = F[m] @ mu / np.linalg.norm(mu)
        within = np.nanmean([auroc(t[(q == k) & (a.domain == d)], wrong[(q == k) & (a.domain == d)])
                             for k in range(10) for d in a.domains if 0 < wrong[(q == k) & (a.domain == d)].mean() < 1])
        rows.append(dict(signal=f'cos to corruption mean, layer {l}', auroc_wrong=per_dom(t, wrong, every),
                         auroc_wrong_within_conf_decile=within, auroc_sink_vs_correct=per_dom(t, a.group == 'sink', sk)))
    return pd.DataFrame(rows)


def artifact_screen(a, layers=(6, 8, 10, 12)):
    """POST-HOC: do the high-norm artifact tokens (artifact_tokens.py, 2,000-image sample) flag zero-shot errors?
    Per layer: mean outlier count per group, AUROC of the count for wrong vs right and sink vs correct, and its
    correlation with zero-shot confidence."""
    z = np.load(os.path.join(OUT, 'artifact_counts_inc.npz'))
    i = z['idx']
    conf = torch.softmax(a.scores(a.A['cls'][:, -1][i]), 1).max(1).values.cpu().numpy()
    g, wrong = a.group[i], (a.pred != a.y)[i]
    sk = np.isin(g, ['sink', 'correct'])
    rows = []
    for l in layers:
        n = z['outliers'][:, l - 1]
        row = dict(layer=l, **{f'mean_outliers_{k}': float(n[g == k].mean()) for k in GROUPS})
        row.update(auroc_wrong=auroc(n, wrong), auroc_sink_vs_correct=auroc(n[sk], (g == 'sink')[sk]),
                   corr_with_confidence=float(np.corrcoef(n, conf)[0, 1]))
        rows.append(row)
    rows.append(dict(layer='zero-shot confidence', auroc_wrong=auroc(-conf, wrong)))
    return pd.DataFrame(rows)


class RamenMaps:
    """Ramen's fixed / broken / unchanged images (ramen_capture.py + ramen_maps.py): how its per-image encoder update
    changes the relevance map. Maps: m0 = zero-shot encoder, m1 = Ramen's adapted encoder; _zs / _r = for the
    zero-shot class / Ramen's class."""

    CATS = ['fixed', 'broken', 'unchanged']

    def __init__(self, anatomy):
        self.a = anatomy
        z = np.load(os.path.join(OUT, 'ramen_maps.npz'))
        self.z = {k: z[k] for k in z.files}
        self.pos, self.cat = self.z['position'], self.z['category']
        from ramen_capture import RAMEN
        self.pred_ramen_all = pd.read_pickle(RAMEN).pred.values

    def counts(self):
        """Over the whole stream (75,000): fixed / broken per corruption, and how many fixed images were sink errors."""
        a, pr = self.a, self.pred_ramen_all
        from pairs import NOADAPT
        zs, ok = pd.read_pickle(NOADAPT).pred.values == a.y, pr == a.y   # cached runs on both sides (as ramen_capture)
        rows = []
        for d in a.domains + [None]:
            m = (a.domain == d) if d else np.ones(len(a.y), bool)
            fixed, broken = m & ~zs & ok, m & zs & ~ok
            rows.append(dict(domain=d or 'all', images=int(m.sum()), zero_shot_correct=int((m & zs).sum()),
                             ramen_correct=int((m & ok).sum()), fixed=int(fixed.sum()), broken=int(broken.sum()),
                             fixed_that_were_sink_errors=int((fixed & (a.group == 'sink')).sum()),
                             sink_errors=int((m & (a.group == 'sink')).sum())))
        t = pd.DataFrame(rows)
        t['net_gain_pts'] = 100 * (t.fixed - t.broken) / t.images
        return t

    @staticmethod
    def _norm(m):
        m = np.clip(m, 0, None)
        return m / np.maximum(m.sum(1, keepdims=True), 1e-12)

    def change(self):
        """Per category, medians: how much the map changes, split into the encoder update and the class change."""
        z, a = self.z, self.a
        clean_true = np.asarray(a.C['rel_true'])[a.pair[self.pos]]
        p0, p1 = self._norm(z['m0_zs']), self._norm(z['m1_r'])
        stats = dict(
            corr_total=_row_corr(z['m0_zs'], z['m1_r']),
            corr_encoder_only=_row_corr(z['m0_zs'], z['m1_zs']),
            corr_class_only=_row_corr(z['m0_zs'], z['m0_r']),
            mass_moved=0.5 * np.abs(p1 - p0).sum(1),
            feature_cos=z['cos_feature_change'],
            overlap_zero_shot=Anatomy.overlap(z['m0_zs'], clean_true),
            overlap_ramen=Anatomy.overlap(z['m1_r'], clean_true))
        self.stats = stats
        rows = []
        for c in self.CATS:
            m = self.cat == c
            rows.append(dict(category=c, images=int(m.sum()), **{k: float(np.median(v[m])) for k, v in stats.items()}))
        return pd.DataFrame(rows)

    def pick(self, category, n, n_sink=0, seed=0):
        """Row indices into the captured set: n images of a category, n_sink of them zero-shot sink errors and the rest
        not, from distinct corruptions where possible (random, fixed seed)."""
        rng = np.random.default_rng(seed)
        g, dom = self.a.group[self.pos], self.a.domain[self.pos]
        out = []
        for want_sink, k in ((True, n_sink), (False, n - n_sink)):
            cand = rng.permutation(np.flatnonzero((self.cat == category) & ((g == 'sink') == want_sink)))
            sel, seen = [], {dom[i] for i in out}
            for i in cand:
                if len(sel) < k and dom[i] not in seen:
                    sel.append(int(i)), seen.add(dom[i])
            sel += [int(i) for i in cand if int(i) not in sel][:k - len(sel)]
            out += sel
        return out


def class_similarity(rm, seed=0):
    """Over the whole stream: text-head cosine between the classes involved when Ramen changes a prediction.
    broken: true class vs Ramen's class; fixed: zero-shot class vs true class; changed-but-still-wrong: zero-shot vs
    Ramen class; random class pairs as reference."""
    from pairs import NOADAPT
    a = rm.a
    pz, pr, y = pd.read_pickle(NOADAPT).pred.values, rm.pred_ramen_all, a.y
    S = a.W @ a.W.T
    fixed, broken = (pz != y) & (pr == y), (pz == y) & (pr != y)
    moved = (pz != y) & (pr != y) & (pr != pz)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(S), 100000), rng.integers(0, len(S), 100000)
    rows = [dict(change='broken: true class -> Ramen class', images=int(broken.sum()), median_text_cos=float(np.median(S[y[broken], pr[broken]]))),
            dict(change='fixed: zero-shot class -> true class', images=int(fixed.sum()), median_text_cos=float(np.median(S[pz[fixed], y[fixed]]))),
            dict(change='wrong -> other wrong: zero-shot -> Ramen class', images=int(moved.sum()), median_text_cos=float(np.median(S[pz[moved], pr[moved]]))),
            dict(change='zero-shot errors: zero-shot class vs true class', images=int((pz != y).sum()), median_text_cos=float(np.median(S[pz[pz != y], y[pz != y]]))),
            dict(change='random class pairs', images=len(i), median_text_cos=float(np.median(S[i[i != j], j[i != j]])))]
    return pd.DataFrame(rows)
