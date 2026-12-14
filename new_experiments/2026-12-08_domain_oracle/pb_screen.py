"""
Offline prompt-bank screen for idea 2: on the (query, Ramen-retrieved entry) pairs of a replayed memory, how well
does each score single out entries of the query's TRUE domain (oracle labels used only to score)?

    from pb_screen import PromptBankScreen
    s = PromptBankScreen('ImageNetC5K', q=0.114, device='cuda')
    table, per_domain = s.run()     # one row per score: precision@q, AUROC (same domain), AUROC (same class), counts

Scores (higher = "same domain"), per pair (i, j):
    js_<bank>_t<tau>   -D_JS(u_i || u_j),  u = softmax(z^T D_bank / tau)            idea 2
    proj_<bank>        cos(r_i, r_j),      r = z^T D_bank - stream mean of z^T D_bank   (descriptive, transductive)
    image_dist         -||z_i - z_j||      (what Ramen's beta already uses)
    random             uniform noise       (precision@q = base rate)
precision@q: per query keep the top ceil(q * n_i) of its n_i pairs; pooled share of kept pairs with s_j = s_i.
AUROC: pooled over all pairs, from 4,000-bin histograms per score (ties within a bin count one half).
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

from pb_banks import bank_embeddings
from pb_replay import MemoryReplay

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), 'results')   # read-only: cached zero-shot runs (other server)
MODEL = {'ImageNetC5K': 'clip_vitbase16', 'ImageNetVariants': 'clip_vitbase16'}
CAPACITY = {'ImageNetC5K': 75, 'ImageNetVariants': 75}      # cfg/<ds>/Ramen.yaml max_capacity
NUM_CLASSES = {'ImageNetC5K': 1000, 'ImageNetVariants': 1000}
BANKS = ['paste5', 'generic20', 'named']
TAUS = [0.0025, 0.005, 0.01, 0.02, 0.05]
KEY = 10**7
BINS = 4000
RANGE = {'js': (-math.log(2), 0.0), 'proj': (-1.0, 1.0), 'image_dist': (-2.0, 0.0), 'random': (0.0, 1.0)}


def cache_path(ds, name):
    return os.path.join(RESULTS, f'{ds}_{MODEL[ds]}_mixed_nall_bs100_s0_{name}')


class StreamFeatures:
    """Zero-shot features, predictions, labels and domains in the seed-0 stream order (from the cached Ramen run)."""

    def __init__(self, ds):
        ramen = pd.read_pickle(cache_path(ds, 'Ramen') + '.pkl').sort_values('position')
        zs = pd.read_pickle(cache_path(ds, 'NoAdapt') + '.pkl')
        row = pd.Series(np.arange(len(zs)), index=zs.domain_idx.values * KEY + zs.sample_idx.values)
        rows = row.loc[ramen.domain_idx.values * KEY + ramen.sample_idx.values].values
        self.Z = np.load(cache_path(ds, 'NoAdapt') + '_feats.npy', mmap_mode='r')[rows]
        self.pred = zs.pred.values[rows]
        self.label = ramen.label.values
        self.domain = ramen.domain_idx.values
        self.batch = ramen.batch.values
        names = dict(zip(ramen.domain_idx, ramen.domain.astype(str)))
        self.domain_names = [names[d] for d in sorted(names)]


def js_neg(u, v):
    """-JS(u || v) along the last axis (natural log)."""
    m = 0.5 * (u + v)
    kl = lambda a, b: (a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())).sum(-1)
    return -(0.5 * kl(u, m) + 0.5 * kl(v, m))


class PromptBankScreen:

    def __init__(self, ds, q, device='cuda'):
        self.ds, self.q, self.device = ds, q, device
        self.s = StreamFeatures(ds)
        Z = torch.tensor(np.asarray(self.s.Z), dtype=torch.float32, device=device)
        Z = Z / Z.norm(dim=1, keepdim=True)
        self.sig = {}   # score name -> (n, K) per-image signature
        for bank in BANKS:
            D = torch.tensor(bank_embeddings(ds, bank, MODEL[ds], self.s.domain_names), device=device)
            proj = Z @ D.T
            for tau in TAUS:
                self.sig[f'js_{bank}_t{tau:g}'] = (proj / tau).softmax(dim=1)
            r = proj - proj.mean(dim=0, keepdim=True)
            self.sig[f'proj_{bank}'] = r / r.norm(dim=1, keepdim=True)
        self.names = list(self.sig) + ['image_dist', 'random']
        self.dom = torch.tensor(self.s.domain, device=device)
        self.lab = torch.tensor(self.s.label, device=device)
        self.gen = torch.Generator(device=device).manual_seed(0)

    @staticmethod
    def kind(name):
        return name.split('_')[0] if name.startswith(('js', 'proj')) else name

    def pair_scores(self, name, b0, b1, nn):
        if name == 'image_dist':
            return -self._dmin
        if name == 'random':
            return torch.rand(nn.shape, device=self.device, generator=self.gen)
        sig = self.sig[name]
        u, v = sig[b0:b1][:, None, :], sig[nn.clamp_min(0)]
        return js_neg(u, v) if name.startswith('js') else (u * v).sum(-1)

    def run(self):
        n_dom = int(self.s.domain.max()) + 1
        acc = {k: dict(kept=torch.zeros(n_dom, device=self.device), kept_pos=torch.zeros(n_dom, device=self.device),
                       hd_pos=torch.zeros(BINS, device=self.device), hd_neg=torch.zeros(BINS, device=self.device),
                       hc_pos=torch.zeros(BINS, device=self.device), hc_neg=torch.zeros(BINS, device=self.device))
               for k in self.names}
        base = dict(pairs=torch.zeros(n_dom, device=self.device), pos=torch.zeros(n_dom, device=self.device))
        rp = MemoryReplay(self.s.Z, self.s.pred, self.s.batch, num_classes=NUM_CLASSES[self.ds],
                          capacity=CAPACITY[self.ds], device=self.device)
        for b0, b1, nn, valid, dmin in rp.batches():
            self._dmin = dmin
            qd = self.dom[b0:b1]
            pos = (self.dom[nn.clamp_min(0)] == qd[:, None]) & valid
            same_cls = (self.lab[nn.clamp_min(0)] == self.lab[b0:b1][:, None]) & valid
            n_i = valid.sum(1)
            n_keep = torch.ceil(self.q * n_i.float()).long().clamp_min((n_i > 0).long())
            base['pairs'].index_add_(0, qd, n_i.float())
            base['pos'].index_add_(0, qd, pos.sum(1).float())
            for name in self.names:
                sc = self.pair_scores(name, b0, b1, nn).float()
                lo, hi = RANGE[self.kind(name)]
                rank = sc.masked_fill(~valid, -float('inf')).argsort(dim=1, descending=True).argsort(dim=1)
                keep = (rank < n_keep[:, None]) & valid
                a = acc[name]
                a['kept'].index_add_(0, qd, keep.sum(1).float())
                a['kept_pos'].index_add_(0, qd, (keep & pos).sum(1).float())
                for h, m in (('hd_pos', pos), ('hd_neg', valid & ~pos), ('hc_pos', same_cls), ('hc_neg', valid & ~same_cls)):
                    a[h] += torch.histc(sc[m].clamp(lo, hi), bins=BINS, min=lo, max=hi)
        return self._tables(acc, base)

    @staticmethod
    def _auroc(hp, hn):
        hp, hn = hp.double().cpu().numpy(), hn.double().cpu().numpy()
        if hp.sum() == 0 or hn.sum() == 0:
            return float('nan')
        below = np.cumsum(hn) - hn                     # negatives in lower bins
        return float((hp * (below + 0.5 * hn)).sum() / (hp.sum() * hn.sum()))

    def _tables(self, acc, base):
        rows, per = [], []
        for name in self.names:
            a = acc[name]
            bank = name.split('_')[1] if name.startswith(('js', 'proj')) else ''
            tau = float(name.split('_t')[-1]) if name.startswith('js') else np.nan
            rows.append({'score': name, 'kind': self.kind(name), 'bank': bank, 'tau': tau,
                         'precision_at_q': float(a['kept_pos'].sum() / a['kept'].sum()),
                         'kept_pairs': int(a['kept'].sum()), 'kept_same_domain': int(a['kept_pos'].sum()),
                         'auroc_same_domain': self._auroc(a['hd_pos'], a['hd_neg']),
                         'auroc_same_class': self._auroc(a['hc_pos'], a['hc_neg'])})
            for d in range(len(a['kept'])):
                per.append({'score': name, 'domain': self.s.domain_names[d],
                            'precision_at_q': float(a['kept_pos'][d] / a['kept'][d].clamp_min(1))})
        t = pd.DataFrame(rows)
        t.attrs['base_rate'] = float(base['pos'].sum() / base['pairs'].sum())
        t['pairs'] = int(base['pairs'].sum())
        t['pairs_same_domain'] = int(base['pos'].sum())
        t['q'] = self.q
        return t, pd.DataFrame(per)
