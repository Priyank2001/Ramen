"""
RamenPurity: Ramen (via RamenActive, active_set 'all', which is Ramen exactly) plus a per-query log of how PURE the
active set (the entries retrieved for that query's update) is, measured with TRUE LABELS.

DESCRIPTION ONLY: the true labels are read after retrieval, for the log; they never reach the memory, the weights,
the update or the prediction. Predictions are identical to Ramen (checked by `run_purity.py smoke`).

For query i (true label y_i, zero-shot class zs_i, stream position s_i) and every retrieved entry j (true label y_j,
filed under its zero-shot class zs_j, weight w_ij = exp(-H_j) exp(-beta d_ij), the same weight Ramen uses), logged:

  n_active        |A_i|, entries in the active set (one per non-empty queue on ImageNet-C: k = 1)
  self_w          weight share of the query's own entry (j = i)
  n_match/w_match entries with y_j == y_i ("same class as the query"), count and weight share   (own entry included)
  n_match_ns/...  the same without the own entry (weight share renormalised over the other entries)
  n_clean/w_clean entries with zs_j == y_j ("correctly filed": the entry's own label is right)  (own entry included)
  n_clean_ns/...  the same without the own entry
  n_match_clean_ns/w_match_clean_ns  both: y_j == y_i and zs_j == y_j, own entry excluded (= entries filed under y_i
                  that really are y_i; with the composition split, weight = own | same-label | other clean | misfiled)
  trueq_n/trueq_match  entries retrieved from the queue of the query's true class y_i, and how many have y_j == y_i
  predq_id/predq_match the top-weighted entry retrieved from the queue of Ramen's FINAL prediction, and y_j == y_i
  match_ids       stream positions of the top-4 weighted non-self entries with y_j == y_i (-1 = none), for pictures

Usage:
    exp = make_local_experiment('ImageNetC5K', seed=0).load()
    exp.run('RamenPurity', name='purity_ramen')
    exp.method_stats['purity_ramen']['purity']   # list of per-batch dicts of the arrays above
"""
import numpy as np
import torch

from methods.RamenActive import RamenActive  # src/ is on the path once ramen_analysis is imported

N_MATCH_IDS = 4


class RamenPurity(RamenActive):
    records_labels = True  # the harness passes labels=...; used only by the log below

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        assert self.stats['active_set'] == 'all', 'RamenPurity logs Ramen itself: keep active_set: all'
        n = sum(len(ds) for ds in datasets.datasets)
        # stream position -> true label / zero-shot class (filed queue); filled as samples arrive
        self.id_label = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.id_zs = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.stats['purity'] = []
        self._batch = None

    # ------------------------------------------------------------------ hooks into RamenActive
    def forward(self, x, labels=None):
        assert labels is not None, 'RamenPurity needs labels (ramen_analysis passes them when records_labels is set)'
        B = x.shape[0]
        ids = torch.arange(self.seen, self.seen + B, device=self.device)  # what RamenActive.forward will assign
        self.id_label[ids] = labels.to(self.device)
        self._batch = {'ids': ids, 'labels': labels.to(self.device)}
        logits = super().forward(x)
        self._log_final_queue(logits.argmax(-1))
        self.stats['purity'].append({k: v.cpu().numpy() for k, v in self._batch.pop('log').items()})
        self._batch = None
        return logits

    def write(self, feats, grads, zs_logits, ids):
        super().write(feats, grads, zs_logits, ids)
        self.id_zs[ids] = zs_logits.argmax(-1)

    def log_support(self, entry_w, entry_ids, B):
        super().log_support(entry_w, entry_ids, B)  # RamenActive's top-8 support log, unchanged
        W = torch.cat(entry_w, dim=1).float()       # (B, |A|) Ramen's weights, before the 1/|C_i| average
        J = torch.cat(entry_ids, dim=1)             # (B, |A|) stream positions of the retrieved entries
        self._batch['W'], self._batch['J'] = W, J
        self._batch['log'] = self._purity(W, J)

    # ------------------------------------------------------------------ the log (labels used here only)
    @torch.no_grad()
    def _purity(self, W, J):
        q_ids, y = self._batch['ids'], self._batch['labels']
        yj, zj = self.id_label[J], self.id_zs[J]
        is_self = J == q_ids[:, None]
        match = yj == y[:, None]
        clean = zj == yj
        other = ~is_self
        tot, tot_ns = W.sum(1), (W * other).sum(1)

        def share(mask, denom):
            return (W * mask).sum(1) / denom.clamp_min(1e-12)

        in_trueq = zj == y[:, None]
        m_ns_w = torch.where(match & other, W, torch.full_like(W, -1.0))
        top_w, top = m_ns_w.topk(min(N_MATCH_IDS, W.shape[1]), dim=1)
        match_ids = torch.where(top_w > 0, J.gather(1, top), torch.full_like(top, -1))
        return {
            'n_active': torch.full_like(y, W.shape[1]).to(torch.int16),
            'self_w': share(is_self, tot),
            'n_match': match.sum(1).to(torch.int16), 'w_match': share(match, tot),
            'n_match_ns': (match & other).sum(1).to(torch.int16), 'w_match_ns': share(match & other, tot_ns),
            'n_clean': clean.sum(1).to(torch.int16), 'w_clean': share(clean, tot),
            'n_clean_ns': (clean & other).sum(1).to(torch.int16), 'w_clean_ns': share(clean & other, tot_ns),
            'n_match_clean_ns': (match & clean & other).sum(1).to(torch.int16),
            'w_match_clean_ns': share(match & clean & other, tot_ns),
            'trueq_n': in_trueq.sum(1).to(torch.int16), 'trueq_match': (in_trueq & match).sum(1).to(torch.int16),
            'match_ids': match_ids.to(torch.int32),
        }

    @torch.no_grad()
    def _log_final_queue(self, pred):
        W, J = self._batch['W'], self._batch['J']
        in_predq = self.id_zs[J] == pred[:, None]
        w = torch.where(in_predq, W, torch.full_like(W, -1.0))
        best_w, best = w.max(1)
        pid = torch.where(best_w > 0, J.gather(1, best[:, None]).squeeze(1), torch.full_like(best, -1))
        log = self._batch['log']
        log['predq_id'] = pid.to(torch.int32)
        log['predq_match'] = (pid >= 0) & (self.id_label[pid.clamp_min(0)] == self._batch['labels'])
