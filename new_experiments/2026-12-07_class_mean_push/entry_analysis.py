"""
Per-entry helpfulness screen for the v2 class-mean sweep (reads <prefix>_entries.npz + <prefix>_cm.npz).

    from cm_experiment import ClassMeanExperiment
    from entry_analysis import EntryScreen
    e = ClassMeanExperiment('ImageNetC5K', seed=0).run()
    s = EntryScreen(e)
    s.decomposition()    # where Ramen's push along g_CE comes from: zs queue / true-class queue / own entry / rest
    s.feature_screen()   # AUC of each per-entry feature for "entry pushes toward the true class" (proj > 0)
    s.forced_queues()    # zs-queue vs true-class-queue entries for the same zs-wrong queries

Definitions (ORACLE target, see cm_methods.EntryLogger):
    proj_ij    = <g_j, g_CE_i> / ||g_CE_i||        (does entry j's stored gradient push query i toward its label?)
    contrib_ij = e^{-H_j} e^{-beta d_ij} proj_ij / |C_i|   (its share of Ramen's update along g_CE)
Only uniformly sampled rows (flag 0) enter the feature screen, so AUCs are over all retrieved entries.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

# label-free features (computable at test time) and ORACLE reference features (use true labels)
LABEL_FREE = {
    'w_base': "Ramen weight e^{-H_j} e^{-beta d_ij}",
    'H_j': 'entry entropy',
    'd': 'query-entry distance ||z_i - z_j||',
    'd_white': 'within-class-whitened distance',
    'cos_mu': 'entry fit to own queue mean z_j . mu_c',
    'cm_margin': 'z_j . mu_c - max_{c\'} z_j . mu_c\'',
    'cm_agree': 'argmax_c\' z_j . mu_c\' == c',
    'cm_agree_ctr': 'centered class-mean label == c',
    'g_coh': 'cos(g_j, mean gradient of queue c)',
    'g_norm': '||g_j||',
    'q_p_c': 'query zero-shot prob of queue class p_i(c)',
    'q_rank_c': 'rank of c in query zero-shot logits',
    'age': 'batches since entry was written',
}
ORACLE = {
    'entry_correct': 'ORACLE: entry true label == queue class c',
    'same_class': 'ORACLE: entry true label == query true label',
    'is_self': 'query retrieves its own entry',
}


def auc(score, target):
    """ROC AUC of `score` for binary `target` via ranks (ties averaged). NaN if a class is empty."""
    target = np.asarray(target, bool)
    n1, n0 = target.sum(), (~target).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[target].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class EntryScreen:
    def __init__(self, experiment):
        if experiment.entries is None:
            raise ValueError('no per-entry log: run the v2 sweep (cm_push_sweep_v2)')
        self.e = experiment
        E, cm = experiment.entries, experiment.cm
        self.cm = cm
        rows = pd.DataFrame({k: E[k] for k in E if not k.startswith('q_') or k in ('q_row', 'q_p_c', 'q_rank_c',
                                                                                     'q_label')})
        q_row = rows['q_row'].to_numpy()
        assert (cm['label'][q_row] == rows['q_label'].to_numpy()).all(), 'entry rows misaligned with stream rows'
        rows['q_wrong'] = cm['zs_pred'][q_row] != cm['label'][q_row]
        rows['entry_correct'] = (rows['j_label'] == rows['c']).astype(int)
        rows['same_class'] = (rows['j_label'] == rows['q_label']).astype(int)
        rows['helps'] = rows['proj'] > 0
        self.rows = rows
        self.q = pd.DataFrame({k[2:]: E[k] for k in E if k.startswith('q_') and k[2:] in (
            'h_total', 'h_pos', 'h_neg', 'h_zs_q', 'h_true_q', 'h_self', 'h_check', 'gce_norm')})
        self.q['wrong'] = cm['zs_pred'] != cm['label']

    def consistency(self):
        """Relative error between the per-entry decomposition and the directly computed <g_hat, g_CE>/||g_CE||."""
        err = (self.q['h_total'] - self.q['h_check']).abs() / self.q['h_check'].abs().clip(lower=1e-12)
        return float(err.median()), float(err.quantile(0.99))

    def decomposition(self):
        """Mean contribution to <g_hat, g_CE>/||g_CE|| by source, for zs-wrong and zs-right queries.
        For zs-right queries the zero-shot queue is the true-class queue, so it is counted once."""
        q = self.q
        out = []
        for name, m in (('zs-wrong', q['wrong']), ('zs-right', ~q['wrong'])):
            s = q[m]
            true_extra = s['h_true_q'] if name == 'zs-wrong' else 0.0
            out.append(dict(
                queries=f'{name} ({int(m.sum()):,} of {len(q):,})',
                total=s['h_total'].mean(),
                zs_queue=s['h_zs_q'].mean(),
                true_queue=s['h_true_q'].mean(),
                own_entry=s['h_self'].mean(),
                other_queues=(s['h_total'] - s['h_zs_q'] - true_extra).mean(),
                positive=s['h_pos'].mean(),
                negative=s['h_neg'].mean(),
                frac_queries_aligned=float((s['h_total'] > 0).mean()),
            ))
        return pd.DataFrame(out).set_index('queries')

    def feature_screen(self, target='helps'):
        """AUC (and Spearman with proj) of each feature on uniformly sampled entries, split by query correctness.
        AUC > 0.5: larger feature value -> more likely the entry pushes toward the true class."""
        r = self.rows[self.rows['flag'] == 0]
        out = []
        for stratum, m in (('zs-wrong', r['q_wrong']), ('zs-right', ~r['q_wrong'])):
            s = r[m]
            base = float(s[target].mean())
            for feat, desc in list(LABEL_FREE.items()) + list(ORACLE.items()):
                x = s[feat].to_numpy().astype(float)
                ok = np.isfinite(x)
                rho = spearmanr(x[ok], s['proj'].to_numpy()[ok]).statistic if ok.sum() > 2 and np.std(x[ok]) > 0 else np.nan
                out.append(dict(stratum=stratum, feature=feat, oracle=feat in ORACLE, description=desc,
                                auc=auc(x[ok], s[target].to_numpy()[ok]), spearman_proj=rho,
                                entries=int(ok.sum()), base_rate_helps=base))
        t = pd.DataFrame(out)
        t['strength'] = (t['auc'] - 0.5).abs()
        return t.sort_values(['stratum', 'strength'], ascending=[False, False]).set_index(['stratum', 'feature'])

    def forced_queues(self):
        """For forced queries: proj of entries in the zero-shot queue (flag 1) vs the true-class queue (flag 2)."""
        r = self.rows[self.rows['flag'] > 0]
        g = r.groupby([np.where(r['q_wrong'], 'zs-wrong', 'zs-right'), r['flag'].map({1: 'zs_queue', 2: 'true_queue'})])
        return g.agg(entries=('proj', 'size'), mean_proj=('proj', 'mean'), frac_helps=('helps', 'mean'),
                     mean_contrib=('contrib', 'mean'), entry_correct=('entry_correct', 'mean'),
                     same_class=('same_class', 'mean'), own_entry=('is_self', 'mean'))
