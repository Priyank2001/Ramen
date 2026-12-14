"""
RamenClassMeanSweep: single-pass evaluation of class-mean active-set weighting and entry-purity rules.

    from cm_methods import RamenClassMeanSweep
    method = RamenClassMeanSweep(clip, datasets, args)   # args.config = Ramen.yaml + {'arms': ARMS}
    logits = method(x, labels=y)                         # returns Ramen's exact unmodified logits
    method.save_log(prefix)                              # writes <prefix>_cm.npz

How it works without copying Ramen.forward:
- Replaces Ramen.cache with MeanCache(PriorityCache), which has identical add()/query() behavior and
  also maintains an O(1) confidence-weighted visual class mean sum_m exp(-H_m) z_m per queue, plus
  stashes the retrieved indices/distances/entropies from Ramen.forward's query() loop.
- Wraps model.classify (to capture feats and zs_logits) and model.step_and_zero_grad (to evaluate every
  arm from theta_0 in one pass, log ORACLE cos with g_ce, then restore g_hat and execute Ramen's step).

ORACLE TERMS:
- `labels` are passed via records_labels = True.
- True labels are used ONLY for:
  1. Logging ORACLE gradient alignment cos(g_hat_arm, g_ce) and true-class queue weight w_{i, y_i}.
  2. The two explicitly named ORACLE arms (`oracle_cm_true`, `oracle_true_q`), which are upper bounds,
     never label-free methods.
"""
import numpy as np
import torch
import torch.nn.functional as F

from methods.Ramen import PriorityCache, Ramen  # src/ is on sys.path once ramen_analysis is imported
from models.ModelForBySampleTTA import BySampleBatchNorm, BySampleLayerNorm


def _cos(a, b):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-30)


# ---------------------------------------------------------------------------- cache with O(1) class mean
class WriteTracker:
    """Shared by all queues: maps each MeanCache.add() call to its batch sample.

    Ramen.forward calls cache[c].add() once per sample b = 0..B-1, in order, right after model.classify().
    begin_batch() is called from the classify hook; each add() consumes the next b. Labels are ORACLE metadata
    (logging only; they never change what is written or retrieved).
    """

    def __init__(self):
        self.feats = self.labels = None
        self.base_pos = 0
        self.batch_idx = -1
        self.b = 0

    def begin_batch(self, feats, labels, base_pos):
        self.feats, self.labels, self.base_pos = feats, labels, int(base_pos)
        self.batch_idx += 1
        self.b = 0

    def next(self):
        b = self.b
        self.b += 1
        return b

    def reset(self):
        self.__init__()


class MeanCache(PriorityCache):
    """PriorityCache with identical add/query semantics plus O(1) running statistics per queue:
    confidence-weighted visual class mean sum_m exp(-H_m) z_m, plain mean of stored gradient values, and per-slot
    metadata (stream position, write batch, ORACLE true label) for the per-entry log."""

    def __init__(self, *args, tracker=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tracker = tracker
        self.mean_sum = torch.zeros(self.key_dim, device=self.device, dtype=torch.float32)
        self.weight_sum = 0.0
        self.value_sum = torch.zeros(self.value_dim, device=self.device, dtype=torch.float32)
        self.slot_pos = torch.full((self.max_capacity,), -1, device=self.device, dtype=torch.long)
        self.slot_batch = torch.full((self.max_capacity,), -1, device=self.device, dtype=torch.long)
        self.slot_label = torch.full((self.max_capacity,), -1, device=self.device, dtype=torch.long)  # ORACLE
        self.last_idx = None
        self.last_dist = None
        self.last_ent = None

    def add(self, keys, values, entropies, priorities):
        keys = keys.detach().to(device=self.device, dtype=self.dtype)
        values = values.detach().to(device=self.device, dtype=self.dtype)
        if keys.ndim == 1:
            keys = keys.unsqueeze(0)
        if values.ndim == 1:
            values = values.unsqueeze(0)

        for i in range(keys.shape[0]):
            key, value, priority, entropy = keys[i], values[i], priorities[i], entropies[i]
            b = self.tracker.next() if self.tracker is not None else None
            w_new = float(torch.exp(-entropy.float()).item())
            if self.size < self.max_capacity:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.argmin(self.priorities).item())
                if not (priority > self.priorities[slot]):
                    continue
                # subtract evicted entry from running statistics
                w_old = float(torch.exp(-self.entropies[slot].float()).item())
                self.mean_sum.sub_(self.keys[slot].float(), alpha=w_old)
                self.weight_sum -= w_old
                self.value_sum.sub_(self.values[slot].float())

            self.keys[slot] = key
            self.values[slot] = value
            self.priorities[slot] = priority
            self.entropies[slot] = entropy
            self.mean_sum.add_(key.float(), alpha=w_new)
            self.weight_sum += w_new
            self.value_sum.add_(value.float())
            if b is not None:
                self.slot_pos[slot] = self.tracker.base_pos + b
                self.slot_batch[slot] = self.tracker.batch_idx
                self.slot_label[slot] = self.tracker.labels[b]

    def query(self, queries, topk):
        topk = min(topk, self.size)
        queries = queries.detach().to(device=self.device, dtype=self.dtype)
        dist = torch.cdist(queries, self.keys[:self.size], compute_mode='use_mm_for_euclid_dist')
        sorted_dist, indices = torch.topk(dist, k=topk, dim=1, largest=False, sorted=True)
        ent = self.entropies[indices]
        self.last_idx = indices
        self.last_dist = sorted_dist
        self.last_ent = ent
        return self.values[indices], self.priorities[indices], ent, sorted_dist

    def unit_mean(self):
        """Normalized confidence-weighted visual class mean (key_dim,) in fp32."""
        return F.normalize(self.mean_sum, dim=0, eps=1e-12)

    def value_mean(self):
        """Plain mean of the stored gradient values (value_dim,) in fp32."""
        return self.value_sum / max(self.size, 1)

    def reset(self):
        super().reset()
        self.mean_sum.zero_()
        self.weight_sum = 0.0
        self.value_sum.zero_()
        self.slot_pos.fill_(-1)
        self.slot_batch.fill_(-1)
        self.slot_label.fill_(-1)
        self.last_idx = self.last_dist = self.last_ent = None


# ---------------------------------------------------------------------------- arm strategy objects
class ArmContext:
    """Per-batch tensors (fp32 on GPU) available to queue-weight strategy objects."""

    def __init__(self, feats, zs_logits, active_classes, mu_global, mu_local, mu_true_oracle, y, gen):
        self.feats = feats                      # (B, d) unit-norm CLIP image features
        self.zs_logits = zs_logits              # (B, C) zero-shot text logits (100 * z^T W)
        self.active = active_classes            # list[int] of non-empty queue indices, len M = |C_i|
        self.mu_global = mu_global              # (M, d) unit-norm global visual class means for active queues
        self.mu_local = mu_local                # (B, M, d) unit-norm query-local class means for active queues
        self.mu_true_oracle = mu_true_oracle    # (M, d) ORACLE true-label visual class means (zeros if unseen)
        self.y = y                              # (B,) ORACLE true labels (only used by ORACLE arms)
        self.gen = gen                          # seeded torch.Generator for matched random control


def _match_scale(scores, ref_logits):
    """Match per-query std of visual class-mean scores to zero-shot text logits (removes image-vs-text scale gap)."""
    s_std = scores.std(dim=1, keepdim=True).clamp_min(1e-6)
    r_std = ref_logits.std(dim=1, keepdim=True).clamp_min(1e-6)
    return (scores - scores.mean(dim=1, keepdim=True)) * (r_std / s_std)


def _centered_logits_global(feats, mu, ref_logits):
    """Centered global visual class-mean scores, scale-matched to zero-shot text logits."""
    bar = mu.mean(dim=0, keepdim=True)                  # (1, d)
    z_c = F.normalize(feats - bar, dim=1, eps=1e-12)    # (B, d)
    m_c = F.normalize(mu - bar, dim=1, eps=1e-12)       # (M, d)
    return _match_scale(z_c @ m_c.T, ref_logits)        # (B, M)


def _centered_logits_local(feats, mu_local, ref_logits):
    """Centered query-local active-set class-mean scores, scale-matched to zero-shot text logits."""
    bar = mu_local.mean(dim=1, keepdim=True)                         # (B, 1, d)
    z_c = F.normalize(feats.unsqueeze(1) - bar, dim=2, eps=1e-12)    # (B, 1, d)
    m_c = F.normalize(mu_local - bar, dim=2, eps=1e-12)              # (B, M, d)
    return _match_scale((z_c * m_c).sum(dim=2), ref_logits)          # (B, M)


class PushArm:
    """Strategy object: returns (B, M) non-negative queue weights over active queues; optional entry purity gamma."""
    name = None
    uses_trojan = False
    is_oracle = False

    def __init__(self, **kw):
        self.kw = kw
        self.gamma = float(kw.get('gamma', 0.0))
        self.uses_trojan = self.gamma > 0.0

    @property
    def label(self):
        return self.kw.get('label', self.name)

    def queue_weights(self, ctx):
        raise NotImplementedError


class RamenArm(PushArm):
    """Baseline: equal weight 1/M over all non-empty queues."""
    name = 'ramen'

    def queue_weights(self, ctx):
        return torch.full((ctx.feats.shape[0], len(ctx.active)), 1.0 / len(ctx.active),
                          device=ctx.feats.device, dtype=torch.float32)


class ZeroShotProbArm(PushArm):
    """RamenActive prob (T=3): softmax(zs_logits / T) over active queues."""
    name = 'zs_prob'

    def queue_weights(self, ctx):
        T = float(self.kw.get('T', 3.0))
        return (ctx.zs_logits[:, ctx.active] / T).softmax(dim=1)


class GlobalClassMeanArm(PushArm):
    """Centered global visual class means (scale-matched to zs_logits): softmax(s_cm_global / T)."""
    name = 'cm_global'

    def queue_weights(self, ctx):
        T = float(self.kw.get('T', 3.0))
        ref = ctx.zs_logits[:, ctx.active]
        return (_centered_logits_global(ctx.feats, ctx.mu_global, ref) / T).softmax(dim=1)


class LocalClassMeanArm(PushArm):
    """Centered query-local visual class means (scale-matched to zs_logits): softmax(s_cm_local / T)."""
    name = 'cm_local'

    def queue_weights(self, ctx):
        T = float(self.kw.get('T', 3.0))
        ref = ctx.zs_logits[:, ctx.active]
        return (_centered_logits_local(ctx.feats, ctx.mu_local, ref) / T).softmax(dim=1)


class BlendClassMeanArm(PushArm):
    """Blend of zero-shot text logits and scale-matched centered global visual class-mean logits."""
    name = 'cm_blend'

    def queue_weights(self, ctx):
        T = float(self.kw.get('T', 3.0))
        alpha = float(self.kw.get('alpha', 0.5))
        s_zs = ctx.zs_logits[:, ctx.active]
        s_cm = _centered_logits_global(ctx.feats, ctx.mu_global, s_zs)
        return (((1.0 - alpha) * s_zs + alpha * s_cm) / T).softmax(dim=1)


class TrojanPurityArm(PushArm):
    """Equal queues, but retrieved entries are downweighted by exp(gamma * (z_j^T mu_c - 1))."""
    name = 'cm_trojan'

    def queue_weights(self, ctx):
        return torch.full((ctx.feats.shape[0], len(ctx.active)), 1.0 / len(ctx.active),
                          device=ctx.feats.device, dtype=torch.float32)


class BlendTrojanArm(BlendClassMeanArm):
    """Combined: cm_blend queue weights + trojan entry-purity weighting."""
    name = 'cm_blend_trojan'


class PermutedControlArm(PushArm):
    """MATCHED CONTROL: random per-image permutation of an arm's queue weights (same N_eff, uninformative).
    source='cm_global' (default, v1/v2 `ctrl_perm`) or 'cm_local' (`ctrl_perm_local`, seeds run)."""
    name = 'ctrl_perm'

    def queue_weights(self, ctx):
        T = float(self.kw.get('T', 3.0))
        ref = ctx.zs_logits[:, ctx.active]
        if self.kw.get('source', 'cm_global') == 'cm_local':
            w = (_centered_logits_local(ctx.feats, ctx.mu_local, ref) / T).softmax(dim=1)
        else:
            w = (_centered_logits_global(ctx.feats, ctx.mu_global, ref) / T).softmax(dim=1)
        B, M = w.shape
        # random permutation per row via argsort of uniform noise from seeded CPU generator
        noise = torch.rand((B, M), generator=ctx.gen).to(w.device)
        perm = noise.argsort(dim=1)
        return w.gather(1, perm)


class OracleTrueMeanArm(PushArm):
    """ORACLE: centered global class means computed from TRUE-LABEL-filed embeddings."""
    name = 'oracle_cm_true'
    is_oracle = True

    def queue_weights(self, ctx):
        T = float(self.kw.get('T', 3.0))
        ref = ctx.zs_logits[:, ctx.active]
        return (_centered_logits_global(ctx.feats, ctx.mu_true_oracle, ref) / T).softmax(dim=1)


class OracleTrueQueueArm(PushArm):
    """ORACLE: weight 1 on the query's true-class queue y_i (if non-empty), else uniform."""
    name = 'oracle_true_q'
    is_oracle = True

    def queue_weights(self, ctx):
        B, M = ctx.feats.shape[0], len(ctx.active)
        active_t = torch.tensor(ctx.active, device=ctx.feats.device, dtype=ctx.y.dtype)  # (M,)
        match = (ctx.y.unsqueeze(1) == active_t.unsqueeze(0)).float()                     # (B, M)
        has_match = match.sum(dim=1, keepdim=True) > 0
        unif = torch.full_like(match, 1.0 / M)
        return torch.where(has_match, match, unif)


class HardTopArm(PushArm):
    """Hard queue choice: uniform weight over the top-m active queues ranked by `source`.

    source='cm_global': centered global visual class-mean scores; source='zs': zero-shot text logits (matched control).
    Belongs to the "hard top-m active set" dead-end family (support shrinks); used here as a diagnostic of whether a
    more accurate hard queue choice moves the push vector toward g_CE.
    """
    name = 'hard_top'

    def queue_weights(self, ctx):
        m = min(int(self.kw.get('m', 1)), len(ctx.active))
        ref = ctx.zs_logits[:, ctx.active]
        src = self.kw.get('source', 'cm_global')
        if src == 'cm_global':
            score = _centered_logits_global(ctx.feats, ctx.mu_global, ref)
        elif src == 'zs':
            score = ref
        else:
            raise ValueError(f'unknown hard_top source {src!r}')
        top = score.topk(m, dim=1).indices
        return torch.zeros_like(score).scatter_(1, top, 1.0 / m)


ARM_TYPES = {
    cls.name: cls for cls in (
        RamenArm, ZeroShotProbArm, GlobalClassMeanArm, LocalClassMeanArm, BlendClassMeanArm,
        TrojanPurityArm, BlendTrojanArm, PermutedControlArm, OracleTrueMeanArm, OracleTrueQueueArm, HardTopArm,
    )
}


def build_arm(spec):
    name, kw = spec
    return ARM_TYPES[name](**kw)



# ---------------------------------------------------------------------------- per-entry helpfulness log
class EntryLogger:
    """Per-entry ORACLE helpfulness target + label-free features, and a per-query decomposition of Ramen's alignment.

    Target (ORACLE): for query i and retrieved entry j in queue c,
        proj_ij = <g_j, g_CE_i> / ||g_CE_i||,  contrib_ij = e^{-H_j} e^{-beta d_ij} proj_ij / |C_i|
    so that sum_{c, j} contrib_ij = <g_hat_i, g_CE_i> / ||g_CE_i|| (Ramen's update projected on the true-label direction).

    Usage inside RamenClassMeanSweep._arms_then_step (all tensors fp32 on GPU):
        plan = logger.plan(B, active, k, y, zs_pred)     # which (b, m, r) triples to log this batch
        for each active queue m: logger.queue(m, c, cache_c, vals, w_base, ctx...)   # accumulates
        logger.end_batch(...)
    """

    ENTRY_COLS_F = ('proj', 'cos_ce', 'g_norm', 'contrib', 'w_base', 'H_j', 'd', 'd_white', 'cos_mu', 'cm_margin',
                    'g_coh', 'q_p_c')
    ENTRY_COLS_I = ('q_row', 'c', 'rank', 'flag', 'cm_agree', 'cm_agree_ctr', 'q_rank_c', 'age', 'j_pos',
                    'j_label', 'q_label', 'is_self')
    QUERY_COLS = ('h_total', 'h_pos', 'h_neg', 'h_zs_q', 'h_true_q', 'h_self', 'h_check', 'gce_norm')

    def __init__(self, n_random, q_wrong, q_right, seed=0):
        self.n_random, self.q_wrong, self.q_right = int(n_random), int(q_wrong), int(q_right)
        self.gen = torch.Generator().manual_seed(int(seed) + 12345)
        self.rows = {k: [] for k in self.ENTRY_COLS_F + self.ENTRY_COLS_I}
        self.qlog = {k: [] for k in self.QUERY_COLS}
        self.n_rows_seen = 0

    # -- planning: which entries to log this batch
    def plan(self, B, M, k, y_pos_m, zs_pos_m, wrong):
        """Return per-queue (b, r, flag) index tensors. flag 0 = uniform random, 1 = forced zs queue, 2 = forced
        true-class queue (ORACLE selection of zs-wrong/right queries)."""
        dev = wrong.device
        n = min(self.n_random, B * M * k)
        flat = torch.randperm(B * M * k, generator=self.gen)[:n].to(dev)
        b_r, m_r, r_r = flat // (M * k), (flat // k) % M, flat % k
        parts = [(b_r, m_r, r_r, torch.zeros_like(b_r))]

        def pick(mask, q):
            idx = mask.nonzero().squeeze(1)
            return idx[torch.randperm(len(idx), generator=self.gen)[:q].to(dev)]

        forced_q = torch.cat([pick(wrong, self.q_wrong), pick(~wrong, self.q_right)])
        ranks = torch.arange(k, device=dev)
        for flag, pos in ((1, zs_pos_m), (2, y_pos_m)):
            if len(forced_q) == 0:
                continue
            m_of = pos[forced_q]                                  # (Q,) queue index or -1 if not active
            keep = m_of >= 0
            qb, qm = forced_q[keep], m_of[keep]
            bb = qb.repeat_interleave(k)
            mm = qm.repeat_interleave(k)
            rr = ranks.repeat(len(qb))
            parts.append((bb, mm, rr, torch.full_like(bb, flag)))
        b_all = torch.cat([p[0] for p in parts])
        m_all = torch.cat([p[1] for p in parts])
        r_all = torch.cat([p[2] for p in parts])
        f_all = torch.cat([p[3] for p in parts])
        order = m_all.argsort()
        b_all, m_all, r_all, f_all = b_all[order], m_all[order], r_all[order], f_all[order]
        counts = torch.bincount(m_all, minlength=M).cpu().tolist()
        offs = [0]
        for cnt in counts:
            offs.append(offs[-1] + cnt)
        self._plan = (b_all, r_all, f_all, offs)
        return self._plan

    def begin_queries(self, B, dev):
        z = lambda: torch.zeros(B, device=dev, dtype=torch.float32)  # noqa: E731
        self._q = {k: z() for k in ('h_total', 'h_pos', 'h_neg', 'h_zs_q', 'h_true_q', 'h_self')}

    # -- per queue: accumulate per-query decomposition for ALL entries, features for planned entries
    def queue(self, m, c, M, cache_c, vals, w_base, gce_unit, q_pos, y, zs_pred, feats, zs_probs, zs_rank_of,
              mu_global, mu_global_ctr, bar, inv_var, batch_idx):
        proj = torch.einsum('bkd,bd->bk', vals, gce_unit)            # (B, k)
        contrib = w_base * proj / M                                   # (B, k)
        j_pos_all = cache_c.slot_pos[cache_c.last_idx]                # (B, k)
        is_self_all = j_pos_all == q_pos.unsqueeze(1)
        q = self._q
        q['h_total'] += contrib.sum(1)
        q['h_pos'] += contrib.clamp_min(0).sum(1)
        q['h_neg'] += contrib.clamp_max(0).sum(1)
        q['h_zs_q'] += torch.where(zs_pred == c, contrib.sum(1), torch.zeros_like(q['h_zs_q']))
        q['h_true_q'] += torch.where(y == c, contrib.sum(1), torch.zeros_like(q['h_true_q']))
        q['h_self'] += (contrib * is_self_all).sum(1)

        b_all, r_all, f_all, offs = self._plan
        lo, hi = offs[m], offs[m + 1]
        if hi == lo:
            return
        b, r, flag = b_all[lo:hi], r_all[lo:hi], f_all[lo:hi]
        keep = r < vals.shape[1]                                      # queue holds fewer than topk entries
        if not bool(keep.all()):
            b, r, flag = b[keep], r[keep], flag[keep]
            if len(b) == 0:
                return
        slot = cache_c.last_idx[b, r]
        g_j = vals[b, r]                                              # (n, D)
        g_norm = g_j.norm(dim=1).clamp_min(1e-30)
        vm = cache_c.value_mean()
        z_j = cache_c.keys[slot].float()                              # (n, d)
        S = z_j @ mu_global.T                                         # (n, M)
        s_own = S[:, m]
        S_other = S.clone()
        S_other[:, m] = -float('inf')
        S_ctr = F.normalize(z_j - bar, dim=1, eps=1e-12) @ mu_global_ctr.T
        diff = feats[b] - z_j
        R = self.rows
        R['proj'].append(proj[b, r])
        R['cos_ce'].append(proj[b, r] / g_norm)
        R['g_norm'].append(g_norm)
        R['contrib'].append(contrib[b, r])
        R['w_base'].append(w_base[b, r])
        R['H_j'].append(cache_c.last_ent[b, r].float())
        R['d'].append(cache_c.last_dist[b, r].float())
        R['d_white'].append((diff.pow(2) * inv_var).sum(1).sqrt())
        R['cos_mu'].append(s_own)
        R['cm_margin'].append(s_own - S_other.max(1).values if S.shape[1] > 1 else torch.zeros_like(s_own))
        R['g_coh'].append((g_j @ vm) / (g_norm * vm.norm().clamp_min(1e-30)))
        R['q_p_c'].append(zs_probs[b, c])
        R['q_row'].append(q_pos[b])
        R['c'].append(torch.full_like(b, c))
        R['rank'].append(r)
        R['flag'].append(flag)
        R['cm_agree'].append((S.argmax(1) == m).long())
        R['cm_agree_ctr'].append((S_ctr.argmax(1) == m).long())
        R['q_rank_c'].append(zs_rank_of[b, c])
        R['age'].append(batch_idx - cache_c.slot_batch[slot])
        R['j_pos'].append(cache_c.slot_pos[slot])
        R['j_label'].append(cache_c.slot_label[slot])                 # ORACLE
        R['q_label'].append(y[b])                                     # ORACLE
        R['is_self'].append(is_self_all[b, r].long())
        self.n_rows_seen += len(b)

    def end_batch(self, g_hat_ramen, gce_unit, gce_norm):
        q = self._q
        q['h_check'] = (g_hat_ramen * gce_unit).sum(1)               # direct <g_hat, g_CE>/||g_CE|| (consistency)
        q['gce_norm'] = gce_norm
        for k in self.QUERY_COLS:
            self.qlog[k].append(q[k].cpu().numpy().astype(np.float32))
        self._flush()  # move this batch's entry rows to CPU

    def _flush(self):
        for k in self.ENTRY_COLS_F + self.ENTRY_COLS_I:
            gpu = [t for t in self.rows[k] if torch.is_tensor(t)]
            if gpu:
                cpu = [t for t in self.rows[k] if not torch.is_tensor(t)]
                arr = torch.cat(gpu).cpu().numpy()
                arr = arr.astype(np.float32) if k in self.ENTRY_COLS_F else arr.astype(np.int32)
                self.rows[k] = cpu + [arr]

    def save(self, path):
        out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in self.rows.items()}
        out.update({f'q_{k}': np.concatenate(v) for k, v in self.qlog.items()})
        np.savez(path, **out)


# ---------------------------------------------------------------------------- the method
class RamenClassMeanSweep(Ramen):
    """Ramen + single-pass evaluation of class-mean active-set arms and ORACLE gradient alignment."""
    records_labels = True  # ORACLE: used ONLY for alignment logging and the two explicit ORACLE arms

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.arms = [build_arm(s) for s in self.cfg['arms']]
        self.lr = float(self.cfg['lr'])
        self.ctrl_gen = torch.Generator().manual_seed(int(self.cfg.get('ctrl_seed', 0)))

        # Free Ramen's PriorityCache first before allocating MeanCache (avoid 2x GPU cache peak)
        self.cache = None
        torch.cuda.empty_cache()
        self.tracker = WriteTracker()
        self.cache = [
            MeanCache(max_capacity=self.cfg['max_capacity'], key_dim=self.feat_dim, value_dim=self.grad_dim,
                      device=self.device, dtype=self.dtype, priority_dtype=self.priority_dtype, tracker=self.tracker)
            for _ in range(self.num_classes)
        ]
        el = self.cfg.get('entry_log')  # None -> v1 behaviour (no per-entry log)
        self.entry_logger = (EntryLogger(el['random'], el['q_wrong'], el['q_right'], seed=self.cfg.get('ctrl_seed', 0))
                             if el else None)

        # ORACLE running class-mean tracker (true-label filed, fp32 on GPU: C x d, ~2 MB)
        self.oracle_mean_sum = torch.zeros((self.num_classes, self.feat_dim), device=self.device, dtype=torch.float32)

        self.params = [
            p for mod in self.model.model.modules() if isinstance(mod, (BySampleLayerNorm, BySampleBatchNorm))
            for p in (mod.weight_by_sample, mod.bias_by_sample)
        ]

        # Hooks into Ramen.forward (zero lines of Ramen.forward copied)
        self._classify = self.model.classify
        self.model.classify = self._classify_and_stash
        self._ramen_step = self.model.step_and_zero_grad
        self.model.step_and_zero_grad = self._arms_then_step

        self._x = self._y = self._feats = self._zs_logits = None
        self._first_classify = False
        self.log = {k: [] for k in (
            'pred', 'conf', 'cos_update_ce', 'cos_step_ce', 'true_q_w', 'zs_q_w', 'n_eff',
            'label', 'zs_pred', 'cm_global_top1', 'cm_local_top1', 'cm_blend_top1', 'oracle_cm_top1',
        )}

    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenClassMeanSweep logs ORACLE alignment: run it through the harness')
        self._x = x
        self._y = labels.to(self.device)
        self._first_classify = True
        return super().forward(x)

    def _classify_and_stash(self, feats):
        """Stash only Ramen's first (zero-shot, theta_0) classify call of each forward.

        self.model(x) also calls classify internally (ORACLE CE pass, every arm evaluation, Ramen's final prediction);
        those calls must not overwrite the stash, re-start the write tracker or feed adapted features into the ORACLE
        class means. (v1 runs lacked this guard: only the oracle_cm_true arm was affected.)
        """
        logits = self._classify(feats)
        if not self._first_classify:
            return logits
        self._first_classify = False
        self._feats = feats.detach().float()
        self._zs_logits = logits.detach().float()
        # Ramen.forward writes the batch right after classify(); counter is not yet incremented here
        self.tracker.begin_batch(self._feats, self._y, self.counter)
        # Update ORACLE true-label class means (causal: current batch included, same as Ramen's write)
        with torch.no_grad():
            ent = -(self._zs_logits.softmax(1) * self._zs_logits.log_softmax(1)).sum(1)
            w = torch.exp(-ent).unsqueeze(1)
            self.oracle_mean_sum.index_add_(0, self._y, self._feats * w)
        return logits

    def _zero(self):
        for p in self.params:
            p.grad.zero_()

    def _oracle_ce_grad(self, x, y):
        """ORACLE per-sample true-label cross-entropy gradient at theta_0."""
        self._zero()
        with torch.enable_grad():
            logits = self.model(x)
            F.cross_entropy(logits.float(), y, reduction='sum').backward()
        return self.model.get_by_sample_grad().float().clone()

    @torch.no_grad()
    def _apply_sign_step(self, g, B):
        d = self.lr * g.sign()
        idx = 0
        for p in self.params:
            n = p.shape[1]
            p[:B] = (p[:B].float() - d[:, idx:idx + n]).to(p.dtype)
            idx += n
        assert idx == d.shape[1]

    def _arms_then_step(self):
        x, y, B = self._x, self._y, self._x.shape[0]
        feats, zs_logits = self._feats, self._zs_logits
        zs_pred = zs_logits.argmax(1)

        # Save Ramen's exact aggregated gradient before oracle backward overwrites p.grad
        g_hat_ramen = self.model.get_by_sample_grad().float().clone()

        # ORACLE true-label CE gradient at theta_0 (for alignment logging only)
        g_ce = self._oracle_ce_grad(x, y)

        with torch.no_grad():
            active = [c for c in range(self.num_classes) if self.cache[c].size > 0]
            M = len(active)
            d = self.feat_dim

            # 1. Build global & local class means for all active queues
            mu_global = torch.stack([self.cache[c].unit_mean() for c in active], dim=0)  # (M, d)
            mu_true_oracle = F.normalize(self.oracle_mean_sum[active], dim=1, eps=1e-12)  # (M, d)
            mu_local = torch.empty((B, M, d), device=self.device, dtype=torch.float32)

            for m_idx, c in enumerate(active):
                cache_c = self.cache[c]
                k_keys = cache_c.keys[cache_c.last_idx].float()  # (B, k, d)
                w_base = torch.exp(-cache_c.last_ent.float()) * torch.exp(-self.beta * cache_c.last_dist.float())  # (B, k)
                mu_local[:, m_idx, :] = F.normalize((k_keys * w_base.unsqueeze(2)).sum(dim=1), dim=1, eps=1e-12)

            # Log offline class-mean classifier top-1 predictions (diagnostic: how accurate are class means alone?)
            active_t = torch.tensor(active, device=self.device, dtype=torch.long)
            s_zs_act = zs_logits[:, active]
            s_cm_glob = _centered_logits_global(feats, mu_global, s_zs_act)
            s_cm_loc = _centered_logits_local(feats, mu_local, s_zs_act)
            s_cm_blend = 0.5 * s_zs_act + 0.5 * s_cm_glob
            s_cm_oracle = _centered_logits_global(feats, mu_true_oracle, s_zs_act)

            # 1b. Per-entry log setup (ORACLE target; label-free features)
            EL = self.entry_logger
            if EL is not None:
                pos_of = torch.full((self.num_classes,), -1, device=self.device, dtype=torch.long)
                pos_of[active_t] = torch.arange(M, device=self.device)
                wrong = zs_pred != y
                k_max = max(self.cache[c].last_idx.shape[1] for c in active)
                EL.plan(B, M, k_max, pos_of[y], pos_of[zs_pred], wrong)
                EL.begin_queries(B, self.device)
                gce_norm = g_ce.norm(dim=1).clamp_min(1e-30)
                gce_unit = g_ce / gce_norm.unsqueeze(1)
                q_pos = self.tracker.base_pos + torch.arange(B, device=self.device)
                zs_probs = zs_logits.softmax(1)
                zs_rank_of = zs_logits.argsort(1, descending=True).argsort(1)   # (B, C) rank of each class
                bar = mu_global.mean(0, keepdim=True)
                mu_global_ctr = F.normalize(mu_global - bar, dim=1, eps=1e-12)
                # within-class variance per feature dim over all stored keys (residual to own queue mean)
                ss = torch.zeros(d, device=self.device, dtype=torch.float32)
                n_keys = 0
                for m_idx, c in enumerate(active):
                    kc = self.cache[c].keys[:self.cache[c].size].float()
                    ss += (kc - mu_global[m_idx]).pow(2).sum(0)
                    n_keys += kc.shape[0]
                var_w = ss / max(n_keys, 1)
                inv_var = 1.0 / (var_w + 1e-6 * var_w.mean())

            # 2. Compute queue weights (B, M) for every arm
            ctx = ArmContext(feats, zs_logits, active, mu_global, mu_local, mu_true_oracle, y, self.ctrl_gen)
            arm_W = [arm.queue_weights(ctx) for arm in self.arms]  # list of (B, M) fp32

            # 3. Single pass over active queues to accumulate g_hat_arm (B, D) for every non-ramen arm
            A = len(self.arms)
            arm_grads = [
                g_hat_ramen if arm.name == 'ramen' else torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
                for arm in self.arms
            ]
            trojan_gammas = sorted({arm.gamma for arm in self.arms if arm.uses_trojan})

            for m_idx, c in enumerate(active):
                cache_c = self.cache[c]
                idx = cache_c.last_idx
                vals = cache_c.values[idx].float()  # (B, k, D)
                w_base = torch.exp(-cache_c.last_ent.float()) * torch.exp(-self.beta * cache_c.last_dist.float())  # (B, k)
                g_c_base = (vals * w_base.unsqueeze(2)).sum(dim=1)  # (B, D)
                if EL is not None:
                    EL.queue(m_idx, c, M, cache_c, vals, w_base, gce_unit, q_pos, y, zs_pred, feats, zs_probs,
                             zs_rank_of, mu_global, mu_global_ctr, bar, inv_var, self.tracker.batch_idx)

                g_c_trojan = {}
                if trojan_gammas:
                    k_keys = cache_c.keys[idx].float()  # (B, k, d)
                    cos_mu = (k_keys * mu_global[m_idx].view(1, 1, d)).sum(dim=2)  # (B, k)
                    for gam in trojan_gammas:
                        w_t = w_base * torch.exp(gam * (cos_mu - 1.0))
                        g_c_trojan[gam] = (vals * w_t.unsqueeze(2)).sum(dim=1)

                for a_idx, arm in enumerate(self.arms):
                    if arm.name == 'ramen':
                        continue
                    wc = arm_W[a_idx][:, m_idx:m_idx + 1]  # (B, 1)
                    if wc.max().item() == 0.0:
                        continue
                    gc = g_c_trojan[arm.gamma] if arm.uses_trojan else g_c_base
                    arm_grads[a_idx].addcmul_(wc, gc)

            # 4. Evaluate each arm from theta_0 and log predictions + ORACLE gradient alignment + weight diagnostics
            preds, confs, cos_u, cos_s, true_w, zs_w, neffs = [], [], [], [], [], [], []
            y_pos = (y.unsqueeze(1) == active_t.unsqueeze(0)).float()
            zp_pos = (zs_pred.unsqueeze(1) == active_t.unsqueeze(0)).float()

            for a_idx, arm in enumerate(self.arms):
                g_a = arm_grads[a_idx]
                w_a = arm_W[a_idx]
                w_norm = w_a / w_a.sum(dim=1, keepdim=True).clamp_min(1e-30)

                self.model.reset_parameters()
                self._apply_sign_step(g_a, B)
                conf, pred = self.model(x).float().softmax(1).max(1)

                preds.append(pred.cpu().numpy().astype(np.int16))
                confs.append(conf.cpu().numpy().astype(np.float16))
                cos_u.append(_cos(g_a, g_ce).cpu().numpy().astype(np.float32))
                cos_s.append(_cos(g_a.sign(), g_ce).cpu().numpy().astype(np.float32))
                true_w.append((w_norm * y_pos).sum(dim=1).cpu().numpy().astype(np.float32))
                zs_w.append((w_norm * zp_pos).sum(dim=1).cpu().numpy().astype(np.float32))
                neffs.append((1.0 / (w_norm.pow(2).sum(dim=1).clamp_min(1e-30))).cpu().numpy().astype(np.float32))

            L = self.log
            L['pred'].append(np.stack(preds, 1))
            L['conf'].append(np.stack(confs, 1))
            L['cos_update_ce'].append(np.stack(cos_u, 1))
            L['cos_step_ce'].append(np.stack(cos_s, 1))
            L['true_q_w'].append(np.stack(true_w, 1))
            L['zs_q_w'].append(np.stack(zs_w, 1))
            L['n_eff'].append(np.stack(neffs, 1))
            L['label'].append(y.cpu().numpy().astype(np.int16))
            L['zs_pred'].append(zs_pred.cpu().numpy().astype(np.int16))
            L['cm_global_top1'].append(active_t[s_cm_glob.argmax(1)].cpu().numpy().astype(np.int16))
            L['cm_local_top1'].append(active_t[s_cm_loc.argmax(1)].cpu().numpy().astype(np.int16))
            L['cm_blend_top1'].append(active_t[s_cm_blend.argmax(1)].cpu().numpy().astype(np.int16))
            L['oracle_cm_top1'].append(active_t[s_cm_oracle.argmax(1)].cpu().numpy().astype(np.int16))

            if EL is not None:
                EL.end_batch(g_hat_ramen, gce_unit, gce_norm)

            # 5. Restore theta_0 and Ramen's exact g_hat, then let Ramen execute its own step
            self.model.reset_parameters()
            idx = 0
            for p in self.params:
                n = p.shape[1]
                p.grad[:B].copy_(g_hat_ramen[:, idx:idx + n])
                idx += n
        self._ramen_step()

    def reset(self):
        super().reset()
        self.oracle_mean_sum.zero_()
        self.tracker.reset()

    def save_log(self, prefix):
        out = {k: np.concatenate(v) for k, v in self.log.items()}
        np.savez(f'{prefix}_cm.npz', arms=np.array([a.label for a in self.arms]), grad_dim=self.grad_dim, **out)
        if self.entry_logger is not None:
            self.entry_logger.save(f'{prefix}_entries.npz')
