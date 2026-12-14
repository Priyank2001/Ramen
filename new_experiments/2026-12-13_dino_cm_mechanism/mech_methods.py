"""ActiveSetProbe: why does dino_cm beat Ramen? One pass on Ramen's memory, ten arms, entry-level active-set logs.

Subclasses RamenDinoPushSweep (2026-12-11_dino_push, read-only import): same DualKeyMeanCache (Ramen's CLIP keys,
gradients, entropies, priorities + DINOv2 keys and running DINOv2 class means), same hooks (classify -> stash the
zero-shot logits; step_and_zero_grad -> evaluate the arms from theta_0, then restore Ramen's exact update and take
Ramen's step). The memory, and so every arm's input, is identical to Ramen's: writing never depends on adaptation.

Only `_arms_then_step` and `save_log` are replaced. Per image i it logs:
  * for each arm in mech_configs.ARMS: prediction, cos(g_hat, g_CE), cos(sign g_hat, g_CE), log p_true and
    log p_zs-class after the step (the true-label CE gradient g_CE at theta_0 is an ORACLE measurement);
  * for each active set in COMPOSITION_SETS: the normalised weight share of SHARE_GROUPS (true-class queue,
    zero-shot queue, own entry, same-true-label entries, ..., same photo, same domain), entry N_eff, counts;
  * for ramen and dino_cm: additive parts of cos(g_hat, g_CE) from the own entry / same-label entries /
    other entries of the zero-shot queue (the rest = everything else);
  * cos(g_hat_ramen, g_hat_dino_cm) and their sign agreement;
  * per batch: the memory's own purity (stored entries filed under their true label), identical for every arm.

TRUE LABELS (ORACLE) are used for: the logs above, and the three `oracle_*` arms, which pick queues by y_i.
No label-free arm sees them. Stream metadata (true label, domain, photo id per stream position) is injected with
`set_stream_meta` from the cached Ramen run of the same seed; each batch asserts it matches the harness labels.

    method = ActiveSetProbe(model, datasets, args)          # args.config = cfg/<dataset>/Ramen.yaml (+ ctrl_seed)
    method.set_stream_meta(label, domain_idx, sample_idx, twins=True)
    logits = method(x, labels=y)                             # = Ramen's logits
    method.save_log(prefix)                                  # -> <prefix>_mech.npz
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from mech_configs import ARM_NAMES, COMPOSITION_SETS, NEW_EXP, PARTS, SHARE_GROUPS

sys.path.insert(0, os.path.join(NEW_EXP, '2026-12-11_dino_push'))
sys.path.insert(0, os.path.join(NEW_EXP, '2026-11-18_grad_alignment'))
from dp_methods import RamenDinoPushSweep, _cos  # noqa: E402
from alignment import projection_share  # noqa: E402


class StreamMeta:
    """Per stream position: true label, domain, photo id (ORACLE metadata, used for logs and oracle arms only)."""

    def __init__(self, label, domain_idx, sample_idx, twins, device):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=device)  # noqa: E731
        self.label, self.dom, self.photo = t(label), t(domain_idx), t(sample_idx)
        self.twins = bool(twins)


class QueueWeights:
    """Per-image queue weights (B, |C|) of every arm, from dino_cm's weights and the zero-shot / true queues."""

    def __init__(self, w_cm, w_perm, zs_mask, true_mask, rand_col):
        B, n = w_cm.shape
        self.uniform = torch.full((B, n), 1.0 / n, device=w_cm.device)
        self.dino_cm, self.perm = w_cm, w_perm
        self.no_zsq = self._renorm(w_cm * ~zs_mask)
        has_true = true_mask.any(1, keepdim=True)
        self.no_true = torch.where(has_true, self._renorm(w_cm * ~true_mask), w_cm)
        t = (w_cm * true_mask).sum(1, keepdim=True)                  # dino_cm's weight on the true queue (0 if absent)
        rest = (1 - t) / max(n - 1, 1)
        self.true_flat = torch.where(has_true, torch.where(true_mask, t, rest), self.uniform)
        rand_mask = F.one_hot(rand_col, n).bool()
        self.rand_flat = torch.where(has_true, torch.where(rand_mask, t, rest), self.uniform)

    @staticmethod
    def _renorm(w):
        return w / w.sum(1, keepdim=True).clamp_min(1e-12)


class ActiveSetProbe(RamenDinoPushSweep):
    """Ramen's predictions + ten arms from theta_0 + entry-level active-set composition (ORACLE logs)."""

    records_labels = True

    def __init__(self, model, datasets, args):
        args.config = {**args.config, 'arms': [(a, {}) for a in ARM_NAMES]}
        super().__init__(model, datasets, args)
        self.rand_gen = torch.Generator(device=self.device).manual_seed(int(self.cfg.get('randq_seed', 1)))
        self.meta = None
        self._mem_logs = []

    def set_stream_meta(self, label, domain_idx, sample_idx, twins):
        self.meta = StreamMeta(label, domain_idx, sample_idx, twins, self.device)

    # ------------------------------------------------------------------ queue weights (dino_cm exactly as the sweep)
    @torch.no_grad()
    def _queue_weights(self, act_t, y, zs):
        B, n = y.shape[0], act_t.shape[0]
        means = torch.empty((n, self.dino.dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act_t.tolist()):
            means[i] = F.normalize(self.cache[c].dino_mean_sum.unsqueeze(0), dim=1).squeeze(0)
        bar = means.mean(dim=0, keepdim=True)
        u_c = F.normalize(self._u.float() - bar, dim=1)
        m_c = F.normalize(means - bar, dim=1)
        w_cm = F.softmax(self._std_match_scores(u_c @ m_c.T, self._zs_logits[:, act_t]) / 3.0, dim=1)
        # same generator call as the sweep's ctrl_perm_dino, so that column is reproduced exactly
        perm = torch.argsort(torch.rand((B, n), generator=self.ctrl_gen, device=self.device), dim=1)
        w_perm = torch.gather(w_cm, 1, perm)
        zs_mask = act_t[None] == zs[:, None]
        true_mask = act_t[None] == y[:, None]
        r = torch.rand((B, n), generator=self.rand_gen, device=self.device)
        r = r.masked_fill(zs_mask | true_mask, -1.0)
        return QueueWeights(w_cm, w_perm, zs_mask, true_mask, r.argmax(1)), zs_mask, true_mask

    # ------------------------------------------------------------------ the probe
    def _arms_then_step(self):
        x, y, B = self._x, self._y, self._x.shape[0]
        zs = self._zs_logits.argmax(1)
        g_ramen = self.model.get_by_sample_grad().clone()      # Ramen's exact update, restored at the end
        ce = self._oracle_ce_grad(x, y)                         # ORACLE, measurement only

        with torch.no_grad():
            m = self.meta
            pos = torch.arange(self._base_pos, self._base_pos + B, device=self.device)
            assert torch.equal(m.label[pos], y), 'stream metadata out of step with the harness labels'
            dom_q, photo_q = m.dom[pos], m.photo[pos]
            act = [c for c in range(self.num_classes) if self.cache[c].size > 0]
            n_act = len(act)
            act_t = torch.tensor(act, device=self.device, dtype=torch.long)
            W, zs_mask, true_mask = self._queue_weights(act_t, y, zs)
            beta_dino = 0.5 * float(self.beta)
            topk = int(self.cfg['topk'])

            zeros = lambda: torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)  # noqa: E731
            G = {a: zeros() for a in ARM_NAMES if a != 'ramen'}
            arm_w = {'dino_cm': W.dino_cm, 'cm_clipret': W.dino_cm, 'ctrl_perm': W.perm, 'cm_noself': W.dino_cm,
                     'cm_nozsq': W.no_zsq, 'oracle_cm_notrue': W.no_true, 'oracle_trueq_flat': W.true_flat,
                     'oracle_randq_flat': W.rand_flat}
            set_w = {'ramen': W.uniform, 'dino_cm': W.dino_cm, 'cm_clipret': W.dino_cm, 'dino_search': W.uniform}
            vec = lambda: torch.zeros(B, device=self.device, dtype=torch.float32)  # noqa: E731
            share = {s: {g: vec() for g in SHARE_GROUPS + ('tot', 'sumsq', 'n_same', 'n_entries')}
                     for s in COMPOSITION_SETS}
            parts = {s: torch.zeros((B, len(PARTS), self.grad_dim), device=self.device) for s in ('ramen', 'dino_cm')}
            n_stored = n_clean = 0

            for i, c in enumerate(act):
                q = self.cache[c]
                sz, tk = q.size, min(topk, q.size)
                n_stored += sz
                n_clean += int((m.label[q.slot_pos[:sz]] == c).sum())

                # CLIP retrieval: Ramen's own query of this batch
                c_idx = q.last_clip_idx
                c_w = torch.exp(-q.last_clip_ent.float()) * torch.exp(-self.beta * q.last_clip_dist.float())
                c_vals = q.values[c_idx].float()
                g_clip = (c_vals * c_w.unsqueeze(2)).sum(dim=1)

                # DINO retrieval (same ops as RamenDinoPushSweep / RamenDinoCM)
                d_mat = torch.cdist(self._u, q.dino_keys[:sz], compute_mode='use_mm_for_euclid_dist').float()
                d_sorted, d_idx = torch.topk(d_mat, k=tk, dim=1, largest=False, sorted=True)
                d_w = torch.exp(-q.entropies[d_idx].float()) * torch.exp(-beta_dino * d_sorted)
                d_vals = q.values[d_idx].float()
                g_dino = (d_vals * d_w.unsqueeze(2)).sum(dim=1)

                # DINO retrieval with the own entry hidden (as the sweep's dino_blend_noself)
                d_mat_ns = torch.where(q.slot_pos[:sz].unsqueeze(0) == pos.unsqueeze(1),
                                       torch.full_like(d_mat, float('inf')), d_mat)
                ns_sorted, ns_idx = torch.topk(d_mat_ns, k=tk, dim=1, largest=False, sorted=True)
                ns_w = (torch.exp(-q.entropies[ns_idx].float()) * torch.exp(-beta_dino * ns_sorted.clamp_max(20.0))
                        * torch.isfinite(ns_sorted).float())
                g_dino_ns = (q.values[ns_idx].float() * ns_w.unsqueeze(2)).sum(dim=1)

                col = slice(i, i + 1)
                for a, w in arm_w.items():
                    src = g_clip if a == 'cm_clipret' else (g_dino_ns if a == 'cm_noself' else g_dino)
                    G[a].addcmul_(w[:, col], src)
                G['dino_search'].add_(g_dino, alpha=1.0 / n_act)

                # Entry-level composition of four active sets
                is_trueq = (y == c).unsqueeze(1)
                is_zsq = (zs == c).unsqueeze(1)
                for s, (idx, w_in, vals) in {'ramen': (c_idx, c_w, c_vals), 'dino_cm': (d_idx, d_w, d_vals),
                                             'cm_clipret': (c_idx, c_w, None), 'dino_search': (d_idx, d_w, None)}.items():
                    om = set_w[s][:, col] * w_in                                   # (B, tk) raw entry weights
                    sp = q.slot_pos[idx]
                    lab, dm, ph = m.label[sp], m.dom[sp], m.photo[sp]
                    own = sp == pos.unsqueeze(1)
                    same = (lab == y.unsqueeze(1)) & ~own
                    zsq_other = is_zsq & ~own & (lab != y.unsqueeze(1))   # other-label entries of the zero-shot queue
                    masks = dict(trueq=is_trueq.expand_as(own), zsq=is_zsq.expand_as(own), self=own, same=same,
                                 same_misfiled=same & ~is_trueq, same_in_trueq=same & is_trueq, zsq_other=zsq_other,
                                 clean=(lab == c) & ~own,
                                 twin=(ph == photo_q.unsqueeze(1)) & (dm != dom_q.unsqueeze(1)) & ~own & m.twins,
                                 samedom=(dm == dom_q.unsqueeze(1)) & ~own)
                    acc = share[s]
                    for g, mk in masks.items():
                        acc[g] += (om * mk).sum(1)
                    acc['tot'] += om.sum(1)
                    acc['sumsq'] += (om * om).sum(1)
                    acc['n_same'] += same.sum(1).float()
                    acc['n_entries'] += float(tk)
                    if vals is not None:
                        Wp = torch.stack([om * own, om * same, om * zsq_other], dim=1)   # (B, 3, tk)
                        parts[s] += torch.bmm(Wp, vals)

            G['ramen'] = g_ramen.float()
            log = dict(label=y.cpu().numpy().astype(np.int16), zs_pred=zs.cpu().numpy().astype(np.int16),
                       n_queues=np.full(B, n_act, dtype=np.int16))
            zs_lp = F.log_softmax(self._zs_logits, dim=1)
            log['lp_true_zs'] = zs_lp.gather(1, y[:, None]).squeeze(1).cpu().numpy()
            log['lp_zsc_zs'] = zs_lp.gather(1, zs[:, None]).squeeze(1).cpu().numpy()
            # dino_cm's weight on its top queue and the true / zero-shot queue (queue level)
            log['wq_true_cm'] = (W.dino_cm * true_mask).sum(1).cpu().numpy()
            log['wq_zs_cm'] = (W.dino_cm * zs_mask).sum(1).cpu().numpy()
            log['wq_max_cm'] = W.dino_cm.max(1).values.cpu().numpy()
            log['cm_top_is_zs'] = (act_t[W.dino_cm.argmax(1)] == zs).cpu().numpy()

            n_arms = len(ARM_NAMES)
            for k in ('pred',):
                log[k] = np.empty((B, n_arms), dtype=np.int16)
            for k in ('cos_u', 'cos_s', 'lp_true', 'lp_zsc'):
                log[k] = np.empty((B, n_arms), dtype=np.float32)
            for j, a in enumerate(ARM_NAMES):
                self.model.reset_parameters()
                self._apply_sign_step(G[a], B)
                lp = F.log_softmax(self.model(x).float(), dim=1)
                log['pred'][:, j] = lp.argmax(1).cpu().numpy()
                log['cos_u'][:, j] = _cos(G[a], ce).cpu().numpy()
                log['cos_s'][:, j] = _cos(G[a].sign(), ce).cpu().numpy()
                log['lp_true'][:, j] = lp.gather(1, y[:, None]).squeeze(1).cpu().numpy()
                log['lp_zsc'][:, j] = lp.gather(1, zs[:, None]).squeeze(1).cpu().numpy()

            log['cos_ramen_cm'] = _cos(G['ramen'], G['dino_cm']).cpu().numpy()
            log['sign_agree_ramen_cm'] = (G['ramen'].sign() == G['dino_cm'].sign()).float().mean(1).cpu().numpy()
            for s in COMPOSITION_SETS:
                acc = share[s]
                tot = acc['tot'].clamp_min(1e-12)
                for g in SHARE_GROUPS:
                    log[f'{s}__{g}'] = (acc[g] / tot).cpu().numpy()
                log[f'{s}__neff'] = (acc['tot'] ** 2 / acc['sumsq'].clamp_min(1e-30)).cpu().numpy()
                log[f'{s}__n_same'] = acc['n_same'].cpu().numpy()
                log[f'{s}__n_entries'] = acc['n_entries'].cpu().numpy()
            for s in ('ramen', 'dino_cm'):
                for p_i, p in enumerate(PARTS):
                    log[f'{s}__part_{p}'] = projection_share(parts[s][:, p_i], G[s], ce).cpu().numpy()
            self._logs.append(log)
            self._mem_logs.append((n_stored, n_clean))

            # Restore theta_0 and Ramen's exact update, then take Ramen's own step (as the sweep does)
            self.model.reset_parameters()
            idx = 0
            for p in self.params:
                n = p.shape[1]
                p.grad[:B].copy_(g_ramen[:, idx:idx + n])
                idx += n
        self._ramen_step()

    def save_log(self, prefix):
        merged = {k: np.concatenate([b[k] for b in self._logs], axis=0) for k in self._logs[0]}
        merged['arms'] = np.array(ARM_NAMES)
        merged['mem_stored'], merged['mem_clean'] = (np.array(v) for v in zip(*self._mem_logs))
        np.savez_compressed(f'{prefix}_mech.npz', **merged)
