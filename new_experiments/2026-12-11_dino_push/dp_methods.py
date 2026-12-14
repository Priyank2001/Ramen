"""RamenDinoPushSweep: single-pass evaluation of DINOv2 queue-selection, class-mean, and global-retrieval push vectors.

Subclasses Ramen without editing src/ or cfg/. Stores frozen DINOv2 ViT-B/14 CLS features u_j (768-D, fp16)
in DualKeyMeanCache alongside Ramen's exact CLIP keys z_j, entropy gradients g_j, entropies H_j, and priorities.
Hooks model.classify (first call per forward only) and model.step_and_zero_grad to evaluate all 10 arms from
theta_0 in one pass, log ORACLE alignment cos(sign(g_hat), g_ce) and true-class queue weights, then restore
Ramen's exact gradient and take Ramen's step.

ORACLE TERMS:
- `records_labels = True` passes ground-truth `labels` to `forward(x, labels=...)`.
- Ground-truth `labels` are NEVER used by any label-free arm; they are used ONLY for:
  1. Logging ORACLE gradient alignment `cos_u`, `cos_s`, and `true_w`.
  2. The explicitly named `oracle_true_q` arm (upper bound, not a method).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from methods.Ramen import PriorityCache, Ramen
from dp_configs import DINO_HUB_DIR

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cos(a, b, eps=1e-12):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(eps)


class FrozenDinoEncoder:
    """Frozen DINOv2 ViT-B/14 CLS extractor on CLIP-preprocessed 224x224 batches."""

    def __init__(self, device, arch='dinov2_vitb14'):
        self.device = torch.device(device)
        self.model = torch.hub.load(DINO_HUB_DIR, arch, source='local').to(self.device).half().eval()
        self.model.requires_grad_(False)
        self.dim = int(self.model.embed_dim)
        cm, cs = (torch.tensor(v, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
                  for v in (CLIP_MEAN, CLIP_STD))
        im, istd = (torch.tensor(v, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
                    for v in (IMAGENET_MEAN, IMAGENET_STD))
        self.scale = (cs / istd).half()
        self.shift = ((cm - im) / istd).half()

    @torch.no_grad()
    def embed(self, x):
        x_dino = x.to(self.device, dtype=torch.float16) * self.scale + self.shift
        u = self.model(x_dino).float()
        return F.normalize(u, dim=1).half()


class DualWriteTracker:
    """Maps each Ramen.forward cache[c].add() call to its batch sample's DINO key and stream position."""

    def __init__(self):
        self.dino_keys = None
        self.base_pos = 0
        self.b = 0

    def begin_batch(self, dino_keys, base_pos):
        self.dino_keys = dino_keys
        self.base_pos = int(base_pos)
        self.b = 0

    def next_item(self):
        b = self.b
        self.b += 1
        return self.dino_keys[b], self.base_pos + b

    def reset(self):
        self.__init__()


class DualKeyMeanCache(PriorityCache):
    """PriorityCache with identical CLIP add/query behavior + synchronized DINOv2 keys and running DINO class mean."""

    def __init__(self, *args, dino_dim=768, tracker=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.dino_dim = dino_dim
        self.tracker = tracker
        self.dino_keys = torch.empty((self.max_capacity, dino_dim), device=self.device, dtype=self.dtype)
        self.slot_pos = torch.full((self.max_capacity,), -1, device=self.device, dtype=torch.long)
        self.dino_mean_sum = torch.zeros(dino_dim, device=self.device, dtype=torch.float32)
        self.weight_sum = 0.0
        self.last_clip_idx = None
        self.last_clip_dist = None
        self.last_clip_ent = None

    def add(self, keys, values, entropies, priorities):
        keys = keys.detach().to(device=self.device, dtype=self.dtype)
        values = values.detach().to(device=self.device, dtype=self.dtype)
        if keys.ndim == 1:
            keys = keys.unsqueeze(0)
        if values.ndim == 1:
            values = values.unsqueeze(0)

        for i in range(keys.shape[0]):
            key, value, priority, entropy = keys[i], values[i], priorities[i], entropies[i]
            u_key, pos = self.tracker.next_item()
            w_new = float(torch.exp(-entropy.float()).item())
            if self.size < self.max_capacity:
                slot = self.size
                self.size += 1
            else:
                slot = int(torch.argmin(self.priorities).item())
                if not (priority > self.priorities[slot]):
                    continue
                w_old = float(torch.exp(-self.entropies[slot].float()).item())
                self.dino_mean_sum.sub_(self.dino_keys[slot].float(), alpha=w_old)
                self.weight_sum -= w_old

            self.keys[slot] = key
            self.values[slot] = value
            self.priorities[slot] = priority
            self.entropies[slot] = entropy
            self.dino_keys[slot] = u_key
            self.slot_pos[slot] = pos
            self.dino_mean_sum.add_(u_key.float(), alpha=w_new)
            self.weight_sum += w_new

    def query(self, queries, topk):
        topk = min(topk, self.size)
        queries = queries.detach().to(device=self.device, dtype=self.dtype)
        dist = torch.cdist(queries, self.keys[:self.size], compute_mode='use_mm_for_euclid_dist')
        sorted_dist, indices = torch.topk(dist, k=topk, dim=1, largest=False, sorted=True)
        self.last_clip_idx = indices
        self.last_clip_dist = sorted_dist
        self.last_clip_ent = self.entropies[indices]
        return self.values[indices], self.priorities[indices], self.last_clip_ent, sorted_dist

    def reset(self):
        super().reset()
        self.dino_mean_sum.zero_()
        self.weight_sum = 0.0
        self.slot_pos.fill_(-1)


class RamenDinoPushSweep(Ramen):
    """Evaluates Ramen and all DINOv2 push-vector arms in one pass on identical memory."""

    records_labels = True

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.arms = list(self.cfg['arms'])
        self.arm_names = [name for name, _ in self.arms]
        self.lr = float(self.cfg['lr'])
        self.params = [p for p in self.model.model.parameters() if p.requires_grad]
        self.dino = FrozenDinoEncoder(self.device)
        self.tracker = DualWriteTracker()
        self.cache = [
            DualKeyMeanCache(
                max_capacity=self.cfg['max_capacity'],
                key_dim=self.feat_dim,
                value_dim=self.grad_dim,
                device=self.device,
                dtype=self.dtype,
                priority_dtype=self.priority_dtype,
                dino_dim=self.dino.dim,
                tracker=self.tracker,
            )
            for _ in range(self.num_classes)
        ]
        self.ctrl_gen = torch.Generator(device=self.device).manual_seed(int(self.cfg.get('ctrl_seed', 0)))

        self._classify = self.model.classify
        self.model.classify = self._classify_and_stash
        self._ramen_step = self.model.step_and_zero_grad
        self.model.step_and_zero_grad = self._arms_then_step

        self._x = self._y = self._u = self._zs_logits = None
        self._base_pos = 0
        self._first_classify = False
        self._logs = []

    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenDinoPushSweep requires labels for ORACLE alignment logging')
        self._x = x
        self._y = labels.to(self.device)
        self._u = self.dino.embed(x)
        self._base_pos = int(self.counter)
        self._first_classify = True
        return super().forward(x)

    def _classify_and_stash(self, feats):
        logits = self._classify(feats)
        if not self._first_classify:
            return logits
        self._first_classify = False
        self._zs_logits = logits.detach().float()
        self.tracker.begin_batch(self._u, self._base_pos)
        return logits

    def _oracle_ce_grad(self, x, y):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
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

    @torch.no_grad()
    def _std_match_scores(self, raw_scores, zs_active):
        m_raw = raw_scores.mean(dim=1, keepdim=True)
        s_raw = raw_scores.std(dim=1, keepdim=True).clamp_min(1e-6)
        s_zs = zs_active.std(dim=1, keepdim=True).clamp_min(1e-6)
        return ((raw_scores - m_raw) / s_raw) * s_zs

    def _arms_then_step(self):
        x, y, B = self._x, self._y, self._x.shape[0]
        u_q = self._u
        u_q_f = u_q.float()
        s_zs = self._zs_logits

        # 1. Save Ramen's exact aggregated gradient before ORACLE CE backward touches p.grad
        g_hat_ramen = self.model.get_by_sample_grad().clone()
        g_hat_ramen_f = g_hat_ramen.float()

        # 2. ORACLE true-label CE gradient at theta_0 (for alignment logging only)
        ce_grad = self._oracle_ce_grad(x, y)

        with torch.no_grad():
            topk = int(self.cfg['topk'])
            beta_dino = float(self.beta) * 0.5
            active_classes = [c for c in range(self.num_classes) if self.cache[c].size > 0]
            n_act = len(active_classes)
            act_tensor = torch.tensor(active_classes, device=self.device, dtype=torch.long)

            clip_min_dist = torch.empty((B, n_act), device=self.device, dtype=torch.float32)
            dino_min_dist = torch.empty((B, n_act), device=self.device, dtype=torch.float32)
            dino_means = torch.empty((n_act, self.dino.dim), device=self.device, dtype=torch.float32)

            for idx_c, c in enumerate(active_classes):
                q_cache = self.cache[c]
                clip_min_dist[:, idx_c] = q_cache.last_clip_dist[:, 0].float()
                dino_means[idx_c] = F.normalize(q_cache.dino_mean_sum.unsqueeze(0), dim=1).squeeze(0)

            zs_act = s_zs[:, act_tensor]
            bar_mu = dino_means.mean(dim=0, keepdim=True)
            u_centered = F.normalize(u_q_f - bar_mu, dim=1)
            mu_centered = F.normalize(dino_means - bar_mu, dim=1)
            s_dino_cm = self._std_match_scores(u_centered @ mu_centered.T, zs_act)

            w_ramen = torch.full((B, n_act), 1.0 / n_act, device=self.device)
            w_zs_prob = F.softmax(zs_act / 3.0, dim=1)

            k_keep = max(1, math.ceil(0.31267502 * n_act))
            _, keep_clip_idx = torch.topk(clip_min_dist, k=k_keep, dim=1, largest=False)
            w_clip_dk = torch.zeros((B, n_act), device=self.device)
            w_clip_dk.scatter_(1, keep_clip_idx, 1.0 / k_keep)

            w_dino_cm = F.softmax(s_dino_cm / 3.0, dim=1)
            w_dino_blend = F.softmax((0.5 * zs_act + 0.5 * s_dino_cm) / 3.0, dim=1)

            perm_idx = torch.argsort(torch.rand((B, n_act), generator=self.ctrl_gen, device=self.device), dim=1)
            w_ctrl_perm = torch.gather(w_dino_cm, 1, perm_idx)

            match_true = (act_tensor.unsqueeze(0) == y.unsqueeze(1))
            has_true = match_true.any(dim=1, keepdim=True)
            w_oracle_q = torch.where(has_true, match_true.float(), w_ramen)

            g_zs_prob = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_clip_dk = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_dino_search = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_dino_dk = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_dino_cm = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_dino_blend = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_dino_blend_ns = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_ctrl_perm = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            g_oracle_q = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)

            M_glob = 64
            top_glob_d = torch.full((B, M_glob), float('inf'), device=self.device, dtype=torch.float32)
            top_glob_w = torch.zeros((B, M_glob), device=self.device, dtype=torch.float32)
            top_glob_q = torch.zeros((B, M_glob), device=self.device, dtype=torch.long)
            top_glob_s = torch.zeros((B, M_glob), device=self.device, dtype=torch.long)

            K_knn = 16
            knn_d = torch.full((B, K_knn), float('inf'), device=self.device, dtype=torch.float32)
            knn_c = torch.zeros((B, K_knn), device=self.device, dtype=torch.long)
            knn_ent = torch.full((B, K_knn), float('inf'), device=self.device, dtype=torch.float32)
            cur_positions = torch.arange(self._base_pos, self._base_pos + B, device=self.device).unsqueeze(1)

            for idx_c, c in enumerate(active_classes):
                q_cache = self.cache[c]
                sz = q_cache.size
                tk = min(topk, sz)

                # A) CLIP-retrieved entries
                c_idx = q_cache.last_clip_idx
                c_ent = q_cache.last_clip_ent.float()
                c_dist = q_cache.last_clip_dist.float()
                c_vals = q_cache.values[c_idx].float()
                c_w = torch.exp(-c_ent) * torch.exp(-self.beta * c_dist)
                g_c_clip = (c_vals * c_w.unsqueeze(2)).sum(dim=1)

                g_zs_prob.addcmul_(w_zs_prob[:, idx_c:idx_c + 1], g_c_clip)
                g_clip_dk.addcmul_(w_clip_dk[:, idx_c:idx_c + 1], g_c_clip)

                # B) DINO-searched entries (with dataset-matched beta_dino = 0.5 * self.beta)
                d_mat = torch.cdist(u_q, q_cache.dino_keys[:sz], compute_mode='use_mm_for_euclid_dist').float()
                dino_min_dist[:, idx_c] = d_mat.min(dim=1).values
                d_sorted, d_idx = torch.topk(d_mat, k=tk, dim=1, largest=False, sorted=True)
                d_ent = q_cache.entropies[d_idx].float()
                d_vals_h = q_cache.values[d_idx]
                d_w = torch.exp(-d_ent) * torch.exp(-beta_dino * d_sorted)
                g_c_dino = (d_vals_h.float() * d_w.unsqueeze(2)).sum(dim=1)

                g_dino_search.add_(g_c_dino, alpha=1.0 / n_act)
                g_dino_cm.addcmul_(w_dino_cm[:, idx_c:idx_c + 1], g_c_dino)
                g_dino_blend.addcmul_(w_dino_blend[:, idx_c:idx_c + 1], g_c_dino)
                g_ctrl_perm.addcmul_(w_ctrl_perm[:, idx_c:idx_c + 1], g_c_dino)
                g_oracle_q.addcmul_(w_oracle_q[:, idx_c:idx_c + 1], g_c_dino)

                # B2) Leave-one-out DINO search (excluding self: slot_pos != cur_positions)
                q_pos = q_cache.slot_pos[:sz].unsqueeze(0)
                d_mat_ns = torch.where(q_pos == cur_positions, torch.full_like(d_mat, float('inf')), d_mat)
                d_sorted_ns, d_idx_ns = torch.topk(d_mat_ns, k=tk, dim=1, largest=False, sorted=True)
                valid_ns = torch.isfinite(d_sorted_ns).float()
                d_ent_ns = q_cache.entropies[d_idx_ns].float()
                d_vals_ns = q_cache.values[d_idx_ns]
                d_w_ns = torch.exp(-d_ent_ns) * torch.exp(-beta_dino * d_sorted_ns.clamp_max(20.0)) * valid_ns
                g_c_dino_ns = (d_vals_ns.float() * d_w_ns.unsqueeze(2)).sum(dim=1)
                g_dino_blend_ns.addcmul_(w_dino_blend[:, idx_c:idx_c + 1], g_c_dino_ns)

                # C) Track global top-64 DINO indices (queue c, slot idx) without copying 39,936-D gradients!
                cand_k = min(M_glob, tk)
                d_glob_w = torch.exp(-d_ent_ns[:, :cand_k]) * torch.exp(-2.5 * d_sorted_ns[:, :cand_k].clamp_max(20.0)) * valid_ns[:, :cand_k]
                cand_q = torch.full((B, cand_k), c, device=self.device, dtype=torch.long)
                cat_d = torch.cat([top_glob_d, d_sorted_ns[:, :cand_k]], dim=1)
                cat_w = torch.cat([top_glob_w, d_glob_w], dim=1)
                cat_q = torch.cat([top_glob_q, cand_q], dim=1)
                cat_s = torch.cat([top_glob_s, d_idx_ns[:, :cand_k]], dim=1)
                new_d, sel = torch.topk(cat_d, k=M_glob, dim=1, largest=False, sorted=True)
                top_glob_d = new_d
                top_glob_w = torch.gather(cat_w, 1, sel)
                top_glob_q = torch.gather(cat_q, 1, sel)
                top_glob_s = torch.gather(cat_s, 1, sel)

                # D) Offline DINO 16-NN diagnostic (excluding self)
                k_c = min(K_knn, sz)
                d_knn_c = d_sorted_ns[:, :k_c] if k_c <= tk else torch.topk(d_mat_ns, k=k_c, dim=1, largest=False)[0]
                idx_knn_c = d_idx_ns[:, :k_c] if k_c <= tk else torch.topk(d_mat_ns, k=k_c, dim=1, largest=False)[1]
                ent_knn_c = q_cache.entropies[idx_knn_c].float()
                cls_knn_c = torch.full_like(idx_knn_c, c)

                m_d = torch.cat([knn_d, d_knn_c], dim=1)
                m_c = torch.cat([knn_c, cls_knn_c], dim=1)
                m_e = torch.cat([knn_ent, ent_knn_c], dim=1)
                knn_d, ksel = torch.topk(m_d, k=K_knn, dim=1, largest=False)
                knn_c = torch.gather(m_c, 1, ksel)
                knn_ent = torch.gather(m_e, 1, ksel)

            # Accumulate dino_dist_keep using the already-computed dino_min_dist (only visits kept queues!)
            _, keep_dino_idx = torch.topk(dino_min_dist, k=k_keep, dim=1, largest=False)
            w_dino_dk = torch.zeros((B, n_act), device=self.device)
            w_dino_dk.scatter_(1, keep_dino_idx, 1.0 / k_keep)
            for idx_c, c in enumerate(active_classes):
                col_w = w_dino_dk[:, idx_c]
                if not (col_w > 0).any():
                    continue
                nz = (col_w > 0).nonzero(as_tuple=True)[0]
                q_cache = self.cache[c]
                sz = q_cache.size
                tk = min(topk, sz)
                d_mat_sub = torch.cdist(u_q[nz], q_cache.dino_keys[:sz], compute_mode='use_mm_for_euclid_dist').float()
                d_s_sub, d_i_sub = torch.topk(d_mat_sub, k=tk, dim=1, largest=False, sorted=True)
                d_e_sub = q_cache.entropies[d_i_sub].float()
                d_w_sub = torch.exp(-d_e_sub) * torch.exp(-beta_dino * d_s_sub)
                g_sub = (q_cache.values[d_i_sub].float() * d_w_sub.unsqueeze(2)).sum(dim=1)
                g_dino_dk.index_add_(0, nz, g_sub * col_w[nz].unsqueeze(1))

            # Gather ONLY the 64 winning global gradients per query (6,400 fetches total instead of 65,000,000!)
            valid_glob = torch.isfinite(top_glob_d)
            g_dino_global = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
            eff_w_glob = torch.where(valid_glob, top_glob_w, torch.zeros_like(top_glob_w))
            for c in active_classes:
                mask_c = valid_glob & (top_glob_q == c)
                if not mask_c.any():
                    continue
                b_idx, m_idx = mask_c.nonzero(as_tuple=True)
                slots = top_glob_s[b_idx, m_idx]
                weights = eff_w_glob[b_idx, m_idx].unsqueeze(1)
                g_dino_global.index_add_(0, b_idx, self.cache[c].values[slots].float() * weights)

            valid_knn = torch.isfinite(knn_d)
            knn_vote_w = torch.where(
                valid_knn,
                torch.exp(-knn_ent) * torch.exp(-2.5 * knn_d.clamp_max(20.0)),
                torch.zeros_like(knn_d),
            )
            knn_scores = torch.zeros((B, self.num_classes), device=self.device, dtype=torch.float32)
            knn_scores.scatter_add_(1, knn_c, knn_vote_w)
            dino_knn_pred = knn_scores.argmax(dim=1)
            dino_cm_pred = act_tensor[s_dino_cm.argmax(dim=1)]

            arm_grads = {
                'ramen': g_hat_ramen_f,
                'zs_prob': g_zs_prob,
                'clip_dist_keep': g_clip_dk,
                'dino_search': g_dino_search,
                'dino_dist_keep': g_dino_dk,
                'dino_cm': g_dino_cm,
                'dino_blend': g_dino_blend,
                'dino_blend_noself': g_dino_blend_ns,
                'dino_global_m64': g_dino_global,
                'ctrl_perm_dino': g_ctrl_perm,
                'oracle_true_q': g_oracle_q,
            }
            arm_weights = {
                'ramen': w_ramen,
                'zs_prob': w_zs_prob,
                'clip_dist_keep': w_clip_dk,
                'dino_search': w_ramen,
                'dino_dist_keep': w_dino_dk,
                'dino_cm': w_dino_cm,
                'dino_blend': w_dino_blend,
                'dino_blend_noself': w_dino_blend,
                'dino_global_m64': None,
                'ctrl_perm_dino': w_ctrl_perm,
                'oracle_true_q': w_oracle_q,
            }

            n_arms = len(self.arm_names)
            preds_mat = np.empty((B, n_arms), dtype=np.int16)
            cos_u_mat = np.empty((B, n_arms), dtype=np.float32)
            cos_s_mat = np.empty((B, n_arms), dtype=np.float32)
            true_w_mat = np.zeros((B, n_arms), dtype=np.float32)
            neff_mat = np.zeros((B, n_arms), dtype=np.float32)

            for j, name in enumerate(self.arm_names):
                g_a = arm_grads[name]
                self.model.reset_parameters()
                self._apply_sign_step(g_a, B)
                preds_mat[:, j] = self.model(x).argmax(dim=1).cpu().numpy().astype(np.int16)
                cos_u_mat[:, j] = _cos(g_a, ce_grad).cpu().numpy()
                cos_s_mat[:, j] = _cos(g_a.sign(), ce_grad).cpu().numpy()
                w_a = arm_weights[name]
                if w_a is not None:
                    w_norm = w_a / w_a.sum(dim=1, keepdim=True).clamp_min(1e-12)
                    neff_mat[:, j] = (1.0 / (w_norm * w_norm).sum(dim=1).clamp_min(1e-12)).cpu().numpy()
                    true_w_mat[:, j] = (w_norm * match_true.float()).sum(dim=1).cpu().numpy()
                else:
                    neff_mat[:, j] = float(M_glob)

            self._logs.append(dict(
                label=y.cpu().numpy().astype(np.int16),
                zs_pred=s_zs.argmax(dim=1).cpu().numpy().astype(np.int16),
                dino_knn_pred=dino_knn_pred.cpu().numpy().astype(np.int16),
                dino_cm_pred=dino_cm_pred.cpu().numpy().astype(np.int16),
                pred=preds_mat,
                cos_u=cos_u_mat,
                cos_s=cos_s_mat,
                true_w=true_w_mat,
                neff=neff_mat,
            ))

            # 3. Restore theta_0 and Ramen's exact g_hat, then execute Ramen's own step
            self.model.reset_parameters()
            idx = 0
            for p in self.params:
                n = p.shape[1]
                p.grad[:B].copy_(g_hat_ramen[:, idx:idx + n])
                idx += n
        self._ramen_step()

    def reset(self):
        super().reset()
        self.tracker.reset()

    def save_log(self, prefix):
        merged = {k: np.concatenate([b[k] for b in self._logs], axis=0) for k in self._logs[0]}
        merged['arms'] = np.array(self.arm_names)
        np.savez_compressed(f'{prefix}_dp.npz', **merged)
