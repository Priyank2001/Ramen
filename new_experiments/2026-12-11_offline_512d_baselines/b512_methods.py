"""Causal offline 512-D VLM test-time adaptation baselines (zero backprop, zero label use).

Each adapter implements `run(feats, base_logits, text_head, device)` and returns:
    preds: (N,) int64 predicted class indices
    stats: dict of lightweight mechanism diagnostics (never uses ground-truth labels)

Usage:
    from b512_methods import build_adapter
    adapter = build_adapter('tda', dict(pos_k=3, pos_alpha=2.0, pos_beta=5.5,
                                        neg_k=2, neg_alpha=0.117, neg_beta=1.0,
                                        neg_tau_l=0.2, neg_tau_h=0.5, neg_p_l=0.03))
    preds, stats = adapter.run(feats, base_logits, text_head, device='cuda')
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


class Base512DAdapter:
    """Common interface for causal 512-D embedding/logit adapters."""

    def __init__(self, **cfg):
        self.cfg = cfg

    def run(self, feats, base_logits, text_head, device='cuda'):
        raise NotImplementedError


class IdentityAdapter(Base512DAdapter):
    """Sanity-check baseline: returns argmax of base_logits unchanged."""

    def run(self, feats, base_logits, text_head, device='cuda'):
        preds = np.argmax(base_logits, axis=1).astype(np.int64)
        return preds, dict(changed_vs_base=0)


class TDAAdapter(Base512DAdapter):
    """Training-Free Dynamic Adapter (Karmanov et al., CVPR 2024): positive + negative min-entropy caches.

    Follows TDA's causal sample-by-sample protocol: each incoming image updates the positive cache
    (min-entropy top-k_p per class) and, if its normalized entropy H / ln(C) lies in (tau_l, tau_h),
    the negative cache (min-entropy top-k_n per class), then scores against both caches.
    """

    def run(self, feats, base_logits, text_head, device='cuda'):
        dev = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
        n, d = feats.shape
        c = base_logits.shape[1]
        kp = int(self.cfg['pos_k'])
        ap, bp = float(self.cfg['pos_alpha']), float(self.cfg['pos_beta'])
        kn = int(self.cfg['neg_k'])
        an, bn = float(self.cfg['neg_alpha']), float(self.cfg['neg_beta'])
        tau_l, tau_h, p_l = float(self.cfg['neg_tau_l']), float(self.cfg['neg_tau_h']), float(self.cfg['neg_p_l'])
        log_c = math.log(c)

        # Pre-allocate per-class caches on device: keys (C, k, D), entropies (C, k), valid mask (C, k).
        pos_keys = torch.zeros((c, kp, d), device=dev, dtype=torch.float32)
        pos_ent = torch.full((c, kp), float('inf'), device=dev, dtype=torch.float32)
        pos_valid = torch.zeros((c, kp), device=dev, dtype=torch.bool)

        neg_keys = torch.zeros((c, kn, d), device=dev, dtype=torch.float32)
        neg_ent = torch.full((c, kn), float('inf'), device=dev, dtype=torch.float32)
        neg_masks = torch.zeros((c, kn, c), device=dev, dtype=torch.float32)  # 1[p > p_l]
        neg_valid = torch.zeros((c, kn), device=dev, dtype=torch.bool)

        preds = np.empty(n, dtype=np.int64)
        pos_inserts = 0
        neg_inserts = 0

        # Process in chunks for host->device transfer; update strictly one sample at a time (causal).
        chunk = 2000
        with torch.no_grad():
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                f_blk = torch.from_numpy(feats[start:end]).to(dev)
                s_blk = torch.from_numpy(base_logits[start:end]).to(dev)
                p_blk = F.softmax(s_blk, dim=1)
                ent_blk = -(p_blk * torch.clamp(p_blk, min=1e-12).log()).sum(dim=1)
                norm_ent_blk = ent_blk / log_c
                yhat_blk = s_blk.argmax(dim=1)

                # Flatten views for fast matrix-vector products
                pos_keys_flat = pos_keys.view(c * kp, d)
                neg_keys_flat = neg_keys.view(c * kn, d)
                neg_masks_flat = neg_masks.view(c * kn, c)

                blk_preds = torch.empty(end - start, device=dev, dtype=torch.long)
                for i in range(end - start):
                    fi = f_blk[i]
                    si = s_blk[i]
                    yi = int(yhat_blk[i].item())
                    hi = float(ent_blk[i].item())
                    nhi = float(norm_ent_blk[i].item())

                    # 1. Update positive cache (replace max-entropy slot if hi is lower).
                    worst_val, worst_idx = pos_ent[yi].max(dim=0)
                    if hi < worst_val.item():
                        pos_keys[yi, worst_idx] = fi
                        pos_ent[yi, worst_idx] = hi
                        pos_valid[yi, worst_idx] = True
                        pos_inserts += 1

                    # 2. Update negative cache if tau_l < H/ln(C) < tau_h.
                    if tau_l < nhi < tau_h:
                        n_worst_val, n_worst_idx = neg_ent[yi].max(dim=0)
                        if hi < n_worst_val.item():
                            neg_keys[yi, n_worst_idx] = fi
                            neg_ent[yi, n_worst_idx] = hi
                            neg_masks[yi, n_worst_idx] = (p_blk[i] > p_l).float()
                            neg_valid[yi, n_worst_idx] = True
                            neg_inserts += 1

                    # 3. Positive cache logits: sum over filled slots per class.
                    pos_sim = torch.mv(pos_keys_flat, fi).view(c, kp)
                    pos_aff = torch.exp(-bp * (1.0 - pos_sim)) * pos_valid.float()
                    pos_logits = ap * pos_aff.sum(dim=1)

                    # 4. Negative cache logits: +an * sum_j exp(-bn*(1 - fi.qj)) * 1[p_j > p_l].
                    neg_sim = torch.mv(neg_keys_flat, fi)
                    neg_aff = torch.exp(-bn * (1.0 - neg_sim)) * neg_valid.view(-1).float()
                    neg_logits = an * torch.mv(neg_masks_flat.T, neg_aff)

                    blk_preds[i] = (si + pos_logits + neg_logits).argmax()

                preds[start:end] = blk_preds.cpu().numpy()

        stats = dict(
            pos_filled=int(pos_valid.sum().item()),
            pos_capacity=int(c * kp),
            pos_inserts=pos_inserts,
            neg_filled=int(neg_valid.sum().item()),
            neg_capacity=int(c * kn),
            neg_inserts=neg_inserts,
        )
        return preds, stats


class DMNZSAdapter(Base512DAdapter):
    """Dual Memory Networks Zero-Shot (Zhang et al., CVPR 2024): sample-adaptive L2-normed visual prototypes.

    Per class c, maintains L min-entropy visual slots plus the frozen text prototype W_c as slot L+1.
    For each query z_i, synthesizes unit-normalized C_c^d(z_i) via exp(-beta*(1 - z_i.m)) cross-attention
    and blends alpha_t * softmax(100 z_i W^T) + alpha_d * softmax(100 z_i (C^d)^T).
    """

    def run(self, feats, base_logits, text_head, device='cuda'):
        dev = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
        n, d = feats.shape
        c = base_logits.shape[1]
        k = int(self.cfg['k'])
        beta = float(self.cfg['beta'])
        alpha_t = float(self.cfg['alpha_t'])
        alpha_d = float(self.cfg['alpha_d'])

        W = torch.from_numpy(text_head).to(dev)
        W_norm = F.normalize(W, dim=1)

        # Memory slots: k dynamic visual slots + 1 static text slot at index k.
        mem = torch.zeros((c, k + 1, d), device=dev, dtype=torch.float32)
        mem[:, k, :] = W_norm
        mem_ent = torch.full((c, k), float('inf'), device=dev, dtype=torch.float32)
        mem_valid = torch.zeros((c, k + 1), device=dev, dtype=torch.bool)
        mem_valid[:, k] = True

        preds = np.empty(n, dtype=np.int64)
        inserts = 0
        chunk = 2000

        with torch.no_grad():
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                f_blk = torch.from_numpy(feats[start:end]).to(dev)
                s_blk = torch.from_numpy(base_logits[start:end]).to(dev)
                p_blk = F.softmax(s_blk, dim=1)
                ent_blk = -(p_blk * torch.clamp(p_blk, min=1e-12).log()).sum(dim=1)
                yhat_blk = s_blk.argmax(dim=1)

                mem_flat = mem.view(c * (k + 1), d)
                blk_preds = torch.empty(end - start, device=dev, dtype=torch.long)

                for i in range(end - start):
                    fi = f_blk[i]
                    yi = int(yhat_blk[i].item())
                    hi = float(ent_blk[i].item())

                    # Update min-entropy dynamic memory before readout (DMN-ZS Eq. 2 & 7).
                    worst_val, worst_idx = mem_ent[yi].max(dim=0)
                    if hi < worst_val.item():
                        mem[yi, worst_idx] = fi
                        mem_ent[yi, worst_idx] = hi
                        mem_valid[yi, worst_idx] = True
                        inserts += 1

                    # Cross-attention readout: C_y^d = norm(sum_j exp(-beta*(1 - fi.m_yj)) * m_yj).
                    sims = torch.mv(mem_flat, fi).view(c, k + 1)
                    aff = torch.exp(-beta * (1.0 - sims)) * mem_valid.float()  # (C, k+1)
                    # Note: fi . C_y^d = (sum_j aff_yj * sims_yj) / ||sum_j aff_yj * m_yj||_2
                    proto = torch.einsum('ck,ckd->cd', aff, mem)
                    proto_norm = proto.norm(dim=1).clamp_min(1e-8)
                    dyn_cos = (aff * sims).sum(dim=1) / proto_norm
                    p_dyn = F.softmax(100.0 * dyn_cos, dim=0)

                    p_comb = alpha_t * p_blk[i] + alpha_d * p_dyn
                    blk_preds[i] = p_comb.argmax()

                preds[start:end] = blk_preds.cpu().numpy()

        stats = dict(
            filled=int(mem_valid[:, :k].sum().item()),
            capacity=int(c * k),
            inserts=inserts,
        )
        return preds, stats


class OnlineTransCLIPAdapter(Base512DAdapter):
    """Causal sliding-window Online-TransCLIP (Zanella et al., NeurIPS 2024) via Block Majorize-Minimize.

    Processes the stream in causal batches of size B (default 100). For each batch t, builds a window
    of the most recent W samples (strictly <= end of batch t, zero future leakage), runs BMM for
    `n_iter` iterations with shared diagonal (or isotropic control) covariance Sigma, 3-NN Laplacian
    graph, and text KL anchor lambda, then reads off predictions only for the current batch t.
    """

    def _solve_window(self, F_win, Y_hat, W_text, knn, lam, n_iter, diagonal, eps):
        """Run TransCLIP BMM on window features F_win (M, D) and base probs Y_hat (M, C)."""
        m, d = F_win.shape
        c = Y_hat.shape[1]

        # Sparse k-NN affinity matrix: w_ij = max(0, f_i . f_j) for top-k neighbors (excluding self).
        k_eff = min(knn, m - 1)
        if k_eff > 0:
            sim_mat = F_win @ F_win.T
            sim_mat.fill_diagonal_(-2.0)
            top_v, top_idx = torch.topk(sim_mat, k=k_eff, dim=1)
            top_v = torch.clamp(top_v, min=0.0)
            # Symmetrize via sparse add (keeps non-negativity, matches undirected graph regularization).
            rows = torch.arange(m, device=F_win.device).unsqueeze(1).expand(m, k_eff).reshape(-1)
            cols = top_idx.reshape(-1)
            vals = top_v.reshape(-1)
            W_graph = torch.sparse_coo_tensor(
                torch.stack([rows, cols]), vals, (m, m)
            ).coalesce()
            W_sym = (0.5 * (W_graph + W_graph.transpose(0, 1))).coalesce()
        else:
            W_sym = None

        log_yhat = torch.clamp(Y_hat, min=1e-12).log()
        z = Y_hat.clone()

        # Prior pseudo-count anchored to text prototype prevents zero-mass classes from collapsing.
        prior_w = 1e-3
        W_text_norm = F.normalize(W_text, dim=1)

        var_ratio = 1.0
        for _ in range(n_iter):
            # M-step: class means mu_k (C, D)
            mass = z.sum(dim=0)  # (C,)
            mu = (z.T @ F_win + prior_w * W_text_norm) / (mass.unsqueeze(1) + prior_w)

            # M-step: shared diagonal (or isotropic) variance Sigma over the window.
            # E[(f_i - mu_k)^2] = E[f_i^2] - 2 sum_k z_ik f_i mu_k + sum_k z_ik mu_k^2
            f_sq = (F_win * F_win).mean(dim=0)
            cross = (F_win * (z @ mu)).mean(dim=0)
            mu_sq = ((mass.unsqueeze(1) * (mu * mu)).sum(dim=0)) / m
            var = torch.clamp(f_sq - 2.0 * cross + mu_sq, min=eps)  # (D,)
            if not diagonal:
                var = torch.full_like(var, var.mean().item())
            inv_var = 1.0 / var  # (D,)
            var_ratio = float((var.max() / var.min()).item())

            # Exact Gaussian log-likelihood up to class-independent constants (TransCLIP Alg. 1):
            # log p_ik = -0.5 * sum_h (f_ih - mu_kh)^2 / var_h = f_i.(mu_k/var) - 0.5*sum_h mu_kh^2/var_h
            mu_scaled = mu * inv_var.unsqueeze(0)  # (C, D)
            quad_mu = 0.5 * (mu * mu_scaled).sum(dim=1)  # (C,)
            log_p = (F_win @ mu_scaled.T) - quad_mu.unsqueeze(0)
            # Center log_p per sample for numerical stability (softmax invariant to row shift)
            log_p = log_p - log_p.max(dim=1, keepdim=True).values

            # Laplacian term: W_sym @ z
            lap = torch.sparse.mm(W_sym, z) if W_sym is not None else 0.0

            # Closed-form z-update (Eq. 5)
            logits_z = lam * log_yhat + log_p + lap
            z = F.softmax(logits_z, dim=1)

        return z, var_ratio

    def run(self, feats, base_logits, text_head, device='cuda'):
        dev = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
        n, d = feats.shape
        win = int(self.cfg['window'])
        bs = int(self.cfg['batch_size'])
        knn = int(self.cfg['knn'])
        lam = float(self.cfg['lam'])
        n_iter = int(self.cfg['n_iter'])
        diagonal = bool(self.cfg['diagonal'])
        eps = float(self.cfg['eps'])

        W_text = torch.from_numpy(text_head).to(dev)
        preds = np.empty(n, dtype=np.int64)
        var_ratios = []

        with torch.no_grad():
            for start in range(0, n, bs):
                end = min(start + bs, n)
                w_start = max(0, end - win)
                F_win = torch.from_numpy(feats[w_start:end]).to(dev)
                S_win = torch.from_numpy(base_logits[w_start:end]).to(dev)
                Y_hat = F.softmax(S_win, dim=1)

                z_win, vr = self._solve_window(
                    F_win, Y_hat, W_text, knn=knn, lam=lam,
                    n_iter=n_iter, diagonal=diagonal, eps=eps
                )
                cur_len = end - start
                preds[start:end] = z_win[-cur_len:].argmax(dim=1).cpu().numpy()
                var_ratios.append(vr)

        stats = dict(
            median_var_ratio=float(np.median(var_ratios)),
            n_windows=len(var_ratios),
        )
        return preds, stats


class BCAAdapter(Base512DAdapter):
    """Bayesian Class Adaptation (Zhou et al., CVPR 2025): Likelihood Adaptation (LA) + Prior Adaptation (PA).

    Strictly causal sample-by-sample update (Alg. 1):
        P(U | z_i) = softmax(100 * z_i @ U.T)
        P(Y | z_i) = P(U | z_i) @ V
    If max_m P(u_m | z_i) > tau, updates class s = argmax_m P(u_m | z_i):
        if update_la: U_s <- norm((C1[s]*U_s + z_i) / (C1[s] + 1)), C1[s] += 1
        if update_pa: V_s <- (C2[s]*V_s + P(Y | z_i)) / (C2[s] + 1), C2[s] += 1
    """

    def run(self, feats, base_logits, text_head, device='cuda'):
        dev = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
        n, d = feats.shape
        c = base_logits.shape[1]
        tau = float(self.cfg['tau'])
        n1 = float(self.cfg['n1'])
        n2 = float(self.cfg['n2'])
        update_la = bool(self.cfg['update_la'])
        update_pa = bool(self.cfg['update_pa'])

        U = torch.from_numpy(text_head).to(dev).clone()
        V = torch.eye(c, device=dev, dtype=torch.float32)
        c1 = torch.full((c,), n1, device=dev, dtype=torch.float32)
        c2 = torch.full((c,), n2, device=dev, dtype=torch.float32)

        preds = np.empty(n, dtype=np.int64)
        n_updates = 0
        chunk = 2000

        with torch.no_grad():
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                f_blk = torch.from_numpy(feats[start:end]).to(dev)
                s_blk = torch.from_numpy(base_logits[start:end]).to(dev) if not update_la else None
                blk_preds = torch.empty(end - start, device=dev, dtype=torch.long)

                for i in range(end - start):
                    fi = f_blk[i]
                    if update_la:
                        p_u = F.softmax(100.0 * torch.mv(U, fi), dim=0)
                    else:
                        p_u = F.softmax(s_blk[i], dim=0)
                    p_y = torch.mv(V.T, p_u) if update_pa else p_u
                    blk_preds[i] = p_y.argmax()

                    max_pu, s = p_u.max(dim=0)
                    if max_pu.item() > tau:
                        si = int(s.item())
                        n_updates += 1
                        if update_la:
                            cnt1 = c1[si]
                            U[si] = F.normalize((cnt1 * U[si] + fi) / (cnt1 + 1.0), dim=0)
                            c1[si] = cnt1 + 1.0
                        if update_pa:
                            cnt2 = c2[si]
                            V[si] = (cnt2 * V[si] + p_y) / (cnt2 + 1.0)
                            c2[si] = cnt2 + 1.0

                preds[start:end] = blk_preds.cpu().numpy()

        diag_mean = float(V.diag().mean().item())
        stats = dict(
            n_updates=n_updates,
            update_rate=float(n_updates / n),
            v_diag_mean=diag_mean,
        )
        return preds, stats


ADAPTER_REGISTRY = {
    'IdentityAdapter': IdentityAdapter,
    'TDAAdapter': TDAAdapter,
    'DMNZSAdapter': DMNZSAdapter,
    'OnlineTransCLIPAdapter': OnlineTransCLIPAdapter,
    'BCAAdapter': BCAAdapter,
}


def build_adapter(cls_name, cfg):
    return ADAPTER_REGISTRY[cls_name](**cfg)
