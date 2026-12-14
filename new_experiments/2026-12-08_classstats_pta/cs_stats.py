"""
Per-class running statistical prototypes for ClassStats-RAMEN-PTA (replaces Ramen's per-class FIFO queues).

For every class c and sub-prototype m (M per class) the state is a 4-tuple, all fp32 on the device:
    mu[c, m]    (D,)  L2-normalised visual feature mean, initialised to the class text embedding t_c
    var[c, m]   (D,)  diagonal within-class variance, initialised to 1
    gbar[c, m]  (P,)  running mean of L2-normalised entropy gradients, initialised to 0
    v[c, m]     (P,)  running second moment of the same gradients, initialised to eps
plus count[c, m] (accumulated update weight) and n_updates[c, m] (number of updates, for diagnostics).

Update (hard, causal, after the batch's predictions are made), for sample i filed under its zero-shot class c = y_zs(i)
and sub-prototype m (M = 1: m = 0; M > 1: the first unused one, else the nearest -- see _update_route):
    w = exp(-H_i);  count += w;  lam = w / min(prior_count + count, max_count)
    delta = z_i - mu;  mu <- normalise(mu + lam * delta);  var <- (1 - lam) * (var + lam * delta^2)
    gbar <- gbar + lam * (g_hat_i - gbar);  v <- v + lam * (g_hat_i^2 - v)
`prior_count` is the pseudo-weight of the initial values (text embedding, unit variance); `max_count` caps the
effective memory so the statistics become an EMA with momentum 1 - 1/max_count once a class has enough weight.
Because v - gbar^2 stays >= 0 under this update, |gbar_h| <= sqrt(v_h) for every coordinate.

    stats = ClassStatistics(text_feats, grad_dim=P, n_sub=1)
    m_star = stats.route(z)                    # (B, C) nearest sub-prototype per class
    d = stats.mahalanobis(z, m_star)           # (B, C)
    g1, g2 = stats.moments(alpha, m_star)      # (B, P) each: sum_c alpha_ic gbar_c,m*  and  sum_c alpha_ic v_c,m*
    logits = stats.blended_cosine(z_adapted, m_star, gamma=0.3)   # (B, C), cosine to normalise((1-g) t_c + g mu_c,m*)
    stats.update(z, g_hat, y_zs, weights)     # after predicting
"""
import torch
import torch.nn.functional as F


class ClassStatistics:
    def __init__(self, text_feats, grad_dim, n_sub=1, prior_count=1.0, max_count=100.0, eps=1e-6):
        C, D = text_feats.shape
        dev = text_feats.device
        self.C, self.M, self.D, self.P = C, n_sub, D, grad_dim
        self.prior_count, self.max_count, self.eps = float(prior_count), float(max_count), float(eps)
        self.text = F.normalize(text_feats.float(), dim=1)                        # (C, D), fixed
        self.mu = self.text.unsqueeze(1).repeat(1, n_sub, 1).contiguous()        # (C, M, D)
        self.var = torch.ones((C, n_sub, D), device=dev)
        self.gbar = torch.zeros((C, n_sub, grad_dim), device=dev)
        self.v = torch.full((C, n_sub, grad_dim), self.eps, device=dev)
        self.count = torch.zeros((C, n_sub), device=dev)
        self.n_updates = torch.zeros((C, n_sub), device=dev, dtype=torch.long)

    # ------------------------------------------------------------------ routing and distances
    def route(self, z):
        """(B, C) index of the sub-prototype nearest to z (unit vectors: nearest = largest cosine; ties -> m=0)."""
        if self.M == 1:
            return torch.zeros((z.shape[0], self.C), device=z.device, dtype=torch.long)
        cos = torch.einsum('bd,cmd->bcm', z.float(), self.mu)
        return cos.argmax(dim=2)

    def mahalanobis(self, z, m_star):
        """(B, C) sum_h (z_h - mu_c,m*,h)^2 / (var_c,m*,h + eps), via matmuls per sub-prototype."""
        z = z.float()
        out = torch.zeros((z.shape[0], self.C), device=z.device)
        for m in range(self.M):
            inv = 1.0 / (self.var[:, m] + self.eps)                                # (C, D)
            mu = self.mu[:, m]
            d = (z * z) @ inv.T - 2.0 * z @ (mu * inv).T + (mu * mu * inv).sum(1).unsqueeze(0)
            out = torch.where(m_star == m, d, out)
        return out.clamp_min(0.0)

    def log_det(self, m_star):
        """(B, C) sum_h log(var_c,m*,h + eps): the term the spec's Mahalanobis score leaves out of a Gaussian log-lik."""
        ld = torch.log(self.var + self.eps).sum(2)                                 # (C, M)
        return ld.gather(1, m_star.T).T if self.M > 1 else ld[:, 0].unsqueeze(0).expand(m_star.shape[0], -1)

    # ------------------------------------------------------------------ gradient moments
    def moments(self, alpha, m_star):
        """sum_c alpha_ic gbar[c, m*(i,c)] and sum_c alpha_ic v[c, m*(i,c)], each (B, P); one matmul per sub-prototype."""
        g1 = torch.zeros((alpha.shape[0], self.P), device=alpha.device)
        g2 = torch.zeros_like(g1)
        for m in range(self.M):
            a = alpha * (m_star == m) if self.M > 1 else alpha
            g1.addmm_(a, self.gbar[:, m])
            g2.addmm_(a, self.v[:, m])
        return g1, g2

    # ------------------------------------------------------------------ classifier
    def blended_cosine(self, z, m_star, gamma):
        """(B, C) cosine between z and p_c = normalise((1 - gamma) t_c + gamma mu[c, m*(i, c)]).

        ||(1-g) t + g mu||^2 = (1-g)^2 + g^2 + 2 g (1-g) t.mu  (t and mu are unit vectors)."""
        z = z.float()
        if gamma == 0.0:
            return z @ self.text.T
        zt = z @ self.text.T
        out = torch.zeros_like(zt)
        for m in range(self.M):
            mu = self.mu[:, m]
            tm = (self.text * mu).sum(1)
            norm = torch.sqrt((1 - gamma) ** 2 + gamma ** 2 + 2 * gamma * (1 - gamma) * tm).clamp_min(1e-12)
            s = ((1 - gamma) * zt + gamma * (z @ mu.T)) / norm.unsqueeze(0)
            out = torch.where(m_star == m, s, out) if self.M > 1 else s
        return out

    # ------------------------------------------------------------------ Fisher ratio (feature space)
    def fisher_ratio(self):
        """r_h = Var_c(mu_c,h) / (mean_c var_c,h + eps) over the (c, m) prototypes updated at least once
        (all of them if none is). Returns (D,)."""
        seen = self.n_updates.flatten() > 0
        mu = self.mu.reshape(-1, self.D)
        var = self.var.reshape(-1, self.D)
        if seen.sum() >= 2:
            mu, var = mu[seen], var[seen]
        return mu.var(0, unbiased=False) / (var.mean(0) + self.eps)

    # ------------------------------------------------------------------ update
    def _update_route(self, c, z):
        """Sub-prototype to update. M > 1: an unused sub-prototype of class c is claimed first (online k-means
        seeding), then the nearest one. Without seeding the spec's rule never uses m > 0: every sub-prototype starts
        at t_c, ties go to m = 0, and once m = 0 has moved towards the image features it stays the nearest
        (CIFAR-10-C smoke: 3,000 of 3,000 updates went to m = 0)."""
        if self.M == 1:
            return 0
        unused = (self.n_updates[c] == 0).nonzero()
        return int(unused[0]) if len(unused) else int((self.mu[c] @ z).argmax())

    @torch.no_grad()
    def update(self, z, g_hat, classes, weights):
        """Sequential (stream-order) hard update of class classes[i], nearest sub-prototype, weight weights[i]."""
        z, g_hat, weights = z.float(), g_hat.float(), weights.float()
        for i in range(z.shape[0]):
            c = int(classes[i])
            m = self._update_route(c, z[i])
            w = weights[i]
            self.count[c, m] += w
            self.n_updates[c, m] += 1
            lam = w / torch.clamp(self.prior_count + self.count[c, m], max=self.max_count)
            delta = z[i] - self.mu[c, m]
            self.mu[c, m] = F.normalize(self.mu[c, m] + lam * delta, dim=0)
            self.var[c, m] = (1 - lam) * (self.var[c, m] + lam * delta * delta)
            self.gbar[c, m] += lam * (g_hat[i] - self.gbar[c, m])
            self.v[c, m] += lam * (g_hat[i] * g_hat[i] - self.v[c, m])

    def reset(self):
        self.mu.copy_(self.text.unsqueeze(1).expand_as(self.mu))
        self.var.fill_(1.0)
        self.gbar.zero_()
        self.v.fill_(self.eps)
        self.count.zero_()
        self.n_updates.zero_()
