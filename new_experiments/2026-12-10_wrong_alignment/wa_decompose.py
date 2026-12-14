"""Exact split of Ramen's logit change into sharpening, shared (per-domain) and residual parts.

Usage:
    from wa_decompose import LogitDecomposition
    table = LogitDecomposition(p0, p1, labels, domains).table()     # one row per image

Math (README, "Pre-registration"): s = log p centred over classes; Delta = s1 - s0;
S = a * s0 with a = <Delta, s0> / |s0|^2; B_d = domain mean of (Delta - S); R = Delta - S - B_d.
Read-outs, linear in v: A(v) = v_y - sum_c p0_c v_c (first-order decrease of the true-label CE),
M(v) = v_y - v_yhat, pi(v) = share of the other classes whose change is below the true class's.
Labels and domain ids are used only in the read-outs and in B (description); a, S and the E1 logits are label-free.
"""
import numpy as np
import pandas as pd

PARTS = ('delta', 'S', 'B', 'R')
LOG_FLOOR = np.float32(1e-38)


def centred_logits(p):
    """log-softmax up to a constant, centred over classes. p: (n, C) probabilities."""
    s = np.log(np.maximum(p.astype(np.float32), LOG_FLOOR))
    return s - s.mean(axis=1, keepdims=True)


class LogitDecomposition:
    """Two passes over (N, C) probability arrays in row chunks (DomainNet: 596,006 x 345)."""

    def __init__(self, p0, p1, labels, domains, chunk=50_000):
        self.p0, self.p1 = p0, p1
        self.labels = np.asarray(labels, dtype=np.int64)
        self.domains = np.asarray(domains, dtype=np.int64)
        self.n, self.C = p0.shape
        self.chunk = chunk
        self.n_floored = 0  # probabilities that underflowed to 0 (logit clipped at log 1e-38)

    def _chunks(self):
        for lo in range(0, self.n, self.chunk):
            hi = min(lo + self.chunk, self.n)
            p0, p1 = np.asarray(self.p0[lo:hi]), np.asarray(self.p1[lo:hi])
            s0, s1 = centred_logits(p0), centred_logits(p1)
            delta = s1 - s0
            a = (delta * s0).sum(1) / (s0 * s0).sum(1)
            yield slice(lo, hi), p0, p1, s0, s1, delta, a

    def shared_shift(self):
        """B_d (n_domains, C): mean over the domain's images of Delta - S. Label-free given the domain id."""
        n_dom = self.domains.max() + 1
        sums, counts = np.zeros((n_dom, self.C), np.float64), np.zeros(n_dom, np.int64)
        for sl, p0, p1, s0, s1, delta, a in self._chunks():
            self.n_floored += int((p0 == 0).sum() + (p1 == 0).sum())
            rest, dom = delta - a[:, None] * s0, self.domains[sl]
            for d in np.unique(dom):
                sums[d] += rest[dom == d].sum(0)
                counts[d] += (dom == d).sum()
        return (sums / counts[:, None]).astype(np.float32)

    @staticmethod
    def readouts(v, p0, y, yhat):
        rows = np.arange(len(y))
        vy = v[rows, y]
        return dict(A=vy - (p0 * v).sum(1), M=vy - v[rows, yhat],
                    pi=((v < vy[:, None]).sum(1)) / (v.shape[1] - 1))

    def rank_profile(self):
        """f_d(r) (n_domains, C): mean change of the class at zero-shot rank r (0 = top), per domain. Label-free."""
        n_dom = self.domains.max() + 1
        sums, counts = np.zeros((n_dom, self.C), np.float64), np.zeros(n_dom, np.int64)
        for sl, p0, p1, s0, s1, delta, a in self._chunks():
            order = np.argsort(-s0, axis=1, kind='stable')
            by_rank, dom = np.take_along_axis(delta, order, 1), self.domains[sl]
            for d in np.unique(dom):
                sums[d] += by_rank[dom == d].sum(0)
                counts[d] += (dom == d).sum()
        return (sums / counts[:, None]).astype(np.float32)

    def _rank_adjusted(self, f):
        """Yield (slice, p0, s0, F, Q) per chunk: F_ic = f_d(rank of c), Q = Delta - F."""
        for sl, p0, p1, s0, s1, delta, a in self._chunks():
            order = np.argsort(-s0, axis=1, kind='stable')
            F = np.empty_like(delta)
            np.put_along_axis(F, order, f[self.domains[sl]], 1)  # class order[i, r] expects f_d(r)
            yield sl, p0, s0, F, delta - F

    def class_offset(self, f):
        """G_dc (n_domains, C): domain mean of Q per class (C2). Label-free given the domain id."""
        n_dom = self.domains.max() + 1
        sums, counts = np.zeros((n_dom, self.C), np.float64), np.zeros(n_dom, np.int64)
        for sl, p0, s0, F, Q in self._rank_adjusted(f):
            dom = self.domains[sl]
            for d in np.unique(dom):
                sums[d] += Q[dom == d].sum(0)
                counts[d] += (dom == d).sum()
        return (sums / counts[:, None]).astype(np.float32)

    def rank_control_table(self):
        """C1 / C2 (post hoc): read-outs of F (rank profile), Q = Delta - F, G (class offset), Q2 = Q - G."""
        f = self.rank_profile()
        G = self.class_offset(f)
        cols = {f'{r}_{p}': np.empty(self.n, np.float32) for r in ('A', 'M', 'pi') for p in ('F', 'Q', 'G', 'Q2')}
        for sl, p0, s0, F, Q in self._rank_adjusted(f):
            Gd = G[self.domains[sl]]
            for part, v in (('F', F), ('Q', Q), ('G', Gd), ('Q2', Q - Gd)):
                for r, val in self.readouts(v, p0, self.labels[sl], s0.argmax(1)).items():
                    cols[f'{r}_{part}'][sl] = val
        return pd.DataFrame(cols), f, G

    def table(self):
        B = self.shared_shift()
        cols = {k: np.empty(self.n, np.float32) for k in
                ['a', 'm0', 'p0_true', 'p1_true', 'rank0_true', 'norm2_delta', 'norm2_S', 'norm2_B', 'norm2_R']}
        cols.update({f'{r}_{part}': np.empty(self.n, np.float32) for r in ('A', 'M', 'pi') for part in PARTS})
        cols.update(zs_pred=np.empty(self.n, np.int64), ramen_pred_logits=np.empty(self.n, np.int64),
                    unsharp_pred=np.empty(self.n, np.int64))
        for sl, p0, p1, s0, s1, delta, a in self._chunks():
            y, rows = self.labels[sl], np.arange(sl.stop - sl.start)
            yhat = s0.argmax(1)
            S = a[:, None] * s0
            Bd = B[self.domains[sl]]
            R = delta - S - Bd
            for part, v in zip(PARTS, (delta, S, Bd, R)):
                for r, val in self.readouts(v, p0, y, yhat).items():
                    cols[f'{r}_{part}'][sl] = val
                cols[f'norm2_{part}'][sl] = (v * v).sum(1)
            cols['a'][sl] = a
            cols['m0'][sl] = s0[rows, y] - s0[rows, yhat]
            cols['p0_true'][sl], cols['p1_true'][sl] = p0[rows, y], p1[rows, y]
            cols['rank0_true'][sl] = (s0 > s0[rows, y][:, None]).sum(1) + 1
            cols['zs_pred'][sl], cols['ramen_pred_logits'][sl] = yhat, s1.argmax(1)
            cols['unsharp_pred'][sl] = (s1 - S).argmax(1)  # E1: Ramen's logits without the sharpening part
        return pd.DataFrame(cols)
