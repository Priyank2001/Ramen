"""
ClassStats-RAMEN-PTA: episodic TTA with per-class running statistical prototypes instead of Ramen's FIFO queues.

Two classes, both built from cs_stats.ClassStatistics and cs_push:

ClassStatsRamenPTA(TTABase) -- the method itself (no Ramen queues). Per batch:
    z, p = zero-shot; g_hat = normalise(grad_w H(p)); m* = route(z); alpha = softmax(score); g_push = m / (sqrt(V) + eps)
    w_i = w - eta g_push;  z' = f_{w_i}(x);  logits = 100 cos(z', normalise((1-gamma) t_c + gamma mu_c,m*));  reset w
    then update the statistics of class y_zs with (z, g_hat), weight exp(-H)   (causal: after predicting)
    cfg keys: n_sub, weighting ('mah' | 'gll'), beta, gamma, eta, use_fisher, prior_count, max_count, eps,
              step ('push' = spec; 'sign' = DIAGNOSTIC SignSGD on the push direction, isolates magnitude from direction)

RamenClassStatsSweep(Ramen) -- runs Ramen unchanged (returns Ramen's exact logits, so the harness's pickle is a Ramen run)
    and, in the same pass, evaluates many ClassStats arms from theta_0: one forward pass per push group
    (sub-prototypes M, weighting, beta, fisher), every gamma of the blended classifier on the same adapted features,
    plus eta = 0 (classifier-only) arms. ORACLE: true labels are used ONLY for the per-sample cos(g_push, g_CE)
    alignment log, alpha on the true class, and the explicitly named `oracle` push group.
    cfg keys: groups (list of dicts), gammas, cls_subs, eta, prior_count, max_count, eps, ctrl_seed

    m = ClassStatsRamenPTA(clip, datasets, args)        # args.config = cfg/<ds>/Ramen.yaml + CS defaults
    logits = m(x)
    s = RamenClassStatsSweep(clip, datasets, args); logits = s(x, labels=y); s.save_log(prefix)   # <prefix>_cs.npz
"""
import numpy as np
import torch
import torch.nn.functional as F

from methods.losses import softmax_entropy   # src/ is on sys.path once ramen_analysis is imported
from methods.Ramen import Ramen
from methods.TTABase import TTABase
from models.ModelForBySampleTTA import BySampleBatchNorm, BySampleLayerNorm, CLIPModelForBySampleTTA

from cs_push import FisherScaler, WeightContext, build_weighting, preconditioned_push
from cs_stats import ClassStatistics

CS_DEFAULTS = dict(n_sub=1, weighting='mah', beta=0.01, gamma=0.3, use_fisher=False, step='push',
                   prior_count=1.0, max_count=100.0, eps=1e-6)


def _cos(a, b):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-30)


class NormParams:
    """The by-sample norm affine parameters of a CLIPModelForBySampleTTA, in get_by_sample_grad() column order."""

    def __init__(self, wrapped):
        self.modules = [m for m in wrapped.model.modules() if isinstance(m, (BySampleLayerNorm, BySampleBatchNorm))]
        self.params = [p for m in self.modules for p in (m.weight_by_sample, m.bias_by_sample)]
        self.dim = sum(p.shape[1] for p in self.params)

    @torch.no_grad()
    def step(self, push, eta, B):
        """w_i = w_0 - eta * push_i for the first B samples (caller resets to w_0 first)."""
        idx = 0
        for p in self.params:
            n = p.shape[1]
            p[:B] = (p[:B].float() - eta * push[:, idx:idx + n]).to(p.dtype)
            idx += n
        assert idx == push.shape[1]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def fisher_scaler(self, wrapped):
        """FisherScaler for the final norm layer (ViT ln_post, the last by-sample module in column order)."""
        last = self.modules[-1]
        assert getattr(wrapped.model, 'ln_post', None) is last, 'use_fisher needs a ViT whose last norm is ln_post'
        W = last.weight_by_sample.shape[1]
        return FisherScaler(wrapped.model.proj, slice(self.dim - 2 * W, self.dim - W), slice(self.dim - W, self.dim))


# ---------------------------------------------------------------------------- the method
class ClassStatsRamenPTA(TTABase):
    def __init__(self, model, datasets, args):
        super().__init__()
        self.cfg = {**CS_DEFAULTS, **args.config}
        self.eta = float(self.cfg.get('eta', self.cfg['lr']))
        self.gamma = float(self.cfg['gamma'])
        self.model = CLIPModelForBySampleTTA(model, datasets.classes, self.cfg, args)
        self.norm = NormParams(self.model)
        self.cs_stats = ClassStatistics(self.model.text_feature, self.model.grad_dim, n_sub=int(self.cfg['n_sub']),
                                     prior_count=self.cfg['prior_count'], max_count=self.cfg['max_count'],
                                     eps=self.cfg['eps'])
        self.weighting = build_weighting(self.cfg['weighting'], self.cfg['beta'])
        self.fisher = self.norm.fisher_scaler(self.model) if self.cfg['use_fisher'] else None

    def forward(self, x):
        B = x.shape[0]
        feats = self.model.featurize(x)
        logits0 = self.model.classify(feats)
        softmax_entropy(logits0, reduction='sum').backward()
        grads = self.model.get_by_sample_grad().float()
        self.norm.zero_grad()

        with torch.no_grad():
            z = feats.float()
            g_hat = grads / (grads.norm(dim=1, keepdim=True) + self.cs_stats.eps)
            m_star = self.cs_stats.route(z)
            alpha = self.weighting.weights(self.cs_stats, WeightContext(z, m_star))
            push = preconditioned_push(self.cs_stats, alpha, m_star)
            if self.fisher is not None:
                push = self.fisher(push, self.cs_stats)
            if self.cfg['step'] == 'sign':     # DIAGNOSTIC (not the spec): SignSGD on the ClassStats direction
                push = push.sign()
            if self.eta > 0:
                self.norm.step(push, self.eta, B)
                z_adapted = self.model.featurize(x).float()
                self.model.reset_parameters()
            else:
                z_adapted = z
            logits = 100.0 * self.cs_stats.blended_cosine(z_adapted, m_star, self.gamma)
            ent = softmax_entropy(logits0.float(), reduction='none')
            self.cs_stats.update(z, g_hat, logits0.argmax(1), torch.exp(-ent))
        return logits

    def reset(self):
        self.model.reset_parameters()
        self.cs_stats.reset()


# ---------------------------------------------------------------------------- single-pass sweep on top of Ramen
def group_name(g):
    fisher = '_fisher' if g.get('fisher') else ''
    sign = '_sign' if g.get('step', 'push') == 'sign' else ''
    beta = '' if g['weighting'] == 'oracle' else f"_b{g['beta']:g}"
    return f"{g['weighting']}{beta}_M{g['n_sub']}{fisher}{sign}"


class RamenClassStatsSweep(Ramen):
    records_labels = True   # ORACLE: labels used only for alignment logging and the `oracle` push group

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        cfg = self.cfg
        self.eta = float(cfg.get('eta', cfg['lr']))
        self.groups = [dict(g, name=group_name(g)) for g in cfg['groups']]
        self.gammas = [float(g) for g in cfg['gammas']]
        self.cls_subs = list(cfg.get('cls_subs', [1]))
        subs = sorted({g['n_sub'] for g in self.groups} | set(self.cls_subs))
        self.cs_stats = {M: ClassStatistics(self.model.text_feature, self.grad_dim, n_sub=M,
                                         prior_count=cfg.get('prior_count', 1.0), max_count=cfg.get('max_count', 100.0),
                                         eps=cfg.get('eps', 1e-6)) for M in subs}
        self.weightings = [build_weighting(g['weighting'], g.get('beta')) for g in self.groups]
        self.norm = NormParams(self.model)
        self.fisher = self.norm.fisher_scaler(self.model) if any(g.get('fisher') for g in self.groups) else None
        self.gen = torch.Generator().manual_seed(int(cfg.get('ctrl_seed', 0)))

        self.arms = [f"{g['name']}_g{gm:g}" for g in self.groups for gm in self.gammas] + \
                    [f'cls_M{M}_g{gm:g}' for M in self.cls_subs for gm in self.gammas]

        # Hooks into Ramen.forward (no line of it is copied): stash the zero-shot pass, evaluate arms before the step
        self._classify, self.model.classify = self.model.classify, self._classify_and_stash
        self._get_grad, self.model.get_by_sample_grad = self.model.get_by_sample_grad, self._get_grad_and_stash
        self._ramen_step, self.model.step_and_zero_grad = self.model.step_and_zero_grad, self._arms_then_step
        self._first = False
        self.log = {k: [] for k in ('pred', 'conf', 'label', 'zs_pred', 'zs_ent', 'ramen_cos_ce',
                                    'cos_ce', 'alpha_true', 'alpha_zs', 'n_eff', 'alpha_cold', 'push_mag',
                                    'd_zs', 'd_true', 'd_min', 'd_med', 'nll_zs', 'nll_true', 'nll_min', 'nll_med',
                                    'n_seen')}

    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenClassStatsSweep logs ORACLE alignment: run it through the harness')
        self._x, self._y = x, labels.to(self.device)
        self._first, self._first_grad = True, True
        return super().forward(x)

    def _classify_and_stash(self, feats):
        logits = self._classify(feats)
        if self._first:   # only Ramen's zero-shot call; later calls (arms, ORACLE CE, final prediction) pass through
            self._first = False
            self._z, self._zs_logits = feats.detach().float(), logits.detach().float()
        return logits

    def _get_grad_and_stash(self):
        g = self._get_grad()
        if self._first_grad:
            self._first_grad = False
            self._grads = g.detach().float().clone()
        return g

    def _oracle_ce_grad(self, x, y):
        """ORACLE per-sample true-label cross-entropy gradient at theta_0 (alignment logging only)."""
        self.norm.zero_grad()
        with torch.enable_grad():
            F.cross_entropy(self.model(x).float(), y, reduction='sum').backward()
        return self._get_grad().float().clone()

    def _arms_then_step(self):
        x, y, B = self._x, self._y, self._x.shape[0]
        z, zs_logits, grads = self._z, self._zs_logits, self._grads
        g_hat_ramen = self._get_grad().float().clone()          # Ramen's aggregated gradient, restored below
        g_ce = self._oracle_ce_grad(x, y)

        with torch.no_grad():
            eps = self.cfg.get('eps', 1e-6)
            g_hat = grads / (grads.norm(dim=1, keepdim=True) + eps)
            zs_pred = zs_logits.argmax(1)
            zs_ent = softmax_entropy(zs_logits, reduction='none')
            m_star = {M: s.route(z) for M, s in self.cs_stats.items()}
            preds, confs = {}, {}

            def record(name, logits):
                conf, pred = (100.0 * logits).softmax(1).max(1)
                preds[name], confs[name] = pred, conf

            diag = {k: [] for k in ('cos_ce', 'alpha_true', 'alpha_zs', 'n_eff', 'alpha_cold', 'push_mag')}
            for g, wt in zip(self.groups, self.weightings):
                st, ms = self.cs_stats[g['n_sub']], m_star[g['n_sub']]
                alpha = wt.weights(st, WeightContext(z, ms, labels=y, gen=self.gen))
                push = preconditioned_push(st, alpha, ms)
                if g.get('fisher'):
                    push = self.fisher(push, st)
                if g.get('step', 'push') == 'sign':      # DIAGNOSTIC (not the spec): Ramen's SignSGD on this direction
                    push = push.sign()
                cold = (st.n_updates.sum(1) < 5).float()
                diag['cos_ce'].append(_cos(push, g_ce))
                diag['alpha_true'].append(alpha.gather(1, y.view(-1, 1)).squeeze(1))
                diag['alpha_zs'].append(alpha.gather(1, zs_pred.view(-1, 1)).squeeze(1))
                diag['n_eff'].append(1.0 / alpha.pow(2).sum(1).clamp_min(1e-30))
                diag['alpha_cold'].append(alpha @ cold)
                diag['push_mag'].append(push.abs().mean(1))

                self.model.reset_parameters()
                self.norm.step(push, self.eta, B)
                z_adapted = self.model.featurize(x).float()
                for gm in self.gammas:
                    record(f"{g['name']}_g{gm:g}", st.blended_cosine(z_adapted, ms, gm))
            self.model.reset_parameters()
            for M in self.cls_subs:
                for gm in self.gammas:
                    record(f'cls_M{M}_g{gm:g}', self.cs_stats[M].blended_cosine(z, m_star[M], gm))

            # distance-scale diagnostics on the M = 1 (or smallest-M) statistics, before this batch's update
            M0 = min(self.cs_stats)
            st, ms = self.cs_stats[M0], m_star[M0]
            d = st.mahalanobis(z, ms)
            nll = 0.5 * (d + st.log_det(ms))

            L = self.log
            L['pred'].append(torch.stack([preds[a] for a in self.arms], 1).cpu().numpy().astype(np.int16))
            L['conf'].append(torch.stack([confs[a] for a in self.arms], 1).cpu().numpy().astype(np.float16))
            for k, v in diag.items():
                L[k].append(torch.stack(v, 1).cpu().numpy().astype(np.float32))
            for k, s in (('d', d), ('nll', nll)):
                L[f'{k}_zs'].append(s.gather(1, zs_pred.view(-1, 1)).squeeze(1).cpu().numpy())
                L[f'{k}_true'].append(s.gather(1, y.view(-1, 1)).squeeze(1).cpu().numpy())
                L[f'{k}_min'].append(s.min(1).values.cpu().numpy())
                L[f'{k}_med'].append(s.median(1).values.cpu().numpy())
            L['label'].append(y.cpu().numpy().astype(np.int16))
            L['zs_pred'].append(zs_pred.cpu().numpy().astype(np.int16))
            L['zs_ent'].append(zs_ent.cpu().numpy().astype(np.float32))
            L['ramen_cos_ce'].append(_cos(g_hat_ramen, g_ce).cpu().numpy().astype(np.float32))
            L['n_seen'].append(np.array([int((st.n_updates.sum(1) > 0).sum())] * B, dtype=np.int32))

            # causal update, after every arm has predicted
            for s in self.cs_stats.values():
                s.update(z, g_hat, zs_pred, torch.exp(-zs_ent))

            # restore theta_0 and Ramen's exact aggregated gradient, then let Ramen take its own step
            idx = 0
            for p in self.norm.params:
                n = p.shape[1]
                p.grad[:B].copy_(g_hat_ramen[:, idx:idx + n])
                idx += n
        self._ramen_step()

    def reset(self):
        # the harness calls reset() before save_log(): keep the final per-(class, sub-prototype) update counts
        self._final_updates = {M: s.n_updates.cpu().numpy() for M, s in self.cs_stats.items()}
        super().reset()
        for s in self.cs_stats.values():
            s.reset()

    def save_log(self, prefix):
        out = {k: np.concatenate(v) for k, v in self.log.items() if v}
        out['arms'] = np.array(self.arms)
        out['groups'] = np.array([g['name'] for g in self.groups])
        for M, n in getattr(self, '_final_updates', {}).items():
            out[f'n_updates_M{M}'] = n
        np.savez_compressed(prefix + '_cs.npz', **out)
