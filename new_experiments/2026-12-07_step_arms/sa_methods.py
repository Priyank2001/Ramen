"""
RamenStepSweep: Ramen plus a single-pass evaluation of step arms (where and how the SignSGD step is applied).

    from sa_methods import RamenStepSweep          # used through sa_registry / sa_experiment, not directly
    cfg = {'arms': sa_configs.ARMS, 'ctrl_seed': 0}

Per batch, after Ramen has built its aggregated gradient g_hat (unchanged memory, unchanged retrieval), every arm
starts from theta_0 and produces adapted LayerNorm parameters; its prediction is logged. Then theta_0 and Ramen's own
g_hat are restored and Ramen takes its own step, so the run's output (and the memory) is exactly Ramen's.

Arms (sa_configs.ARMS):
  MaskStepArm        theta_0 - eta * sign(g_hat) * m       m = 1 on the chosen LayerNorm coordinates
  RandomMaskStepArm  same with a fixed random coordinate mask of a given fraction (MATCHED CONTROL)
  RequeryStepArm     theta_1 = theta_0 - eta s(g_hat); z' = f(x; theta_1); g' = Ramen aggregation queried with z';
                     keep_first: theta_1 - eta s(g'), else theta_0 - eta s(g')
  RepeatStepArm      theta_0 - n * eta * sign(g_hat) (applied as n successive steps; MATCHED CONTROL for re-query)

ORACLE (logging only, never used by an arm): labels give the true-label cross-entropy gradient g_CE at theta_0, and
the log stores cos(-(theta_arm - theta_0), g_CE): how well each arm's total update points down the true-label loss.
"""
import numpy as np
import torch
import torch.nn.functional as F

from methods.Ramen import Ramen
from models.ModelForBySampleTTA import BySampleLayerNorm


# ---------------------------------------------------------------------------- parameter layout
class LayerNormLayout:
    """Maps the flat by-sample gradient vector (get_by_sample_grad order) to CLIP ViT LayerNorm names.

    Each LayerNorm contributes [weight (n), bias (n)] in model.modules() order: ln_pre, resblocks.i.ln_1/ln_2, ln_post.
    """

    def __init__(self, visual):
        self.entries = []  # (name, block, kind, part, start, stop)
        idx = 0
        for name, mod in visual.named_modules():
            if not isinstance(mod, BySampleLayerNorm):
                continue
            block, kind = self._parse(name)
            n = mod.weight_by_sample.shape[1]
            self.entries.append((name, block, kind, 'weight', idx, idx + n))
            self.entries.append((name, block, kind, 'bias', idx + n, idx + 2 * n))
            idx += 2 * n
        self.dim = idx
        assert len(self.entries) == 52, f'expected 26 LayerNorms (ViT), found {len(self.entries) // 2}'

    @staticmethod
    def _parse(name):
        if name == 'ln_pre':
            return -1, 'ln_pre'
        if name == 'ln_post':
            return 12, 'ln_post'
        parts = name.split('.')  # transformer.resblocks.<i>.ln_<1|2>
        return int(parts[2]), parts[3]

    def mask(self, blocks=None, kinds=None, parts=None):
        """Boolean (dim,) mask of the coordinates whose block / kind / part are all in the given sets (None = any)."""
        m = torch.zeros(self.dim, dtype=torch.bool)
        for _, b, k, p, s, e in self.entries:
            if (blocks is None or b in blocks) and (kinds is None or k in kinds) and (parts is None or p in parts):
                m[s:e] = True
        return m


# ---------------------------------------------------------------------------- arms
class StepArm:
    """Turns Ramen's g_hat into adapted parameters; the sweep resets to theta_0 before calling apply()."""

    def __init__(self, label, **kw):
        self.label = label

    def setup(self, layout, device, gen):
        pass

    def apply(self, sweep, g_hat):
        raise NotImplementedError


class MaskStepArm(StepArm):
    def __init__(self, label, blocks=None, kinds=None, parts=None):
        super().__init__(label)
        self.spec = dict(blocks=blocks, kinds=kinds, parts=parts)
        self.m = None

    def setup(self, layout, device, gen):
        self.m = layout.mask(**self.spec).to(device)
        if not self.m.any():
            raise ValueError(f'{self.label}: empty mask')

    @property
    def n_coords(self):
        return int(self.m.sum())

    def apply(self, sweep, g_hat):
        sweep.sign_step(g_hat, self.m)


class RandomMaskStepArm(MaskStepArm):
    """MATCHED CONTROL: fixed random coordinate mask (drawn once per run from ctrl_seed) with the given fraction."""

    def __init__(self, label, frac):
        super().__init__(label)
        self.frac = frac

    def setup(self, layout, device, gen):
        n = int(round(self.frac * layout.dim))
        m = torch.zeros(layout.dim, dtype=torch.bool)
        m[torch.randperm(layout.dim, generator=gen)[:n]] = True
        self.m = m.to(device)


class RepeatStepArm(StepArm):
    def __init__(self, label, n):
        super().__init__(label)
        self.n = n

    def apply(self, sweep, g_hat):
        for _ in range(self.n):
            sweep.sign_step(g_hat)


class RequeryStepArm(StepArm):
    def __init__(self, label, keep_first):
        super().__init__(label)
        self.keep_first = keep_first

    def apply(self, sweep, g_hat):
        g2 = sweep.requery_grad(g_hat)  # computed once per batch (from theta_1), then theta_0 is restored
        if self.keep_first:
            sweep.sign_step(g_hat)
        sweep.sign_step(g2)


ARM_TYPES = {'mask': MaskStepArm, 'random_mask': RandomMaskStepArm, 'repeat': RepeatStepArm,
             'requery': RequeryStepArm}


def build_arm(spec):
    kind, kw = spec
    return ARM_TYPES[kind](**kw)


def _cos(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=1, eps=1e-30)


# ---------------------------------------------------------------------------- sweep
class RamenStepSweep(Ramen):
    """Ramen + single-pass evaluation of step arms. Labels are used ONLY for the ORACLE alignment log."""
    records_labels = True

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.lr = float(self.cfg['lr'])
        self.check_agg = bool(self.cfg.get('check_agg', False))  # smoke: re-aggregate with z and assert == g_hat
        self.layout = LayerNormLayout(self.model.model)
        assert self.layout.dim == self.grad_dim
        gen = torch.Generator().manual_seed(int(self.cfg.get('ctrl_seed', 0)))
        self.arms = [build_arm(s) for s in self.cfg['arms']]
        for a in self.arms:
            a.setup(self.layout, self.device, gen)

        self.lns = [m for m in self.model.model.modules() if isinstance(m, BySampleLayerNorm)]
        self.params = [p for m in self.lns for p in (m.weight_by_sample, m.bias_by_sample)]
        self.theta0 = torch.cat([t.float() for m in self.lns for t in (m.weight, m.bias)])  # (D,)

        self._ramen_step = self.model.step_and_zero_grad
        self.model.step_and_zero_grad = self._arms_then_step
        self._featurize = self.model.featurize
        self.model.featurize = self._featurize_and_stash
        self._x = self._y = self._feats = None
        self._first_featurize = False
        self._g2 = None
        self.log = {k: [] for k in ('pred', 'conf', 'cos_step_ce', 'label', 'zs_pred', 'cos_g_g2', 'sign_agree',
                                    'feat_drift', 'agg_max_abs_diff')}

    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenStepSweep logs ORACLE alignment: run it through the harness')
        self._x, self._y = x, labels.to(self.device)
        self._first_featurize = True
        return super().forward(x)

    def _featurize_and_stash(self, x):
        """Stash only Ramen's first (theta_0) featurize call of each forward; arm evaluations call it again."""
        f = self._featurize(x)
        if self._first_featurize:
            self._first_featurize = False
            self._feats = f.detach()
        return f

    # ------------------------------------------------------------------ step primitives used by the arms
    @torch.no_grad()
    def sign_step(self, g, mask=None):
        """One SignSGD step on the first B per-sample parameter rows, optionally only on masked coordinates."""
        B = g.shape[0]
        d = self.lr * g.float().sign()
        if mask is not None:
            d = d * mask.to(d.dtype)
        idx = 0
        for p in self.params:
            n = p.shape[1]
            p[:B] = (p[:B].float() - d[:, idx:idx + n]).to(p.dtype)
            idx += n
        assert idx == d.shape[1]

    @torch.no_grad()
    def aggregate(self, queries, like):
        """Ramen's retrieval + weighted aggregation (same ops and dtypes as Ramen.forward) for the given queries."""
        total = torch.zeros_like(like)
        n_q = 0
        for c in range(self.num_classes):
            if self.cache[c].size == 0:
                continue
            vals, _, ent, dist = self.cache[c].query(queries, topk=self.cfg['topk'])
            w = torch.exp(-ent)
            w = w * torch.exp(-self.beta * dist)
            total += (vals * w.unsqueeze(dim=2)).sum(dim=1)
            n_q += 1
        return total / n_q

    @torch.no_grad()
    def requery_grad(self, g_hat):
        """g' = Ramen aggregation queried with the features of theta_1 = theta_0 - eta s(g_hat). Cached per batch."""
        if self._g2 is None:
            self.model.reset_parameters()
            self.sign_step(g_hat)
            z1 = self._featurize(self._x)
            self._g2 = self.aggregate(z1, g_hat)
            self._req_diag = dict(
                cos_g_g2=_cos(g_hat, self._g2),
                sign_agree=(g_hat.sign() == self._g2.sign()).float().mean(1),
                feat_drift=1.0 - _cos(self._feats, z1),
            )
            self.model.reset_parameters()
        return self._g2

    def _flat_params(self, B):
        return torch.cat([p[:B].float() for p in self.params], dim=1)

    def _oracle_ce_grad(self):
        """ORACLE per-sample true-label cross-entropy gradient at theta_0 (logging only)."""
        for p in self.params:
            p.grad.zero_()
        with torch.enable_grad():
            F.cross_entropy(self.model(self._x).float(), self._y, reduction='sum').backward()
        return self.model.get_by_sample_grad().float().clone()

    # ------------------------------------------------------------------ hook: arms, then Ramen's own step
    def _arms_then_step(self):
        B = self._x.shape[0]
        g_hat = self.model.get_by_sample_grad().clone()  # Ramen's aggregated gradient (cache dtype)
        self._g2 = None

        diff = 0.0
        if self.check_agg:
            diff = (self.aggregate(self._feats, g_hat).float() - g_hat.float()).abs().max().item()
            assert diff == 0.0, f're-aggregation differs from Ramen g_hat by {diff}'

        g_ce = self._oracle_ce_grad()
        with torch.no_grad():
            zs_pred = self.model.classify(self._feats).argmax(1)
            preds, confs, coss = [], [], []
            for arm in self.arms:
                self.model.reset_parameters()
                arm.apply(self, g_hat)
                update = self._flat_params(B) - self.theta0
                conf, pred = self.model(self._x).float().softmax(1).max(1)
                preds.append(pred.cpu().numpy().astype(np.int16))
                confs.append(conf.cpu().numpy().astype(np.float16))
                coss.append(_cos(-update, g_ce).cpu().numpy().astype(np.float32))

            L = self.log
            L['pred'].append(np.stack(preds, 1))
            L['conf'].append(np.stack(confs, 1))
            L['cos_step_ce'].append(np.stack(coss, 1))
            L['label'].append(self._y.cpu().numpy().astype(np.int16))
            L['zs_pred'].append(zs_pred.cpu().numpy().astype(np.int16))
            nan = np.full(B, np.nan, dtype=np.float32)
            for k in ('cos_g_g2', 'sign_agree', 'feat_drift'):
                L[k].append(self._req_diag[k].cpu().numpy().astype(np.float32) if self._g2 is not None else nan)
            L['agg_max_abs_diff'].append(np.full(B, diff, dtype=np.float32))

            # restore theta_0 and Ramen's exact g_hat, then Ramen takes its own step
            self.model.reset_parameters()
            for p in self.params:
                p.grad.zero_()
            self.model.set_by_sample_grad(g_hat)
        self._ramen_step()

    def save_log(self, prefix):
        out = {k: np.concatenate(v) for k, v in self.log.items()}
        n_coords = [int(a.m.sum()) if isinstance(a, MaskStepArm) else -1 for a in self.arms]
        np.savez(f'{prefix}_steps.npz', arms=np.array([a.label for a in self.arms]), n_coords=np.array(n_coords),
                 grad_dim=self.grad_dim, **out)
