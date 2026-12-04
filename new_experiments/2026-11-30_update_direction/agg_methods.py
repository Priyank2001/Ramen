"""
Ramen that also predicts every batch once per *aggregate-direction arm*: the step stays SignSGD-sized (lr 0.01), only
the vector whose sign is taken (or which coordinates move) changes. Ramen's memory is filed and filled exactly as in
Ramen (zero-shot gradients under the zero-shot prediction), so g_hat_i is the same for every arm and one pass gives
every arm's exact predictions (as in 2026-11-29_sgd_step_sweep).

Sources available to an arm, all at theta_0 and all label-free:
    g_hat_i   Ramen's aggregated memory gradient                       (what Ramen steps on)
    g_self_i  the image's own entropy gradient                          (what Ramen writes to memory)
    g_aug_i   augmentation-consistency gradient: d/dtheta sum_v CE(softmax(z(aug_v(x_i))), stopgrad softmax(z(x_i)))
    m         running mean of g_hat over all EARLIER batches (causal)

TRUE LABELS ARE USED FOR LOGGING ONLY: g_ce_i = d CE(z(x_i), y_i)/d theta (ORACLE) gives cos(step_i, g_ce_i) per arm.
It never touches a prediction; the harness passes labels because records_labels = True.

    method = RamenAggregateSweep(clip, datasets, args)   # args.config = Ramen.yaml + {'arms': [...], 'aug_views': 2}
    logits = method(x, labels=y)                          # Ramen's own logits, unchanged
    method.save_log(prefix)                               # <prefix>_agg.npz

Nothing in Ramen.forward is copied: get_by_sample_grad is wrapped (to keep g_self) and step_and_zero_grad is replaced
by a hook that runs the arms from theta_0, then takes Ramen's own step.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from methods.Ramen import Ramen  # src/ is on the path once ramen_analysis is imported
from models.ModelForBySampleTTA import BySampleBatchNorm, BySampleLayerNorm


# ---------------------------------------------------------------------------- augmentation views
class ViewAugmenter:
    """Per-image random resized crop (area scale in [s_min, 1], aspect 3/4..4/3) + horizontal flip, on the model's
    input tensor (already normalised), resized back to H x W. Seeded: the same stream gives the same views."""

    def __init__(self, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3), seed=0):
        self.scale, self.log_ratio = scale, (math.log(ratio[0]), math.log(ratio[1]))
        self.gen = torch.Generator().manual_seed(seed)

    def _box(self, H, W):
        for _ in range(10):
            area = H * W * (self.scale[0] + (self.scale[1] - self.scale[0]) * torch.rand(1, generator=self.gen).item())
            r = math.exp(self.log_ratio[0] + (self.log_ratio[1] - self.log_ratio[0])
                         * torch.rand(1, generator=self.gen).item())
            w, h = int(round(math.sqrt(area * r))), int(round(math.sqrt(area / r)))
            if 0 < w <= W and 0 < h <= H:
                top = int(torch.randint(0, H - h + 1, (1,), generator=self.gen))
                left = int(torch.randint(0, W - w + 1, (1,), generator=self.gen))
                return top, left, h, w
        return 0, 0, H, W

    @torch.no_grad()
    def __call__(self, x):
        B, _, H, W = x.shape
        out = torch.empty_like(x)
        for b in range(B):
            t, l, h, w = self._box(H, W)
            v = F.interpolate(x[b:b + 1, :, t:t + h, l:l + w].float(), size=(H, W), mode='bilinear',
                              align_corners=False).to(x.dtype)
            out[b] = v[0].flip(-1) if torch.rand(1, generator=self.gen).item() < 0.5 else v[0]
        return out


# ---------------------------------------------------------------------------- arms (strategy objects)
class ArmContext:
    """Everything an arm may read, (B, D) fp32 on the GPU. m is (D,) (zeros before the first batch is seen)."""

    def __init__(self, g_hat, g_self, g_aug, m, lr, gen):
        self.g_hat, self.g_self, self.g_aug, self.m, self.lr, self.gen = g_hat, g_self, g_aug, m, lr, gen


def _cos(a, b):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-30)


class Arm:
    """delta(ctx) -> (B, D) parameter change d; the arm predicts with theta = theta_0 - d."""
    name = None

    def __init__(self, **kw):
        self.kw = kw

    @property
    def label(self):
        return self.name

    def delta(self, ctx):
        raise NotImplementedError


class RamenArm(Arm):
    """d = lr * sign(g_hat). Must equal Ramen on 100.00% of images."""
    name = 'ramen'

    def delta(self, ctx):
        return ctx.lr * ctx.g_hat.sign()


class SharedArm(Arm):
    """d = lr * sign(g_hat + alpha * m): alpha > 0 boosts the direction all earlier images shared; alpha = -1 is
    dir_centred (removes it)."""
    name = 'shared'

    @property
    def label(self):
        return f'shared_{self.kw["alpha"]:+g}'

    def delta(self, ctx):
        return ctx.lr * (ctx.g_hat + self.kw['alpha'] * ctx.m).sign()


class SharedOnlyArm(Arm):
    """d = lr * sign(m): every image takes the same step (a label-free, domain-level global update)."""
    name = 'shared_only'

    def delta(self, ctx):
        return ctx.lr * ctx.m.sign().expand_as(ctx.g_hat)


class AgreeArm(Arm):
    """d = lr * sign(g_hat) * [sign(g_hat) == sign(g_src)]: move only the coordinates a second source agrees on."""
    name = 'agree'

    @property
    def label(self):
        return f'agree_{self.kw["source"]}'

    def mask(self, ctx):
        return (ctx.g_hat.sign() == getattr(ctx, f'g_{self.kw["source"]}').sign()).float()

    def delta(self, ctx):
        return ctx.lr * ctx.g_hat.sign() * self.mask(ctx)


class AgreeRandomArm(AgreeArm):
    """Matched control for AgreeArm: same number of coordinates kept per image, chosen at random."""
    name = 'agree_rand'

    @property
    def label(self):
        return f'agree_{self.kw["source"]}_rand'

    def delta(self, ctx):
        keep = self.mask(ctx).mean(dim=1, keepdim=True)                           # (B, 1) share kept by AgreeArm
        u = torch.rand(ctx.g_hat.shape, generator=ctx.gen, device='cpu').to(ctx.g_hat.device)
        return ctx.lr * ctx.g_hat.sign() * (u < keep).float()


class PCGradArm(Arm):
    """PCGrad: if <g_hat, g_aug> < 0, drop g_hat's component along g_aug; then sign."""
    name = 'pcgrad_aug'

    def delta(self, ctx):
        dot = (ctx.g_hat * ctx.g_aug).sum(1, keepdim=True)
        proj = dot.clamp(max=0) / ctx.g_aug.pow(2).sum(1, keepdim=True).clamp_min(1e-30)
        return ctx.lr * (ctx.g_hat - proj * ctx.g_aug).sign()


class SumArm(Arm):
    """d = lr * sign(g_hat/|g_hat| + g_aug/|g_aug|): equal-weight combination of the two directions."""
    name = 'sum_aug'

    def delta(self, ctx):
        a = ctx.g_hat / ctx.g_hat.norm(dim=1, keepdim=True).clamp_min(1e-30)
        b = ctx.g_aug / ctx.g_aug.norm(dim=1, keepdim=True).clamp_min(1e-30)
        return ctx.lr * (a + b).sign()


class CosGateArm(Arm):
    """GraTa-style dynamic step: d = lr * (1 + cos(g_hat, g_aug)) * sign(g_hat) (0 .. 2 lr, lr when orthogonal)."""
    name = 'cosgate_aug'

    def delta(self, ctx):
        return ctx.lr * (1 + _cos(ctx.g_hat, ctx.g_aug)).unsqueeze(1) * ctx.g_hat.sign()


class AugOnlyArm(Arm):
    """d = lr * sign(g_aug): per-image consistency TTA, no memory (control for the second source alone)."""
    name = 'aug_only'

    def delta(self, ctx):
        return ctx.lr * ctx.g_aug.sign()


ARM_TYPES = {a.name: a for a in (RamenArm, SharedArm, SharedOnlyArm, AgreeArm, AgreeRandomArm, PCGradArm, SumArm,
                                 CosGateArm, AugOnlyArm)}


def build_arm(spec):
    name, kw = spec
    return ARM_TYPES[name](**kw)


# ---------------------------------------------------------------------------- the method
class RamenAggregateSweep(Ramen):
    """Ramen + one extra prediction per aggregate-direction arm. Returned logits are Ramen's."""
    records_labels = True   # labels -> ORACLE g_ce, logged as cos(step, g_ce) only

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.arms = [build_arm(s) for s in self.cfg['arms']]
        self.lr = float(self.cfg['lr'])
        self.n_views = int(self.cfg.get('aug_views', 2))
        seed = int(self.cfg.get('aug_seed', 0))
        self.augment = ViewAugmenter(scale=tuple(self.cfg.get('aug_scale', (0.5, 1.0))), seed=seed)
        self.mask_gen = torch.Generator().manual_seed(seed + 1)
        self.params = [p for mod in self.model.model.modules() if isinstance(mod, (BySampleLayerNorm, BySampleBatchNorm))
                       for p in (mod.weight_by_sample, mod.bias_by_sample)]
        self.total, self.count = None, 0            # running sum of g_hat over earlier batches

        self._get = self.model.get_by_sample_grad
        self.model.get_by_sample_grad = self._get_and_keep_self
        self._ramen_step = self.model.step_and_zero_grad
        self.model.step_and_zero_grad = self._arms_then_step
        self._x = self._y = self._g_self = None
        self.log = {k: [] for k in ('pred', 'conf', 'cos_ce', 'cos_hat_aug', 'cos_hat_self', 'cos_hat_ce',
                                    'cos_aug_ce', 'cos_self_ce', 'cos_m_ce', 'agree_aug_frac', 'agree_self_frac',
                                    'label')}

    # ------------------------------------------------------------------ hooks into Ramen.forward
    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenAggregateSweep logs cos with the ORACLE gradient: run it through the harness')
        self._x, self._y = x, labels.to(self.device)
        return super().forward(x)

    def _get_and_keep_self(self):
        g = self._get()                               # Ramen.forward's only call: the image's own entropy gradient
        self._g_self = g.float().clone()
        return g

    def _zero(self):
        for p in self.params:
            p.grad.zero_()

    def _gradient(self, loss_fn):
        """Per-sample gradient at theta_0 of sum_b loss_b (one backward per call)."""
        self._zero()
        with torch.enable_grad():
            loss_fn().backward()
        return self._get().float().clone()

    @torch.no_grad()
    def _apply(self, d, B):
        idx = 0
        for p in self.params:
            n = p.shape[1]
            # fp32 arithmetic, one rounding: identical to SignSGD's p.add_(sign, alpha=-lr) when d = lr * sign
            p[:B] = (p[:B].float() - d[:, idx:idx + n]).to(p.dtype)
            idx += n
        assert idx == d.shape[1]

    def _arms_then_step(self):
        x, y, B = self._x, self._y, self._x.shape[0]
        g_hat = self._get().float().clone()                         # set by Ramen.forward from the memory
        m = (self.total / self.count) if self.count else torch.zeros_like(g_hat[0])

        # second sources at theta_0 (params are still at theta_0: Ramen has not stepped yet)
        holder = {}

        def ce_loss():                                               # ORACLE (logging only)
            logits = self.model(x)
            holder['p0'] = logits.detach().float().softmax(1)
            return F.cross_entropy(logits.float(), y, reduction='sum')

        g_ce = self._gradient(ce_loss)
        p0 = holder['p0']

        def consistency_loss():                                      # label-free
            loss = 0.0
            for _ in range(self.n_views):
                z = self.model(self.augment(x)).float()
                loss = loss - (p0 * z.log_softmax(1)).sum()
            return loss

        g_aug = self._gradient(consistency_loss)

        ctx = ArmContext(g_hat, self._g_self, g_aug, m, self.lr, self.mask_gen)
        preds, confs, coss = [], [], []
        with torch.no_grad():
            for arm in self.arms:
                self.model.reset_parameters()
                d = arm.delta(ctx)
                self._apply(d, B)
                conf, pred = self.model(x).float().softmax(1).max(1)
                preds.append(pred.cpu().numpy().astype(np.int16))
                confs.append(conf.cpu().numpy().astype(np.float16))
                coss.append(_cos(d, g_ce).cpu().numpy().astype(np.float16))
            L = self.log
            L['pred'].append(np.stack(preds, 1)); L['conf'].append(np.stack(confs, 1)); L['cos_ce'].append(np.stack(coss, 1))
            for key, a, b in (('cos_hat_aug', g_hat, g_aug), ('cos_hat_self', g_hat, self._g_self),
                              ('cos_hat_ce', g_hat, g_ce), ('cos_aug_ce', g_aug, g_ce),
                              ('cos_self_ce', self._g_self, g_ce), ('cos_m_ce', m.expand_as(g_ce), g_ce)):
                L[key].append(_cos(a, b).cpu().numpy().astype(np.float32))
            L['agree_aug_frac'].append((g_hat.sign() == g_aug.sign()).float().mean(1).cpu().numpy())
            L['agree_self_frac'].append((g_hat.sign() == self._g_self.sign()).float().mean(1).cpu().numpy())
            L['label'].append(y.cpu().numpy().astype(np.int16))

            batch_sum = g_hat.sum(0)                                  # causal: m for the NEXT batch
            self.total = batch_sum if self.total is None else self.total + batch_sum
            self.count += B

            # Ramen's own step, from theta_0 with g_hat in .grad (our backward passes overwrote it)
            # (reset_parameters clears recent_B, so set_by_sample_grad would address all max_batch_size rows and fail
            # on a short last batch; write the first B rows directly, same values)
            self.model.reset_parameters()
            idx = 0
            for p in self.params:
                n = p.shape[1]
                p.grad[:B].copy_(g_hat[:, idx:idx + n])
                idx += n
        self._ramen_step()

    def save_log(self, prefix):
        """Called by RamenExperiment.run after the stream; rows are in the run's record order."""
        out = {k: np.concatenate(v) for k, v in self.log.items()}
        np.savez(f'{prefix}_agg.npz', arms=np.array([a.label for a in self.arms]), grad_dim=self.grad_dim,
                 n_views=self.n_views, **out)
