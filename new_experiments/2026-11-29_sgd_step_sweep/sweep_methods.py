"""
Ramen that, besides its own prediction, predicts every batch once per (update rule, step size) arm.

Ramen's memory holds zero-shot features and zero-shot gradients filed under the zero-shot prediction, so the step
never feeds back into the memory: the aggregated gradient g_hat_i is the same for every arm, and one pass over the
stream gives every arm's exact predictions.

    method = RamenUpdateSweep(clip, datasets, args)   # args.config = Ramen.yaml + {'arms': [('grad', 1e-3), ...]}
    logits = method(x)                                # Ramen's own logits, unchanged
    method.save_log(prefix)                           # <prefix>_sweep.npz: per-arm preds/conf, |g_hat| statistics

Nothing in Ramen.forward is copied: the method wraps the model's step_and_zero_grad (called by Ramen.forward right
after the aggregated gradient is set), runs the sweep there from theta_0, then takes Ramen's own SignSGD step.
"""
import numpy as np
import torch

from methods.Ramen import Ramen  # src/ is on the path once ramen_analysis is imported
from models.ModelForBySampleTTA import BySampleBatchNorm, BySampleLayerNorm


# ---------------------------------------------------------------------------- update rules (strategy objects)
class UpdateRule:
    """Direction d(g) of one step theta = theta_0 - eta * d(g)."""
    name = None

    def direction(self, grad):
        raise NotImplementedError


class SignRule(UpdateRule):
    """Ramen's SignSGD: every adapted number moves by exactly eta."""
    name = 'sign'

    def direction(self, grad):
        return grad.sign()


class GradientRule(UpdateRule):
    """Plain SGD: each adapted number moves by eta * g_hat (its size now matters, not only its sign)."""
    name = 'grad'

    def direction(self, grad):
        return grad


RULES = {r.name: r for r in (SignRule, GradientRule)}


class Arm:
    """One (rule, eta) setting; applies its step to the first B per-sample parameter rows."""

    def __init__(self, rule, eta):
        self.rule, self.eta = RULES[rule](), float(eta)

    @property
    def label(self):
        return f'{self.rule.name}_{self.eta:g}'

    @torch.no_grad()
    def apply(self, params, B):
        """params: per-sample affine tensors already at theta_0, .grad holding g_hat. Returns #numbers that moved."""
        moved = 0
        for p in params:
            before = p[:B].clone()
            # fp32 arithmetic, one rounding to the parameter dtype: the same as SignSGD's p.add_(sign, alpha=-lr)
            p[:B] = (p[:B].float() - self.eta * self.rule.direction(p.grad[:B].float())).to(p.dtype)
            moved += int((p[:B] != before).sum())
        return moved


# ---------------------------------------------------------------------------- the method
class RamenUpdateSweep(Ramen):
    """Ramen + one extra prediction per arm. Returned logits are Ramen's (config key 'arms' lists the sweep)."""

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.arms = [Arm(r, e) for r, e in self.cfg['arms']]
        self.params = [p for m in self.model.model.modules() if isinstance(m, (BySampleLayerNorm, BySampleBatchNorm))
                       for p in (m.weight_by_sample, m.bias_by_sample)]
        self._ramen_step = self.model.step_and_zero_grad
        self.model.step_and_zero_grad = self._sweep_then_step
        self._x = None
        self.log = {'pred': [], 'conf': [], 'g_l2': [], 'g_absmean': [], 'g_absmax': [], 'moved_frac': []}

    def forward(self, x):
        self._x = x
        return super().forward(x)

    @torch.no_grad()
    def _sweep_then_step(self):
        x, B = self._x, self._x.shape[0]
        g = self.model.get_by_sample_grad().float()   # (B, D): g_hat, set by Ramen.forward
        self.log['g_l2'].append(g.norm(dim=1).cpu().numpy())
        self.log['g_absmean'].append(g.abs().mean(dim=1).cpu().numpy())
        self.log['g_absmax'].append(g.abs().amax(dim=1).cpu().numpy())

        preds, confs, moved = [], [], []
        for arm in self.arms:
            self.model.reset_parameters()                      # theta_0 for every sample
            moved.append(arm.apply(self.params, B) / (B * self.grad_dim))
            conf, pred = self.model(x).float().softmax(dim=1).max(dim=1)
            preds.append(pred.cpu().numpy().astype(np.int16))
            confs.append(conf.cpu().numpy().astype(np.float16))
        self.log['pred'].append(np.stack(preds, axis=1))      # (B, arms)
        self.log['conf'].append(np.stack(confs, axis=1))
        self.log['moved_frac'].append(np.array(moved))         # (arms,) share of adapted numbers that changed

        self.model.reset_parameters()                          # Ramen's own step starts from theta_0, as before
        self._ramen_step()

    def save_log(self, prefix):
        """Called by RamenExperiment.run after the stream; rows are in the same order as the run's DataFrame."""
        np.savez(f'{prefix}_sweep.npz',
                 arms=np.array([a.label for a in self.arms]),
                 rule=np.array([a.rule.name for a in self.arms]),
                 eta=np.array([a.eta for a in self.arms]),
                 pred=np.concatenate(self.log['pred']), conf=np.concatenate(self.log['conf']),
                 g_l2=np.concatenate(self.log['g_l2']), g_absmean=np.concatenate(self.log['g_absmean']),
                 g_absmax=np.concatenate(self.log['g_absmax']), moved_frac=np.stack(self.log['moved_frac']),
                 grad_dim=self.grad_dim)
