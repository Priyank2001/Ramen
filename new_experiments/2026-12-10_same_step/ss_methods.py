"""
Ramen that also predicts every batch once per *step arm*, from theta_0, before taking its own step.
The memory is written and read exactly as in Ramen, so g_hat_i is Ramen's; only the parameter change differs.

    method = RamenSameStep(clip, datasets, args)     # args.config = Ramen.yaml (+ 'random_seed')
    logits = method(x)                               # Ramen's own logits, unchanged
    method.save_log(prefix)                          # <prefix>_p0.npy and <prefix>_p_<arm>.npy, (N, C) float32

Arms (README): ramen = sign(g_hat_i); batch_mean = sign(mean_b g_hat_b) for every image of the batch;
shuffled = sign(g_hat_{i-1 mod B}); random = sign(xi_i), xi ~ N(0, I). All steps have size lr per coordinate.
No labels are used. Nothing in Ramen.forward is copied: step_and_zero_grad is replaced by a hook that predicts the arms
from theta_0, restores g_hat in .grad, then takes Ramen's own step.
"""
import numpy as np
import torch

from methods.Ramen import Ramen  # src/ is on the path once ramen_analysis is imported
from models.ModelForBySampleTTA import BySampleBatchNorm, BySampleLayerNorm


class StepArm:
    """direction(g_hat) -> (B, D) vector whose sign is stepped on."""
    name = None

    def direction(self, g_hat):
        raise NotImplementedError


class RamenStep(StepArm):
    name = 'ramen'

    def direction(self, g_hat):
        return g_hat


class BatchMeanStep(StepArm):
    name = 'batch_mean'

    def direction(self, g_hat):
        return g_hat.mean(0, keepdim=True).expand_as(g_hat)


class ShuffledStep(StepArm):
    name = 'shuffled'

    def direction(self, g_hat):
        return torch.roll(g_hat, shifts=1, dims=0)  # image i gets the step retrieved for image i - 1


class RandomStep(StepArm):
    name = 'random'

    def __init__(self, seed=0):
        self.gen = torch.Generator().manual_seed(seed)

    def direction(self, g_hat):
        return torch.randn(g_hat.shape, generator=self.gen).to(g_hat.device)


class RamenSameStep(Ramen):
    """Ramen + one softmax per step arm (and the zero-shot softmax). Returned logits are Ramen's."""

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.lr = float(self.cfg['lr'])
        self.arms = [RamenStep(), BatchMeanStep(), ShuffledStep(), RandomStep(int(self.cfg.get('random_seed', 0)))]
        self.params = [p for mod in self.model.model.modules() if isinstance(mod, (BySampleLayerNorm, BySampleBatchNorm))
                       for p in (mod.weight_by_sample, mod.bias_by_sample)]
        self._ramen_step = self.model.step_and_zero_grad
        self.model.step_and_zero_grad = self._arms_then_step
        self._x = None
        self.log = {k: [] for k in ['p0'] + [a.name for a in self.arms]}

    def forward(self, x):
        self._x = x
        return super().forward(x)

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
        x, B = self._x, self._x.shape[0]
        g_hat = self.model.get_by_sample_grad().float().clone()   # set by Ramen.forward from the memory
        with torch.no_grad():
            self.log['p0'].append(self.model(x).float().softmax(1).cpu().numpy())   # theta_0: Ramen has not stepped
            for arm in self.arms:
                self.model.reset_parameters()
                self._apply(self.lr * arm.direction(g_hat).sign(), B)
                self.log[arm.name].append(self.model(x).float().softmax(1).cpu().numpy())
            # Ramen's own step from theta_0 with g_hat in .grad (as in 2026-11-30 agg_methods: reset_parameters
            # clears recent_B, so the first B gradient rows are written directly)
            self.model.reset_parameters()
            idx = 0
            for p in self.params:
                n = p.shape[1]
                p.grad[:B].copy_(g_hat[:, idx:idx + n])
                idx += n
        self._ramen_step()

    def save_log(self, prefix):
        """Called by RamenExperiment.run after the stream; rows are in stream order."""
        for k, v in self.log.items():
            np.save(f'{prefix}_p_{k}.npy' if k != 'p0' else f'{prefix}_p0.npy', np.concatenate(v))
