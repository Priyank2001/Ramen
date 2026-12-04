"""
Ramen with a different update *direction*: the step stays SignSGD at lr 0.01, but the gradient whose sign is taken is
built differently. No true labels are used anywhere.

Two hooks, both on the by-sample model that Ramen.forward already calls (no Ramen code is copied):
  * EntryTransform   wraps get_by_sample_grad: transforms each image's own gradient g_j before it is written to memory
                     (changes what every later query aggregates).
  * AggregateTransform wraps set_by_sample_grad: transforms the aggregated gradient g_hat_i before the sign step.
Identity for both reproduces Ramen exactly.

    method = RamenDirection(clip, datasets, args)  # args.config = Ramen.yaml + {'entry_transform': 'unit_l2'}
    logits = method(x)
"""
import torch

from methods.Ramen import Ramen  # src/ is on the path once ramen_analysis is imported
from models.ModelForBySampleTTA import BySampleBatchNorm, BySampleLayerNorm


# ---------------------------------------------------------------------------- per-entry transforms (write time)
class EntryTransform:
    """g (B, D) -> transformed g (B, D). Identity = Ramen."""

    def __init__(self, segments):
        self.segments = segments    # sizes of the per-tensor blocks of D, in get_by_sample_grad order

    def __call__(self, g):
        return g


class UnitL2Entries(EntryTransform):
    """Every memory entry gets unit L2 norm: each retrieved neighbour contributes equally, whatever its gradient size."""

    def __call__(self, g):
        g32 = g.float()
        return (g32 / g32.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(g.dtype)


class SignEntries(EntryTransform):
    """Store sign(g_j): g_hat becomes a weighted per-coordinate majority vote of the neighbours."""

    def __call__(self, g):
        return g.sign()


class LayerBalancedEntries(EntryTransform):
    """Each LayerNorm weight / bias block of g_j scaled to unit RMS: no single tensor dominates an entry."""

    def __call__(self, g):
        blocks = torch.split(g.float(), self.segments, dim=1)
        rms = [b.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12) for b in blocks]
        return torch.cat([b / r for b, r in zip(blocks, rms)], dim=1).to(g.dtype)


# ---------------------------------------------------------------------------- aggregate transforms (step time)
class AggregateTransform:
    """g_hat (B, D) -> direction whose sign is stepped along. Identity = Ramen."""

    def __call__(self, g_hat):
        return g_hat


class RunningCentred(AggregateTransform):
    """
    Subtract the mean aggregated gradient of all earlier batches: removes the component every image shares and keeps
    what is specific to this query. Causal (the current batch is added to the mean after it is used).
    """

    def __init__(self):
        self.total, self.count = None, 0

    def __call__(self, g_hat):
        g32 = g_hat.float()
        out = g32 if self.total is None else g32 - self.total / self.count
        batch_sum = g32.sum(dim=0)
        self.total = batch_sum if self.total is None else self.total + batch_sum
        self.count += g32.shape[0]
        return out.to(g_hat.dtype)


ENTRY_TRANSFORMS = {'identity': EntryTransform, 'unit_l2': UnitL2Entries, 'sign': SignEntries,
                    'layer_balanced': LayerBalancedEntries}
AGGREGATE_TRANSFORMS = {'identity': AggregateTransform, 'running_centred': RunningCentred}


# ---------------------------------------------------------------------------- the method
class RamenDirection(Ramen):
    """Ramen + entry / aggregate gradient transforms (config keys 'entry_transform', 'aggregate_transform')."""

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        segments = [n for m in self.model.model.modules() if isinstance(m, (BySampleLayerNorm, BySampleBatchNorm))
                    for n in (m.weight_by_sample.shape[1], m.bias_by_sample.shape[1])]
        assert sum(segments) == self.grad_dim
        self.entry_transform = ENTRY_TRANSFORMS[self.cfg.get('entry_transform', 'identity')](segments)
        self.aggregate_transform = AGGREGATE_TRANSFORMS[self.cfg.get('aggregate_transform', 'identity')]()

        get_grad, set_grad = self.model.get_by_sample_grad, self.model.set_by_sample_grad

        @torch.no_grad()
        def get_transformed():   # Ramen.forward writes exactly this into memory
            return self.entry_transform(get_grad())

        @torch.no_grad()
        def set_transformed(g_hat):   # Ramen.forward calls this with the aggregated gradient, then steps on its sign
            return set_grad(self.aggregate_transform(g_hat))

        self.model.get_by_sample_grad = get_transformed
        self.model.set_by_sample_grad = set_transformed
