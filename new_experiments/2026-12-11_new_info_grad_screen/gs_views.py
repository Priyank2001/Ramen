"""Confident multi-crop marginal target generator (TPT/DPE-style forward-only view selection).

Fixes the circularity of 2026-11-30_update_direction's `g_aug`: instead of training 2 wide crops to match
the potentially wrong single-crop prediction `sg[p(x_i)]`, runs fast fp16 forward-only zero-shot inference on
V=16 multi-scale local crops, selects the top-K (K=4, top 25%) lowest-entropy crops, and averages their
posteriors into a de-sunk target distribution `p_bar_views(x_i)`.
"""
import math
import torch
import torch.nn.functional as F


class ConfidentMultiCropTarget:
    """Deterministic seeded multi-scale cropper + confident-view marginal target builder on 224x224 tensors."""

    def __init__(self, n_views=16, keep_top=4, min_scale=0.50, max_scale=0.95, seed=0):
        self.n_views = n_views
        self.keep_top = keep_top
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.seed = seed

    @torch.no_grad()
    def _crop_view(self, x, gen):
        """Vectorized random square/near-square crop resized bicubically back to (H, W) + random horizontal flip."""
        B, C, H, W = x.shape
        scale = float(torch.empty(1).uniform_(self.min_scale, self.max_scale, generator=gen).item())
        side = max(32, int(round(H * math.sqrt(scale))))
        top = int(torch.randint(0, H - side + 1, (1,), generator=gen).item())
        left = int(torch.randint(0, W - side + 1, (1,), generator=gen).item())
        patch = x[:, :, top:top + side, left:left + side]
        resized = F.interpolate(patch, size=(H, W), mode='bicubic', align_corners=False)
        if float(torch.rand(1, generator=gen).item()) < 0.5:
            resized = torch.flip(resized, dims=[3])
        return resized

    @torch.no_grad()
    def target_probs(self, by_sample_model, x, batch_idx=0):
        """Return (B, C) float32 TPT-style confident-view marginal probabilities (view 0 = full x + 15 crops)."""
        gen = torch.Generator().manual_seed(self.seed * 100000 + batch_idx * 97 + 13)
        probs_views = []
        ents_views = []
        for v in range(self.n_views):
            xv = x if v == 0 else self._crop_view(x, gen)
            sv = by_sample_model.classify(by_sample_model.featurize(xv)).float()
            pv = F.softmax(sv, dim=1)
            hv = -(pv * pv.clamp_min(1e-12).log()).sum(dim=1)
            probs_views.append(pv)
            ents_views.append(hv)

        P = torch.stack(probs_views, dim=1)  # (B, V, C)
        H_mat = torch.stack(ents_views, dim=1)  # (B, V)
        _, best_idx = torch.topk(H_mat, k=self.keep_top, dim=1, largest=False)  # (B, keep_top)
        chosen = torch.gather(P, 1, best_idx.unsqueeze(2).expand(-1, -1, P.shape[2]))  # (B, keep_top, C)
        return chosen.mean(dim=1)  # (B, C)
