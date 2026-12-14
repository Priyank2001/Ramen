"""
Read-only inspection of CLIP's ViT image encoder: per-layer tokens, attention maps, relevance heatmaps, patch dropping.

    import clip; model, preprocess = clip.load('ViT-B/16', device='cuda')
    vi = ViTInspector(model.visual, W)              # W: (C, 512) normalised text head on the same device
    out = vi.layers(x)                              # dict: cls (B, 12, 512) and patch_mean (B, 12, 512), logit lens, normalised
    rel = vi.relevance(x, targets)                  # (B, 196) gradient-weighted attention relevance for class targets[b]
    f = vi.features(x, drop=idx)                    # final normalised feature with the patch tokens idx (B, k) removed

The forward pass re-implements VisionTransformer.forward and ResidualAttentionBlock.forward from the `clip` package
(site-packages/clip/model.py) with the attention written out, so that the attention probabilities can be read and
differentiated. It uses the module's own weights and changes nothing; `check()` compares it with model.visual.
Relevance follows Chefer, Gur & Wolf (CVPR 2021), the rule for self-attention models: R = I, then
R <- R + mean_heads[(dA * A)^+] @ R over the 12 blocks; the map is R[CLS, patches] for the score 100 * cos(z, w_c).
"""
import torch
import torch.nn.functional as F


class ViTInspector:

    def __init__(self, visual, W):
        self.v = visual
        self.W = W
        self.blocks = list(visual.transformer.resblocks)
        self.heads = self.blocks[0].attn.num_heads

    # ------------------------------------------------------------------ forward pieces
    def _embed(self, x, drop=None):
        v = self.v
        x = v.conv1(x.type(v.conv1.weight.dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)                     # B, 196, D
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)            # B, 197, D
        if drop is not None:                                                           # remove patch tokens
            keep = torch.ones(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
            keep.scatter_(1, drop + 1, False)
            x = x[keep].reshape(x.shape[0], -1, x.shape[-1])
        return v.ln_pre(x)

    def _block(self, blk, x):
        """ResidualAttentionBlock.forward on (B, L, D), returning the attention probabilities (B, H, L, L)."""
        h = blk.ln_1(x)
        B, L, D = h.shape
        hd = D // self.heads
        q, k, val = F.linear(h, blk.attn.in_proj_weight, blk.attn.in_proj_bias).chunk(3, dim=-1)
        split = lambda t: t.reshape(B, L, self.heads, hd).transpose(1, 2)               # B, H, L, hd
        q, k, val = split(q) * hd ** -0.5, split(k), split(val)
        a = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        o = (a @ val).transpose(1, 2).reshape(B, L, D)
        x = x + blk.attn.out_proj(o)
        x = x + blk.mlp(blk.ln_2(x))
        return x, a

    def _project(self, t):
        f = self.v.ln_post(t) @ self.v.proj
        return f / f.norm(dim=-1, keepdim=True)

    # ------------------------------------------------------------------ public
    @torch.no_grad()
    def layers(self, x):
        x = self._embed(x)
        cls, pm = [], []
        for blk in self.blocks:
            x, _ = self._block(blk, x)
            cls.append(self._project(x[:, 0]))
            pm.append(self._project(x[:, 1:].mean(1)))
        return dict(cls=torch.stack(cls, 1), patch_mean=torch.stack(pm, 1))

    @torch.no_grad()
    def features(self, x, drop=None):
        x = self._embed(x, drop)
        for blk in self.blocks:
            x, _ = self._block(blk, x)
        return self._project(x[:, 0])

    def relevance(self, x, targets_list):
        """One (B, 196) relevance map per tensor of class indices in targets_list (one forward, one backward each)."""
        with torch.enable_grad():
            x = self._embed(x)
            attns = []
            for blk in self.blocks:
                x, a = self._block(blk, x)
                attns.append(a)
            z = self._project(x[:, 0])
            logits = 100 * z @ self.W.T.to(z.dtype)
            maps = []
            for i, targets in enumerate(targets_list):
                score = logits.gather(1, targets[:, None]).sum()
                grads = torch.autograd.grad(score, attns, retain_graph=i < len(targets_list) - 1)
                B, L = x.shape[0], x.shape[1]
                R = torch.eye(L, device=x.device, dtype=torch.float32).expand(B, L, L).clone()
                for a, g in zip(attns, grads):
                    cam = (g.float() * a.float()).clamp(min=0).mean(1)                  # B, L, L
                    R = R + cam @ R
                maps.append(R[:, 0, 1:].detach())
        return maps

    @torch.no_grad()
    def check(self, x):
        """Max |difference| between this forward's normalised feature and model.visual's."""
        ref = self.v(x.type(self.v.conv1.weight.dtype))
        ref = ref / ref.norm(dim=-1, keepdim=True)
        return (self.features(x).float() - ref.float()).abs().max().item()
