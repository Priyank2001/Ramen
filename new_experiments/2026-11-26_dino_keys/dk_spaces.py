"""
Embedding spaces in which Ramen measures "how close" a cached entry is to the query.

Ramen uses the CLIP image feature for two things: picking the top-k entries of each queue (search) and the
distance weight exp(-beta * d) on each retrieved gradient (weight). A KeySpace turns a batch into the
L2-normalised vectors those distances are computed in.

    clip = ClipKeySpace()                                    # the CLIP feature Ramen already computed
    dino = DinoV2KeySpace('dinov2_vitb14', device='cuda')    # frozen DINOv2 CLS token, ImageNet normalisation
    keys = dino.embed(x, clip_feats)                         # (B, 768) fp16, unit norm

Both take the CLIP-preprocessed batch (Resize 224 bicubic, CenterCrop 224, CLIP mean/std), so DINO sees exactly the
same crop; DinoV2KeySpace only swaps the CLIP normalisation for ImageNet's.
"""
import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class KeySpace:
    name = 'base'
    dim = None

    def embed(self, x, clip_feats):
        """x: CLIP-preprocessed images (B, 3, 224, 224); clip_feats: Ramen's normalised CLIP features (B, 512)."""
        raise NotImplementedError


class ClipKeySpace(KeySpace):
    """Ramen's own space: the (already normalised) CLIP feature of the unadapted model."""
    name = 'clip'

    def __init__(self, dim):
        self.dim = dim

    def embed(self, x, clip_feats):
        return clip_feats


class DinoV2KeySpace(KeySpace):
    """Frozen DINOv2 backbone; key = L2-normalised CLS token (the output of the hub model's forward)."""

    def __init__(self, arch='dinov2_vitb14', device='cuda'):
        self.name = arch
        self.device = torch.device(device)
        self.model = torch.hub.load('facebookresearch/dinov2', arch, trust_repo=True).to(self.device).eval()
        self.model.requires_grad_(False)
        self.dim = self.model.embed_dim
        clip_mean, clip_std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in (CLIP_MEAN, CLIP_STD))
        in_mean, in_std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
        # x_dino = (x_clip * clip_std + clip_mean - in_mean) / in_std, folded into one affine map
        self.scale = clip_std / in_std
        self.shift = (clip_mean - in_mean) / in_std

    @torch.no_grad()
    def embed(self, x, clip_feats=None):
        x = x.to(self.device, torch.float32) * self.scale + self.shift
        return F.normalize(self.model(x).float(), dim=1).half()
