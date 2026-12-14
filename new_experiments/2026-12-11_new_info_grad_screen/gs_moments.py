"""Clean source ViT block moment extractor and differentiable local/single moment-alignment losses (FOA-style).

Zero test labels, zero classification head W. Extracts reference moments (CLS mean/std, spatial patch mean/std)
at every ViT resblock l = 0..11 on 5,000 unlabeled clean ImageNet val images once per CLIP backbone, caches them
in `clean_moments/<model>.npz`, and computes differentiable single-image and local-neighborhood moment losses.
"""
import csv
import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class BlockActivationRecorder:
    """Forward hooks on CLIP visual.transformer.resblocks[0..11] + visual.ln_post capturing differentiable tokens.

    In OpenAI CLIP ViT, each resblock outputs shape (L_seq, B, D_width), where token 0 is CLS and 1: are patches;
    ln_post outputs shape (B, D_width) for the final CLS token.
    """

    def __init__(self, clip_visual):
        self.resblocks = list(clip_visual.transformer.resblocks)
        self.ln_post = clip_visual.ln_post
        self.n_blocks = len(self.resblocks)
        self.outputs = [None] * self.n_blocks
        self.ln_post_out = None
        self._handles = []

    def __enter__(self):
        self.outputs = [None] * self.n_blocks
        self.ln_post_out = None
        for idx, blk in enumerate(self.resblocks):
            def _make_hook(i):
                def _hook(_mod, _inp, out):
                    self.outputs[i] = out
                return _hook
            self._handles.append(blk.register_forward_hook(_make_hook(idx)))

        def _ln_post_hook(_mod, _inp, out):
            self.ln_post_out = out

        self._handles.append(self.ln_post.register_forward_hook(_ln_post_hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def stats_per_block(self, eps=1e-6):
        """Return lists: cls (13 items of (B, W), blocks 0..11 + ln_post), patch_mean (12), patch_std (12)."""
        cls_list, pm_list, ps_list = [], [], []
        for out in self.outputs:
            tok = out.permute(1, 0, 2).float()
            c_tok = tok[:, 0, :]
            patches = tok[:, 1:, :]
            pm = patches.mean(dim=1)
            ps = (patches.var(dim=1, unbiased=False) + eps).sqrt()
            cls_list.append(c_tok)
            pm_list.append(pm)
            ps_list.append(ps)
        cls_list.append(self.ln_post_out.float())
        return cls_list, pm_list, ps_list


class _CleanImageNetSubset(Dataset):
    def __init__(self, data_root, n_images=5000, seed=0):
        base = os.path.join(data_root, 'imagenet')
        with open(os.path.join(base, 'labels.csv')) as f:
            all_paths = [os.path.join(base, 'val', r['path']) for r in csv.DictReader(f)]
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(all_paths), size=min(n_images, len(all_paths)), replace=False)
        idx.sort()
        self.paths = [all_paths[i] for i in idx]
        self.tf = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(CLIP_MEAN, CLIP_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert('RGB'))


@torch.no_grad()
def get_or_compute_clean_moments(model_name, by_sample_model, data_root, cache_dir, n_images=5000, device='cuda'):
    """Load or compute clean ImageNet val reference moments (zero labels used)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f'{model_name}_clean_n{n_images}.npz')
    if os.path.exists(path):
        d = np.load(path)
        return {k: torch.from_numpy(d[k]).to(device, dtype=torch.float32) for k in d.files}

    ds = _CleanImageNetSubset(data_root, n_images=n_images, seed=0)
    loader = DataLoader(ds, batch_size=100, shuffle=False, num_workers=8)
    visual = by_sample_model.model

    all_cls, all_pm, all_ps = None, None, None
    with BlockActivationRecorder(visual) as rec:
        for x in loader:
            x = x.to(device)
            _ = by_sample_model.featurize(x)
            c_l, pm_l, ps_l = rec.stats_per_block()
            c_st = torch.stack(c_l, dim=0).cpu()   # (12, B, W)
            pm_st = torch.stack(pm_l, dim=0).cpu()
            ps_st = torch.stack(ps_l, dim=0).cpu()
            if all_cls is None:
                all_cls, all_pm, all_ps = [c_st], [pm_st], [ps_st]
            else:
                all_cls.append(c_st)
                all_pm.append(pm_st)
                all_ps.append(ps_st)

    C = torch.cat(all_cls, dim=1)   # (12, N, W)
    PM = torch.cat(all_pm, dim=1)
    PS = torch.cat(all_ps, dim=1)

    stats = dict(
        cls_mean=C.mean(dim=1).numpy().astype(np.float32),
        cls_std=(C.var(dim=1, unbiased=False) + 1e-6).sqrt().numpy().astype(np.float32),
        pat_mean=PM.mean(dim=1).numpy().astype(np.float32),
        pat_std=PS.mean(dim=1).numpy().astype(np.float32),
    )
    np.savez_compressed(path, **stats)
    print(f'Computed & cached clean source moments: {path}', flush=True)
    return {k: torch.from_numpy(v).to(device, dtype=torch.float32) for k, v in stats.items()}


class CausalActivationBuffer:
    """Ring buffer of recent detached test features z_j and block CLS tokens c_{j,l} for local moment estimation."""

    def __init__(self, capacity, feat_dim, n_blocks, width, device):
        self.capacity = capacity
        self.device = device
        self.feats = torch.zeros((capacity, feat_dim), device=device, dtype=torch.float32)
        self.cls_tokens = torch.zeros((n_blocks, capacity, width), device=device, dtype=torch.float32)
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add_batch(self, z_batch, cls_list):
        B = z_batch.shape[0]
        c_stack = torch.stack([c.detach().float() for c in cls_list], dim=0)  # (12, B, W)
        z_det = z_batch.detach().float()
        for i in range(B):
            self.feats[self.ptr] = z_det[i]
            self.cls_tokens[:, self.ptr, :] = c_stack[:, i, :]
            self.ptr = (self.ptr + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1

    def losses(self, z_live, cls_list, pm_list, ps_list, clean_stats, k_neighbors=31, eps=1e-6):
        """Compute summed scalar losses (for by-sample backward) for mom_single and mom_local."""
        n_cls = len(cls_list)   # 13 (12 blocks + ln_post)
        n_pat = len(pm_list)    # 12
        B = z_live.shape[0]

        # 1. Single-image multi-layer token moment loss
        loss_single = 0.0
        for l in range(n_cls):
            cm = clean_stats['cls_mean'][l].unsqueeze(0)
            loss_single = loss_single + (cls_list[l] - cm).pow(2).sum()
        for l in range(n_pat):
            pm = clean_stats['pat_mean'][l].unsqueeze(0)
            ps = clean_stats['pat_std'][l].unsqueeze(0)
            loss_single = loss_single + (pm_list[l] - pm).pow(2).sum() + (ps_list[l] - ps).pow(2).sum()

        # 2. Local-neighborhood FOA CLS distribution moment loss + spatial patch moments
        with torch.no_grad():
            z_det = z_live.detach().float()
            c_det = torch.stack([c.detach().float() for c in cls_list], dim=0)  # (13, B, W)
            if self.size > 0:
                pool_z = torch.cat([self.feats[:self.size], z_det], dim=0)
                pool_c = torch.cat([self.cls_tokens[:, :self.size, :], c_det], dim=1)
                self_offset = self.size
            else:
                pool_z = z_det
                pool_c = c_det
                self_offset = 0

            sim = z_det @ pool_z.T
            for b in range(B):
                sim[b, self_offset + b] = -2.0
            k_eff = min(k_neighbors, pool_z.shape[0] - 1)
            _, nbr_idx = torch.topk(sim, k=k_eff, dim=1, largest=True)

        M1 = float(k_eff + 1)
        loss_local = 0.0
        for l in range(n_cls):
            cm = clean_stats['cls_mean'][l].unsqueeze(0)
            cs = clean_stats['cls_std'][l].unsqueeze(0)
            nbr_c = pool_c[l][nbr_idx]
            grp_mean = (cls_list[l] + nbr_c.sum(dim=1)) / M1
            diff_live = cls_list[l] - grp_mean
            diff_nbr = nbr_c - grp_mean.unsqueeze(1)
            grp_var = (diff_live.pow(2) + diff_nbr.pow(2).sum(dim=1)) / M1
            grp_std = (grp_var + eps).sqrt()
            loss_local = loss_local + M1 * (grp_mean - cm).pow(2).sum() + M1 * (grp_std - cs).pow(2).sum()
        for l in range(n_pat):
            pm = clean_stats['pat_mean'][l].unsqueeze(0)
            ps = clean_stats['pat_std'][l].unsqueeze(0)
            loss_local = loss_local + (pm_list[l] - pm).pow(2).sum() + (ps_list[l] - ps).pow(2).sum()

        return loss_single, loss_local
