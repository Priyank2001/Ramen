"""
Post-hoc check (after seeing the gallery): are the relevance maps dominated by high-norm "artifact" patch tokens
(Darcet et al. 2023, "Vision Transformers Need Registers")? On a random sample of images, per layer:
  - outlier patches: patch tokens whose norm is > 3x the median patch-token norm of the same image at that layer
  - share of patches that are outliers, share of the CLS token's attention (mean over heads) that goes to them
  - at the last layer: share of each image's top-20 relevance patches (top ~10%) that are outliers, and share of the
    relevance mass they carry (both relevance maps come from extract.py)

    CUDA_VISIBLE_DEVICES=1 python artifact_tokens.py   # writes OUT/artifact_tokens.csv, OUT/artifact_counts_{inc,clean}.npz (~1 min)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clip  # noqa: E402

from extract import TEXT_HEAD, Images  # noqa: E402
from pairs import OUT, clean_rows, corrupted_rows  # noqa: E402
from vit import ViTInspector  # noqa: E402

N_SAMPLE, RATIO, TOP = 2000, 3.0, 20


@torch.no_grad()
def token_stats(vi, x):
    """Per layer: patch-token norms (B, 196) and the CLS row of the head-averaged attention over patches (B, 196)."""
    x = vi._embed(x)
    norms, cls_att = [], []
    for blk in vi.blocks:
        x, a = vi._block(blk, x)
        norms.append(x[:, 1:].float().norm(dim=-1))
        cls_att.append(a[:, :, 0, 1:].float().mean(1))
    return torch.stack(norms, 1), torch.stack(cls_att, 1)        # (B, 12, 196) each


def run(which, idx, model, preprocess, vi):
    rows = corrupted_rows() if which == 'inc' else clean_rows()
    rel = np.load(os.path.join(OUT, f'{which}_rel_pred.npy'), mmap_mode='r')
    loader = torch.utils.data.DataLoader(Images(rows.path.values[idx], rows.label.values[idx], preprocess),
                                         batch_size=100, num_workers=16)
    N, A = [], []
    for x, _, _ in loader:
        n, a = token_stats(vi, x.cuda())
        N.append(n.cpu().numpy()), A.append(a.cpu().numpy())
    N, A = np.concatenate(N), np.concatenate(A)
    out = N > RATIO * np.median(N, axis=2, keepdims=True)         # (n, 12, 196)
    np.savez(os.path.join(OUT, f'artifact_counts_{which}.npz'), idx=idx, outliers=out.sum(2),
             cls_att_on_outliers=(A * out).sum(2))                 # per image and layer
    R = np.clip(np.asarray(rel[idx], dtype=np.float32), 0, None)
    top = np.argsort(-R, axis=1)[:, :TOP]
    res = []
    for l in range(12):
        o = out[:, l]
        res.append(dict(images=which, layer=l + 1, outlier_patches_per_image=float(o.sum(1).mean()),
                        images_with_outliers_pct=100 * float((o.sum(1) > 0).mean()),
                        cls_attention_on_outliers_pct=100 * float((A[:, l] * o).sum(1).mean()),
                        top20_relevance_patches_outlier_pct=100 * float(np.take_along_axis(o, top, 1).mean()),
                        relevance_mass_on_outliers_pct=100 * float(((R * o).sum(1) / np.maximum(R.sum(1), 1e-12)).mean())))
    return res


def main():
    model, preprocess = clip.load('ViT-B/16', device='cuda')
    W = torch.tensor(np.load(TEXT_HEAD), dtype=torch.float16, device='cuda')
    vi = ViTInspector(model.visual, W / W.norm(dim=1, keepdim=True))
    rng = np.random.default_rng(0)
    inc = np.sort(rng.choice(75000, N_SAMPLE, replace=False))
    cln = np.sort(rng.choice(50000, N_SAMPLE, replace=False))
    t = pd.DataFrame(run('inc', inc, model, preprocess, vi) + run('clean', cln, model, preprocess, vi))
    t.to_csv(os.path.join(OUT, 'artifact_tokens.csv'), index=False)
    pd.set_option('display.width', 200)
    print(t.round(2).to_string())


if __name__ == '__main__':
    main()
