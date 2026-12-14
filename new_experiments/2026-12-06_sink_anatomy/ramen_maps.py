"""
Relevance maps of Ramen's adapted encoder for the images captured by ramen_capture.py (fixed / broken / unchanged).
For each image, four maps (Chefer relevance, fp32), so that the change can be split into "encoder changed" and
"class changed":
    m0_zs  zero-shot encoder, zero-shot class          m1_zs  Ramen's adapted encoder, zero-shot class
    m0_r   zero-shot encoder, Ramen's class            m1_r   Ramen's adapted encoder, Ramen's class
Adapted encoder = CLIP ViT-B/16 with that image's 26 LayerNorm (weight, bias) set to Ramen's per-image values.

    CUDA_VISIBLE_DEVICES=2 python ramen_maps.py        # ~2 min; writes OUT/ramen_maps.npz
Sanity (printed): the adapted fp32 encoder's argmax vs Ramen's cached prediction; m0_zs vs extract.py's rel_pred.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clip  # noqa: E402

from extract import TEXT_HEAD  # noqa: E402
from pairs import NOADAPT, OUT, corrupted_rows  # noqa: E402
from ramen_capture import RAMEN  # noqa: E402
from vit import ViTInspector  # noqa: E402


def main():
    cap = np.load(os.path.join(OUT, 'ramen_capture.npz'))
    pos, names = cap['position'], [str(n) for n in cap['names']]
    CW, CB = cap['weight'].astype(np.float32), cap['bias'].astype(np.float32)  # read once (npz re-reads on each access)
    rows = corrupted_rows()
    pz, pr = pd.read_pickle(NOADAPT).pred.values[pos], pd.read_pickle(RAMEN).pred.values[pos]
    model, preprocess = clip.load('ViT-B/16', device='cuda', jit=False)
    model = model.float().eval()
    W = torch.tensor(np.load(TEXT_HEAD), dtype=torch.float32, device='cuda')
    W = W / W.norm(dim=1, keepdim=True)
    vi = ViTInspector(model.visual, W)
    mods = dict(model.visual.named_modules())
    norms = [mods[n] for n in names]
    orig = [(m.weight.data.clone(), m.bias.data.clone()) for m in norms]

    def set_norms(i=None):
        for j, m in enumerate(norms):
            if i is None:
                m.weight.data.copy_(orig[j][0]), m.bias.data.copy_(orig[j][1])
            else:
                m.weight.data.copy_(torch.from_numpy(CW[i, j]))
                m.bias.data.copy_(torch.from_numpy(CB[i, j]))

    n = len(pos)
    out = {k: np.zeros((n, 196), np.float32) for k in ('m0_zs', 'm0_r', 'm1_zs', 'm1_r')}
    pred1, cos01, gap1 = np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i in range(n):
        x = preprocess(Image.open(rows.path.values[pos[i]]).convert('RGB'))[None].cuda()
        tz, tr = torch.tensor([pz[i]], device='cuda'), torch.tensor([pr[i]], device='cuda')
        set_norms()
        z0 = vi.features(x)
        out['m0_zs'][i], out['m0_r'][i] = [r[0].cpu().numpy() for r in vi.relevance(x, [tz, tr])]
        set_norms(i)
        z1 = vi.features(x)
        s = (z1 @ W.T)[0]
        pred1[i] = s.argmax().item()
        top2 = s.topk(2).values
        gap1[i] = 100 * (top2[0] - top2[1]).item()
        cos01[i] = (z0 * z1).sum().item()
        out['m1_zs'][i], out['m1_r'][i] = [r[0].cpu().numpy() for r in vi.relevance(x, [tz, tr])]
    set_norms()
    print('done', n, flush=True)
    agree = pred1 == pr
    print(f'adapted fp32 encoder argmax == cached Ramen prediction: {agree.sum()} of {n} ({agree.mean():.2%}); '
          f'largest top-2 gap among disagreements: {gap1[~agree].max() if (~agree).any() else 0:.3f} logit units')
    # extract.py's rel_pred used the class from its own fp16 features; it differs from the cached NoAdapt class on fp16 ties
    ref = np.load(os.path.join(OUT, 'inc_rel_pred.npy'), mmap_mode='r')[pos]
    z16 = np.load(os.path.join(OUT, 'inc_cls.npy'), mmap_mode='r')[pos, -1].astype(np.float32) @ W.cpu().numpy().T
    same = z16.argmax(1) == pz
    rel = np.abs(out['m0_zs'] - ref).max(1) / np.abs(ref).max(1)
    print(f'm0_zs vs extract.py rel_pred, same class ({same.sum()} of {n}): largest per-image max|diff|/max {rel[same].max():.1e}; '
          f'{(~same).sum()} images whose cached zero-shot class is an fp16 tie use the cached class here')
    np.savez(os.path.join(OUT, 'ramen_maps.npz'), position=pos, category=cap['category'], pred_zs=pz, pred_ramen=pr,
             pred_adapted_fp32=pred1, cos_feature_change=cos01, **out)
    print('wrote ramen_maps.npz')


if __name__ == '__main__':
    main()
