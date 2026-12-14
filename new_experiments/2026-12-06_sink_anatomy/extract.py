"""
One GPU pass per image set: logit-lens features per layer, relevance maps, patch-dropping features. Writes .npy files to
new_experiments/results/sink_anatomy/<set>_*.npy, rows in the order of pairs.corrupted_rows() / pairs.clean_rows().

    CUDA_VISIBLE_DEVICES=1 python extract.py inc   --limit 512    # smoke: sanity checks on 512 rows, writes nothing
    CUDA_VISIBLE_DEVICES=1 setsid nohup python extract.py inc   > logs/extract_inc.log 2>&1 < /dev/null &
    CUDA_VISIBLE_DEVICES=2 setsid nohup python extract.py clean > logs/extract_clean.log 2>&1 < /dev/null &

Arrays per set (N rows):
  cls, patch_mean   (N, 12, 512) fp16   logit lens of the CLS token / mean patch token after each block (normalised)
  rel_pred, rel_true (N, 196) fp32       relevance for the zero-shot predicted class / the true class (fp32 model)
  drop_rel, drop_rand (N, 512) fp16      final feature with the 39 (20%) patches most relevant to the predicted class
                                         removed / 39 random patches removed (fixed generator, seed 0)
Features and patch dropping use the fp16 model, as Ramen's NoAdapt does; relevance uses an fp32 copy (fp16 gradients
through 12 softmaxes underflow).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clip  # noqa: E402

from pairs import OUT, RESULTS, clean_rows, corrupted_rows  # noqa: E402
from vit import ViTInspector  # noqa: E402

TEXT_HEAD = os.path.join(os.path.dirname(HERE), '2026-11-21_hubness', 'results', 'ImageNetC5K_text_features.npy')
N_DROP = 39  # 20% of 196 patches


class Images(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.t = list(paths), np.asarray(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.t(Image.open(self.paths[i]).convert('RGB')), int(self.labels[i]), i


def cached_predictions(which, rows):
    if which == 'inc':
        return pd.read_pickle(os.path.join(RESULTS, 'ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s0_NoAdapt.pkl')).pred.values
    df = pd.read_pickle(os.path.join(RESULTS, 'VLMB_ImageNet_clip_vitbase16_mixed_nall_bs100_s0_NoAdapt.pkl'))
    return pd.Series(df.pred.values, index=df.sample_idx.values).loc[np.arange(len(rows))].values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['inc', 'clean'])
    ap.add_argument('--limit', type=int, default=None, help='smoke test on the first N rows; nothing is written')
    ap.add_argument('--bs', type=int, default=64)
    args = ap.parse_args()
    dev = 'cuda'

    rows = corrupted_rows() if args.which == 'inc' else clean_rows()
    if args.limit:
        rows = rows.iloc[:args.limit]
    N = len(rows)
    m16, preprocess = clip.load('ViT-B/16', device=dev)
    m32, _ = clip.load('ViT-B/16', device=dev, jit=False)
    m32 = m32.float().eval()
    W = torch.tensor(np.load(TEXT_HEAD), dtype=torch.float32, device=dev)
    W = W / W.norm(dim=1, keepdim=True)
    vi16, vi32 = ViTInspector(m16.visual, W.half()), ViTInspector(m32.visual, W)

    store = dict(cls=np.zeros((N, 12, 512), np.float16), patch_mean=np.zeros((N, 12, 512), np.float16),
                 rel_pred=np.zeros((N, 196), np.float32), rel_true=np.zeros((N, 196), np.float32),
                 drop_rel=np.zeros((N, 512), np.float16), drop_rand=np.zeros((N, 512), np.float16))
    gen = torch.Generator(device=dev).manual_seed(0)
    loader = DataLoader(Images(rows.path, rows.label, preprocess), batch_size=args.bs, num_workers=16, pin_memory=True)
    t0, max_diff = time.time(), 0.0
    for b, (x, y, idx) in enumerate(loader):
        x, y, idx = x.to(dev), y.to(dev), idx.numpy()
        out = vi16.layers(x)
        pred = (out['cls'][:, -1].float() @ W.T).argmax(1)
        rel_pred, rel_true = vi32.relevance(x.float(), [pred, y])
        top = rel_pred.argsort(dim=1, descending=True)[:, :N_DROP]
        rnd = torch.rand(x.shape[0], 196, generator=gen, device=dev).argsort(dim=1)[:, :N_DROP]
        store['cls'][idx] = out['cls'].cpu().numpy()
        store['patch_mean'][idx] = out['patch_mean'].cpu().numpy()
        store['rel_pred'][idx] = rel_pred.cpu().numpy()
        store['rel_true'][idx] = rel_true.cpu().numpy()
        store['drop_rel'][idx] = vi16.features(x, drop=top).cpu().numpy()
        store['drop_rand'][idx] = vi16.features(x, drop=rnd).cpu().numpy()
        if b < 2:
            max_diff = max(max_diff, vi16.check(x))
            same0 = (vi16.features(x).float() @ W.T).argmax(1).eq(pred).float().mean().item()
            print(f'batch {b}: manual vs model.visual max|diff| {max_diff:.2e}; drop-0 == zero-shot: {same0:.4f}; '
                  f'rel_pred sums > 0: {(rel_pred.sum(1) > 0).float().mean().item():.4f}', flush=True)
        if b % 100 == 0:
            print(f'{min((b + 1) * args.bs, N):,}/{N:,} rows, {time.time() - t0:.0f}s', flush=True)

    z = store['cls'][:, -1].astype(np.float32) @ W.cpu().numpy().T
    diff = z.argmax(1) != cached_predictions(args.which, rows)[:N]
    top2 = np.sort(z[diff], axis=1)[:, -2:]
    gap = 100 * (top2[:, 1] - top2[:, 0]).max() if diff.any() else 0.0
    print(f'layer-12 argmax vs cached NoAdapt prediction: {100 * (1 - diff.mean()):.2f}% of {N:,}; '
          f'{diff.sum()} differ, largest top-2 gap among them {gap:.3f} logit units', flush=True)
    if args.limit:
        print('smoke run: nothing written')
        return
    os.makedirs(OUT, exist_ok=True)
    for k, a in store.items():
        np.save(os.path.join(OUT, f'{args.which}_{k}.npy'), a)
    print(f'wrote {len(store)} arrays to {OUT} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
