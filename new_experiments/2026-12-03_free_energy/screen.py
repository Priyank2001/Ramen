"""
Stage 1 screen: does a loss's per-image gradient point toward the TRUE class where zero-shot is wrong?

No memory, no stream: every quantity is computed at the zero-shot parameters theta_0 for a random sample of test
images, so the screen measures the cache VALUE a loss would store, not Ramen's aggregate.

For each image i and each loss L in fe_losses.LOSSES:
    g_L(i)   = d L(s_i) / d theta |theta_0         (by-sample LayerNorm gradient, as Ramen stores it)
    g_ce(i)  = d CE(s_i, y_i) / d theta |theta_0   ORACLE: uses the true label y_i (measurement only)
recorded:
    cos       cos(g_L(i), g_ce(i))                 > 0: a step along -g_L lowers the true-label CE (first order)
    cos_ctrl  cos(g_L(i), g_ce(i-1))               CONTROL: another image's CE gradient (shared direction only)
    agree     |g_ce|-weighted share of coordinates where sign(g_L) = sign(g_ce)
    cos_mean  cos(g_L(i), mean_b g_L(b))           how much of g_L is the direction every image in the batch shares
    norm      ||g_L(i)||
    own_pred  prediction after ONE own SignSGD step theta_0 - lr sign(g_L(i)) (per-image TTA without memory)
The 'oracle_ce' arm uses g_ce itself (its own_pred is the label-oracle step; sanity: should fix most errors).

    CUDA_VISIBLE_DEVICES=1 python screen.py DomainNet --batches 30 > logs/screen_DomainNet.log 2>&1
    python screen.py --summary          # tables + the pre-registered verdict from the saved npz files
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # new_experiments/, for ramen_analysis (puts src/ on the path)
from ramen_analysis import make_experiment  # noqa: E402

sys.path.insert(0, HERE)
from fe_losses import LOSSES  # noqa: E402

# model / num_workers of the cached NoAdapt and Ramen runs
DATASETS = {
    'DomainNet': dict(model='clip_vitbase32', num_workers=16),
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16),
    'EuroSAT': dict(model='clip_vitbase16', num_workers=16),
}
ORACLE = 'oracle_ce'
ARMS = (*LOSSES, ORACLE)
OUT_DIR = os.path.join(HERE, 'screen')

# Pre-registered 2026-12-03, before any screen run (see README "Stage 1 pass rule")
CANDIDATES = ('free_energy', 'centred_free_energy')
MIN_WRONG_GAIN = 0.10   # median cos on zs-wrong must beat entropy's by this much ...
MIN_RIGHT_COS = 0.50    # ... while staying at least this aligned on zs-right ...
MIN_DATASETS = 2        # ... on at least this many of the 3 datasets


def cosine(a, b, eps=1e-12):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(eps)


def sign_agreement(step, ref, eps=1e-12):
    w = ref.abs()
    return (w * (torch.sign(step) == torch.sign(ref)).float()).sum(1) / w.sum(1).clamp_min(eps)


class GradientScreen:
    """Computes every arm's per-image gradient and one-step prediction for a batch (model passed in)."""

    def __init__(self, model):
        self.model = model  # CLIPModelForBySampleTTA, with the cfg's optimizer (SignSGD) and lr

    def gradient(self, loss_value):
        self.model.optimizer.zero_grad()
        loss_value.backward(retain_graph=True)
        return self.model.get_by_sample_grad().float().clone()

    @torch.no_grad()
    def own_step_prediction(self, x, grad):
        """theta_0 - lr * sign(grad_i) for each image, predict, reset (one Ramen step with the image's own value)."""
        for p in self.model.model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        self.model.set_by_sample_grad(grad.to(next(self.model.model.parameters()).dtype))
        self.model.step_and_zero_grad()
        pred = self.model(x).argmax(1)
        self.model.reset_parameters()
        return pred

    def batch(self, x, y):
        logits = self.model.classify(self.model.featurize(x))
        grads = {name: self.gradient(loss(logits)) for name, loss in LOSSES.items()}
        grads[ORACLE] = self.gradient(F.cross_entropy(logits.float(), y, reduction='sum'))  # ORACLE
        self.model.optimizer.zero_grad()
        s = logits.detach().float()
        p = s.softmax(1)
        out = dict(label=y, zs_pred=s.argmax(1), p_max=p.max(1).values, p_true=p.gather(1, y[:, None]).squeeze(1))
        ce = grads[ORACLE]
        for name, g in grads.items():
            out[f'{name}/cos'] = cosine(g, ce)
            out[f'{name}/cos_ctrl'] = cosine(g, ce.roll(1, dims=0))
            out[f'{name}/agree'] = sign_agreement(g, ce)
            out[f'{name}/cos_mean'] = cosine(g, g.mean(0, keepdim=True).expand_as(g))
            out[f'{name}/norm'] = g.norm(dim=1)
        del logits
        for name, g in grads.items():
            out[f'{name}/own_pred'] = self.own_step_prediction(x, g)
        return {k: v.cpu().numpy() for k, v in out.items()}


def sample_batches(exp, n_batches, seed):
    """A seeded random sample of the whole test set (all domains), in batches of the stream's size."""
    loader = DataLoader(ConcatDataset(list(exp.datasets)), batch_size=exp.batch_size, shuffle=True,
                        num_workers=8, generator=torch.Generator().manual_seed(seed))
    for i, (x, y) in enumerate(loader):
        if i == n_batches:
            return
        yield x, y


def run(dataset, n_batches, seed):
    d = DATASETS[dataset]
    exp = make_experiment(dataset, model=d['model'], num_workers=d['num_workers'], tta_mode='mixed',
                          batch_size=100, seed=seed).load()
    method = exp.build_method('Ramen')  # repo Ramen + cfg/<dataset>/Ramen.yaml: same model wrapper, prompts, lr
    screen = GradientScreen(method.model)
    rows = []
    for b, (x, y) in enumerate(sample_batches(exp, n_batches, seed)):
        rows.append(screen.batch(x.to(exp.device), y.to(exp.device)))
        print(f'batch {b + 1}/{n_batches}', flush=True)
    res = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f'{dataset}_s{seed}_n{len(res["label"])}.npz')
    np.savez_compressed(path, **res)
    print('saved', path)


# ---------------------------------------------------------------------------------------------- summary
def load_all():
    out = {}
    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith('.npz'):
            out[f.split('_s')[0]] = dict(np.load(os.path.join(OUT_DIR, f)))
    return out


def summarise(r):
    """One row per (arm, zs right / wrong): counts and medians; own-step fixed / broken vs zero-shot."""
    zs_ok = r['zs_pred'] == r['label']
    lines = []
    for arm in ARMS:
        own_ok = r[f'{arm}/own_pred'] == r['label']
        for name, m in (('zs right', zs_ok), ('zs wrong', ~zs_ok)):
            lines.append(dict(
                arm=arm, group=name, n=int(m.sum()),
                cos=float(np.median(r[f'{arm}/cos'][m])), cos_ctrl=float(np.median(r[f'{arm}/cos_ctrl'][m])),
                agree=float(np.median(r[f'{arm}/agree'][m])), cos_mean=float(np.median(r[f'{arm}/cos_mean'][m])),
                norm=float(np.median(r[f'{arm}/norm'][m])),
                fixed=int((~zs_ok & own_ok & m).sum()), broken=int((zs_ok & ~own_ok & m).sum())))
    return lines


def verdict(all_res):
    passes = {c: [] for c in CANDIDATES}
    for ds, r in all_res.items():
        rows = {(l['arm'], l['group']): l for l in summarise(r)}
        base = rows[('entropy', 'zs wrong')]['cos']
        for c in CANDIDATES:
            w, rt = rows[(c, 'zs wrong')], rows[(c, 'zs right')]
            ok = (w['cos'] - base >= MIN_WRONG_GAIN) and (w['cos'] > w['cos_ctrl']) and (rt['cos'] >= MIN_RIGHT_COS)
            passes[c].append(ok)
            print(f'  {ds:12s} {c:20s} wrong cos {w["cos"]:+.3f} (entropy {base:+.3f}, gain {w["cos"] - base:+.3f}; '
                  f'control {w["cos_ctrl"]:+.3f}), right cos {rt["cos"]:+.3f} -> {"pass" if ok else "fail"}')
    for c, v in passes.items():
        print(f'{c}: passes on {sum(v)} of {len(v)} datasets -> '
              f'{"PASS (go to Stage 2)" if sum(v) >= MIN_DATASETS else "FAIL"}')


def print_summary():
    import pandas as pd
    pd.set_option('display.width', 200)
    all_res = load_all()
    for ds, r in all_res.items():
        n, wrong = len(r['label']), int((r['zs_pred'] != r['label']).sum())
        print(f'\n=== {ds}: {n:,} images, zero-shot wrong {wrong:,} ({100 * wrong / n:.1f}%) ===')
        print(pd.DataFrame(summarise(r)).to_string(index=False, float_format=lambda v: f'{v:+.3f}'))
    print('\nPre-registered Stage 1 verdict')
    verdict(all_res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', nargs='?', choices=list(DATASETS))
    ap.add_argument('--batches', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        print_summary()
    else:
        run(a.dataset, a.batches, a.seed)
