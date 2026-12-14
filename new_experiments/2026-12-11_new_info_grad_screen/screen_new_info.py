"""Priority 3: 5,000-image gradient screen for Local Activation Moment Alignment (g^mom) & Multi-Crop Marginals (g^views).

Follows the exact Stage-1 protocol of `2026-12-03_free_energy/screen.py` on ImageNetC5K, DomainNet, and EuroSAT:
evaluates per-image LayerNorm gradients at theta_0 against the ORACLE true-label cross-entropy gradient `g_ce`,
plus one-step SignSGD predictions (lr = 0.01) without memory.

Usage:
    CUDA_VISIBLE_DEVICES=1 HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python screen_new_info.py EuroSAT --batches 2 --smoke
    CUDA_VISIBLE_DEVICES=1 HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python screen_new_info.py ImageNetC5K,DomainNet,EuroSAT --batches 50
    /home/liyana/anaconda3/envs/tta/bin/python screen_new_info.py --summary
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ramen_analysis import make_experiment  # noqa: E402

sys.path.insert(0, HERE)
from gs_moments import BlockActivationRecorder, CausalActivationBuffer, get_or_compute_clean_moments  # noqa: E402
from gs_views import ConfidentMultiCropTarget  # noqa: E402

DATA_ROOT = '/home/liyana/priyank/data'
CLEAN_CACHE_DIR = os.path.join(HERE, 'clean_moments')
OUT_DIR = os.path.join(HERE, 'screen')
SMOKE_DIR = os.path.join(HERE, 'smoke')

DATASETS = {
    'EuroSAT': dict(model='clip_vitbase16', num_workers=8, floor=1.51, label='EuroSAT'),
    'ImageNetC5K': dict(model='clip_vitbase16', num_workers=16, floor=0.54, label='ImageNet-C 5K'),
    'DomainNet': dict(model='clip_vitbase32', num_workers=16, floor=0.11, label='DomainNet'),
}

ARMS = ('entropy', 'mom_single', 'mom_local', 'ent_plus_mom', 'views_kl', 'mom_plus_views', 'oracle_ce')
CANDIDATES = ('mom_single', 'mom_local', 'ent_plus_mom', 'views_kl', 'mom_plus_views')

# Pre-registered Stage-1 pass criteria:
# G1 (same as 2026-12-03_free_energy): wrong-image cos gain >= +0.10 over entropy & > ctrl, AND right-image cos >= 0.50
MIN_WRONG_GAIN = 0.10
MIN_RIGHT_COS = 0.50
MIN_DATASETS = 2


def cosine(a, b, eps=1e-12):
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(eps)


def sign_agreement(step, ref, eps=1e-12):
    w = ref.abs()
    return (w * (torch.sign(step) == torch.sign(ref)).float()).sum(1) / w.sum(1).clamp_min(eps)


def entropy_sum(logits):
    p = logits.float().softmax(1)
    return -(p * logits.float().log_softmax(1)).sum()


class NewInfoGradientScreen:
    """Computes per-image gradients and one-step SignSGD predictions at theta_0 for all arms."""

    def __init__(self, method, clean_stats, seed=0):
        self.model = method.model
        self.lr = float(method.cfg['lr'])
        self.params = [p for p in self.model.model.parameters() if p.requires_grad]
        self.clean_stats = clean_stats
        width = clean_stats['cls_mean'].shape[1]
        n_blocks = clean_stats['cls_mean'].shape[0]
        self.buffer = CausalActivationBuffer(
            capacity=2000, feat_dim=self.model.feat_dim, n_blocks=n_blocks,
            width=width, device=method.device,
        )
        self.view_target = ConfidentMultiCropTarget(n_views=16, keep_top=4, seed=seed)

    def _grad_from_loss(self, loss_scalar):
        self.model.optimizer.zero_grad(set_to_none=False)
        loss_scalar.backward(retain_graph=True)
        return self.model.get_by_sample_grad().float().clone()

    @torch.no_grad()
    def own_step_prediction(self, x, grad):
        B = x.shape[0]
        d = self.lr * grad.sign()
        idx = 0
        for p in self.params:
            n = p.shape[1]
            p[:B] = (p[:B].float() - d[:, idx:idx + n]).to(p.dtype)
            idx += n
        pred = self.model(x).argmax(1)
        self.model.reset_parameters()
        return pred

    def batch(self, x, y, batch_idx):
        # 1. Forward-only multi-crop target p_bar_views (no grad graph)
        p_views = self.view_target.target_probs(self.model, x, batch_idx=batch_idx)

        # 2. Single differentiable forward pass with block hooks enabled
        with BlockActivationRecorder(self.model.model) as rec:
            feats = self.model.featurize(x)
            logits = self.model.classify(feats)
            cls_list, pm_list, ps_list = rec.stats_per_block()
            loss_mom_s, loss_mom_l = self.buffer.losses(
                feats, cls_list, pm_list, ps_list, self.clean_stats, k_neighbors=31
            )

            loss_ent = entropy_sum(logits)
            log_p = logits.float().log_softmax(1)
            loss_views = -(p_views * log_p).sum()
            loss_ce = F.cross_entropy(logits.float(), y, reduction='sum')  # ORACLE

            g_ent = self._grad_from_loss(loss_ent)
            g_mom_s = self._grad_from_loss(loss_mom_s)
            g_mom_l = self._grad_from_loss(loss_mom_l)
            g_views = self._grad_from_loss(loss_views)
            g_ce = self._grad_from_loss(loss_ce)

        self.model.optimizer.zero_grad()
        # Update causal activation buffer AFTER computing losses
        self.buffer.add_batch(feats, cls_list)

        # Unit-norm blends: entropy + local moment alignment, and local moment + confident multi-crop KL
        g_ent_mom = F.normalize(g_ent, dim=1) + 0.5 * F.normalize(g_mom_l, dim=1)
        g_comb = F.normalize(g_mom_l, dim=1) + F.normalize(g_views, dim=1)

        grads = {
            'entropy': g_ent,
            'mom_single': g_mom_s,
            'mom_local': g_mom_l,
            'ent_plus_mom': g_ent_mom,
            'views_kl': g_views,
            'mom_plus_views': g_comb,
            'oracle_ce': g_ce,
        }

        s = logits.detach().float()
        p = s.softmax(1)
        out = dict(
            label=y,
            zs_pred=s.argmax(1),
            views_target_pred=p_views.argmax(1),
            p_max=p.max(1).values,
        )
        for name, g in grads.items():
            out[f'{name}/cos'] = cosine(g, g_ce)
            out[f'{name}/cos_sign'] = cosine(g.sign(), g_ce)
            out[f'{name}/cos_ctrl'] = cosine(g, g_ce.roll(1, dims=0))
            out[f'{name}/agree'] = sign_agreement(g, g_ce)
            out[f'{name}/norm'] = g.norm(dim=1)

        del logits, feats, cls_list, pm_list, ps_list
        for name, g in grads.items():
            out[f'{name}/own_pred'] = self.own_step_prediction(x, g)

        return {k: v.detach().cpu().numpy() for k, v in out.items()}


def sample_batches(exp, n_batches, seed):
    loader = DataLoader(
        ConcatDataset(list(exp.datasets)),
        batch_size=exp.batch_size,
        shuffle=True,
        num_workers=8,
        generator=torch.Generator().manual_seed(seed),
    )
    for i, (x, y) in enumerate(loader):
        if i == n_batches:
            return
        yield x, y


def run_dataset(dataset, n_batches, seed, out_dir):
    t0 = time.time()
    d = DATASETS[dataset]
    os.makedirs(out_dir, exist_ok=True)
    exp = make_experiment(
        dataset, data_root=DATA_ROOT, results_dir=out_dir,
        model=d['model'], num_workers=d['num_workers'],
        tta_mode='mixed', batch_size=100, seed=seed,
    ).load()
    method = exp.build_method('Ramen')
    clean_stats = get_or_compute_clean_moments(
        d['model'], method.model, data_root=DATA_ROOT,
        cache_dir=CLEAN_CACHE_DIR, n_images=5000, device=exp.device,
    )
    screen = NewInfoGradientScreen(method, clean_stats, seed=seed)

    rows = []
    for b, (x, y) in enumerate(sample_batches(exp, n_batches, seed)):
        rows.append(screen.batch(x.to(exp.device), y.to(exp.device), batch_idx=b))
        if (b + 1) % 5 == 0 or (b + 1) == n_batches:
            print(f'[{dataset}] batch {b + 1}/{n_batches} ({time.time() - t0:.1f}s)', flush=True)

    res = {k: np.concatenate([r[k] for r in rows], axis=0) for k in rows[0]}
    path = os.path.join(out_dir, f'{dataset}_s{seed}_n{len(res["label"])}.npz')
    np.savez_compressed(path, **res)
    print(f'Saved {path} ({time.time() - t0:.1f}s)', flush=True)


def summarize(out_dir=OUT_DIR):
    files = sorted(f for f in os.listdir(out_dir) if f.endswith('.npz')) if os.path.exists(out_dir) else []
    loaded = {f.split('_s')[0]: dict(np.load(os.path.join(out_dir, f))) for f in files}
    if not loaded:
        print('No screen files found in', out_dir)
        return

    cos_rows = []
    step_rows = []
    for ds, r in loaded.items():
        y = r['label']
        zs = r['zs_pred']
        vt = r['views_target_pred']
        n = len(y)
        right = zs == y
        wrong = ~right
        zs_acc = 100.0 * right.mean()
        vt_acc = 100.0 * (vt == y).mean()
        print(f"\n=== {ds} (N={n:,}, ZS right={right.sum():,} [{zs_acc:.2f}%], "
              f"16-crop top4 marginal acc={vt_acc:.2f}% [{vt_acc - zs_acc:+.2f} pts]) ===")

        ent_wrong_med = float(np.median(r['entropy/cos'][wrong]))
        ent_net = int(((r['entropy/own_pred'] == y).sum()) - right.sum())

        for arm in ARMS:
            c_r = float(np.median(r[f'{arm}/cos'][right]))
            c_w = float(np.median(r[f'{arm}/cos'][wrong]))
            cs_w = float(np.median(r[f'{arm}/cos_sign'][wrong]))
            ctrl_w = float(np.median(r[f'{arm}/cos_ctrl'][wrong]))
            ag_w = float(np.median(r[f'{arm}/agree'][wrong])) * 100.0

            pred = r[f'{arm}/own_pred']
            acc = 100.0 * (pred == y).mean()
            fix = int((wrong & (pred == y)).sum())
            brk = int((right & (pred != y)).sum())
            net = fix - brk

            g1_pass = (
                (c_w - ent_wrong_med >= MIN_WRONG_GAIN)
                and (c_w > ctrl_w)
                and (c_r >= MIN_RIGHT_COS)
            ) if arm in CANDIDATES else None
            g2_pass = (
                (acc - zs_acc > DATASETS[ds]['floor']) and (net > ent_net)
            ) if arm in CANDIDATES else None

            cos_rows.append(dict(
                Dataset=ds, Arm=arm,
                cos_right=round(c_r, 3), cos_wrong=round(c_w, 3),
                gain_vs_ent_wrong=round(c_w - ent_wrong_med, 3),
                cos_sign_wrong=round(cs_w, 3),
                cos_ctrl_wrong=round(ctrl_w, 3),
                sign_agree_wrong=f'{ag_w:.1f}%',
                G1_align='PASS' if g1_pass else ('FAIL' if g1_pass is False else '—'),
            ))
            step_rows.append(dict(
                Dataset=ds, Arm=arm,
                OwnStep_Acc=round(acc, 2),
                vs_ZS_pts=round(acc - zs_acc, 2),
                Fixed=fix, Broken=brk, Net_imgs=net,
                G2_step='PASS' if g2_pass else ('FAIL' if g2_pass is False else '—'),
            ))

    print('\n--- Gradient Alignment with ORACLE g^CE ---')
    print(pd.DataFrame(cos_rows).to_string(index=False))
    print('\n--- Own One-Step SignSGD Accuracy (no memory) ---')
    print(pd.DataFrame(step_rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='?', default='EuroSAT,ImageNetC5K,DomainNet')
    ap.add_argument('--batches', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()

    out_dir = SMOKE_DIR if args.smoke else OUT_DIR
    if args.summary:
        summarize(out_dir)
        return

    n_b = 2 if args.smoke else args.batches
    for ds in [d.strip() for d in args.datasets.split(',') if d.strip()]:
        run_dataset(ds, n_batches=n_b, seed=args.seed, out_dir=out_dir)
    summarize(out_dir)


if __name__ == '__main__':
    main()
