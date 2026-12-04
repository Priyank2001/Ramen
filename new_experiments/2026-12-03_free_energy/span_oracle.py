"""
Span oracle: the best cosine with the TRUE-label gradient that ANY linear mix of label-free gradients can reach.

For image i, basis gradients at theta_0 (all label-free, from fe_losses / the logits):
    H = grad entropy, E = grad free energy, M = grad mean_c s_c (so E + M = centred free energy),
    P = grad CE toward the zero-shot prediction
and g = grad CE(s_i, y_i), an ORACLE (true label). For a span S = span{b_1..b_k}:
    bound_S(i) = max_w cos(sum_j w_j b_j, g) = ||proj_S g|| / ||g|| = sqrt(c^T G^+ c) / ||g||,
    G = Gram matrix of the basis, c_j = <b_j, g>, w* = G^+ c (weights may be negative: a sign flip is allowed).
It is an upper bound for any rule that mixes these gradients per image, learned or not.

Controls (same formula): the span of ANOTHER image's basis gradients (i-1 in the batch: shared directions only), and
k random Gaussian directions (chance level ~ sqrt(k / D)).

Saved per image (so every mix can be analysed offline): G (4x4), c (4), ||g||, the control G/c, and the prediction
after one SignSGD step along the per-image oracle-optimal mix of span{H,E} and span{H,E,M,P} (own step, no memory).

    CUDA_VISIBLE_DEVICES=1 python span_oracle.py DomainNet --batches 50 > logs/span_DomainNet.log 2>&1
    python span_oracle.py --summary
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from screen import DATASETS, GradientScreen, sample_batches  # noqa: E402  (also puts the harness on the path)
from fe_losses import LOSSES  # noqa: E402
from ramen_analysis import make_experiment  # noqa: E402

BASIS = ('H', 'E', 'M', 'P')
SPANS = {'{H}': 'H', '{E}': 'E', '{H,E}': 'HE', '{H,E,M}': 'HEM', '{H,E,M,P}': 'HEMP'}
STEP_SPANS = ('HE', 'HEMP')
N_RANDOM = 4
OUT_DIR = os.path.join(HERE, 'span')

# Pre-registered 2026-12-03 (before the run), as stated to the user: on zero-shot-WRONG images,
# median bound of span{H,E} >= 0.5 on >= 2 of 3 datasets -> learning a mix is worth pursuing;
# <= 0.2 -> the true-class direction is not in these gradients, mixing is dead; in between -> inconclusive.
WORTH, DEAD, MIN_DATASETS = 0.5, 0.2, 2


def pinv_bound(G, c, gnorm, rcond=1e-8):
    """(n,k,k), (n,k), (n,) -> (bound (n,), weights (n,k)); float64, pseudo-inverse for near-collinear bases."""
    w = np.einsum('nij,nj->ni', np.linalg.pinv(G, rcond=rcond, hermitian=True), c)
    proj2 = np.clip((w * c).sum(1), 0, None)
    return np.sqrt(proj2) / gnorm, w


class SpanOracle(GradientScreen):
    """Basis gradients, the oracle gradient, their inner products, and own steps along the optimal mixes."""

    @staticmethod
    def control_labels(s, y):
        """y_rand: uniform over classes that are neither y nor the zero-shot top-1 (seeded by the batch);
        y_second: zero-shot's highest-ranked class that is not y and not the top-1 (a plausible competitor)."""
        n, C = s.shape
        top = s.argmax(1)
        gen = torch.Generator(device=s.device).manual_seed(int(y.sum()) + 1)
        scores = torch.rand(n, C, generator=gen, device=s.device)
        scores[torch.arange(n), y] = -1
        scores[torch.arange(n), top] = -1
        y_rand = scores.argmax(1)
        ranked = s.clone()
        ranked[torch.arange(n), y] = -float('inf')
        ranked[torch.arange(n), top] = -float('inf')
        return y_rand, ranked.argmax(1)

    def batch(self, x, y):
        logits = self.model.classify(self.model.featurize(x))
        s = logits.float()
        B = torch.stack([
            self.gradient(LOSSES['entropy'](logits)),
            self.gradient(LOSSES['free_energy'](logits)),
            self.gradient(s.mean(1).sum()),
            self.gradient(LOSSES['pseudo_label_ce'](logits)),
        ], dim=1).double()                                                      # (n, 4, D)
        g = self.gradient(F.cross_entropy(s, y, reduction='sum')).double()      # ORACLE, (n, D)
        # CONTROL labels: does the span reach the true class better than some other class?
        y_rand, y_second = self.control_labels(s.detach(), y)
        g_rand = self.gradient(F.cross_entropy(s, y_rand, reduction='sum')).double()
        g_second = self.gradient(F.cross_entropy(s, y_second, reduction='sum')).double()
        self.model.optimizer.zero_grad()
        zs_pred = s.argmax(1).cpu().numpy()
        del logits, s
        Bo = B.roll(1, dims=0)                                                  # control: another image's basis
        gen = torch.Generator(device=B.device).manual_seed(int(y.sum()))
        Rn = torch.randn(B.shape[0], N_RANDOM, B.shape[2], generator=gen, device=B.device, dtype=B.dtype)
        out = dict(G=B @ B.transpose(1, 2), c=(B @ g[:, :, None])[..., 0], gnorm=g.norm(dim=1),
                   G_other=Bo @ Bo.transpose(1, 2), c_other=(Bo @ g[:, :, None])[..., 0],
                   G_rand=Rn @ Rn.transpose(1, 2), c_rand=(Rn @ g[:, :, None])[..., 0],
                   c_randlabel=(B @ g_rand[:, :, None])[..., 0], gnorm_randlabel=g_rand.norm(dim=1),
                   c_secondlabel=(B @ g_second[:, :, None])[..., 0], gnorm_secondlabel=g_second.norm(dim=1))
        res = {k: v.cpu().numpy() for k, v in out.items()}
        for span in STEP_SPANS:
            j = [BASIS.index(b) for b in span]
            _, w = pinv_bound(res['G'][:, j][:, :, j], res['c'][:, j], res['gnorm'])
            d = (torch.from_numpy(w).to(B.device)[:, :, None] * B[:, j]).sum(1)
            res[f'own_pred_{span}'] = self.own_step_prediction(x, d.float()).cpu().numpy()
        res['own_pred_oracle'] = self.own_step_prediction(x, g.float()).cpu().numpy()
        res['label'] = y.cpu().numpy()
        res['zs_pred'] = zs_pred
        return res


def run(dataset, n_batches, seed):
    d = DATASETS[dataset]
    exp = make_experiment(dataset, model=d['model'], num_workers=d['num_workers'], tta_mode='mixed',
                          batch_size=100, seed=seed).load()
    method = exp.build_method('Ramen')
    oracle = SpanOracle(method.model)
    rows = []
    for b, (x, y) in enumerate(sample_batches(exp, n_batches, seed)):
        rows.append(oracle.batch(x.to(exp.device), y.to(exp.device)))
        print(f'batch {b + 1}/{n_batches}', flush=True)
    res = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f'{dataset}_s{seed}_n{len(res["label"])}.npz')
    np.savez_compressed(path, **res)
    print('saved', path)


# ---------------------------------------------------------------------------------------------- summary
def bounds(r, span, which=''):
    j = [BASIS.index(b) for b in span]
    G, c = r[f'G{which}'][:, j][:, :, j], r[f'c{which}'][:, j]
    return pinv_bound(G, c, r['gnorm'])


def angle_sweep(r, n=360):
    """Fixed mix cos(t) H/|H| + sin(t) E/|E| for every image (one rule for all): cosine with g per image."""
    G, c, gn = r['G'], r['c'], r['gnorm']
    nH, nE = np.sqrt(G[:, 0, 0]), np.sqrt(G[:, 1, 1])
    cH, cE, rho = c[:, 0] / (nH * gn), c[:, 1] / (nE * gn), G[:, 0, 1] / (nH * nE)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    return t[:, 0], (np.cos(t) * cH + np.sin(t) * cE) / np.sqrt(1 + 2 * np.cos(t) * np.sin(t) * rho)


def summarise(name, r):
    wrong = r['zs_pred'] != r['label']
    n = len(wrong)
    print(f'\n=== {name}: {n:,} images, zero-shot wrong {wrong.sum():,} ({100 * wrong.mean():.1f}%) ===')
    print(f'{"span":28s} {"right":>7s} {"wrong":>7s}   (median best cosine with the true-label gradient)')
    for label, span in SPANS.items():
        b, _ = bounds(r, span)
        print(f'{label:28s} {np.median(b[~wrong]):+7.3f} {np.median(b[wrong]):+7.3f}')
    for label, span in (('{H,E} other image', 'HE'), ('{H,E,M,P} other image', 'HEMP')):
        b, _ = bounds(r, span, '_other')
        print(f'{label:28s} {np.median(b[~wrong]):+7.3f} {np.median(b[wrong]):+7.3f}')
    for label, span in (('{H,E}', 'HE'), ('{H,E,M,P}', 'HEMP')):
        for ctl, name in (('randlabel', 'random wrong class'), ('secondlabel', 'zs 2nd-choice class')):
            j = [BASIS.index(b) for b in span]
            b, _ = pinv_bound(r['G'][:, j][:, :, j], r[f'c_{ctl}'][:, j], r[f'gnorm_{ctl}'])
            print(f'{label + " -> " + name:28s} {np.median(b[~wrong]):+7.3f} {np.median(b[wrong]):+7.3f}   CONTROL label')
    for k in (2, N_RANDOM):
        j = list(range(k))
        b, _ = pinv_bound(r['G_rand'][:, j][:, :, j], r['c_rand'][:, j], r['gnorm'])
        print(f'{f"{k} random directions":28s} {np.median(b[~wrong]):+7.3f} {np.median(b[wrong]):+7.3f}')

    # where the per-image optimum of span{H,E} sits: sign of the entropy weight (normalised basis)
    _, w = bounds(r, 'HE')
    wH = w[:, 0] * np.sqrt(r['G'][:, 0, 0])
    wE = w[:, 1] * np.sqrt(r['G'][:, 1, 1])
    ang = np.degrees(np.arctan2(wE, wH)) % 360
    for grp, m in (('right', ~wrong), ('wrong', wrong)):
        neg = int((wH[m] < 0).sum())
        print(f'  optimal {{H,E}} mix, {grp}: entropy weight negative (maximise entropy) on {neg:,} of {m.sum():,} '
              f'({100 * neg / m.sum():.1f}%); median angle {np.median(ang[m]):.0f} deg (0 = entropy, 90 = free energy)')

    # one fixed rule for all images vs one rule per group (needs to know right / wrong = oracle)
    t, cos = angle_sweep(r)
    med_r, med_w = np.median(cos[:, ~wrong], 1), np.median(cos[:, wrong], 1)
    overall = np.median(cos, 1)
    k = int(overall.argmax())
    kw = int(med_w.argmax())
    print(f'  best FIXED mix (max overall median): angle {np.degrees(t[k]):.0f} deg -> right {med_r[k]:+.3f}, '
          f'wrong {med_w[k]:+.3f}')
    print(f'  entropy alone (0 deg)               -> right {med_r[0]:+.3f}, wrong {med_w[0]:+.3f}')
    print(f'  ORACLE per-group mixes (knows right/wrong): right best {med_r.max():+.3f} at '
          f'{np.degrees(t[med_r.argmax()]):.0f} deg, wrong best {med_w.max():+.3f} at {np.degrees(t[kw]):.0f} deg')

    zok = ~wrong
    for key in ('own_pred_HE', 'own_pred_HEMP', 'own_pred_oracle'):
        ok = r[key] == r['label']
        print(f'  own step along {key[9:]:7s}: fixed {int((~zok & ok).sum()):,}, broken {int((zok & ~ok).sum()):,}')
    b, _ = bounds(r, 'HE')
    j = [0, 1]
    bc, _ = pinv_bound(r['G'][:, j][:, :, j], r['c_randlabel'][:, j], r['gnorm_randlabel'])
    return float(np.median(b[wrong])), float(np.median(bc[wrong]))


def print_summary():
    files = sorted(f for f in os.listdir(OUT_DIR) if f.endswith('.npz'))
    meds = {f.split('_s')[0]: summarise(f.split('_s')[0], dict(np.load(os.path.join(OUT_DIR, f)))) for f in files}
    print('\nPre-registered reading (median span{H,E} bound on zero-shot-wrong images; the random-wrong-class '
          'control was added after the smoke run, before the full run, and is reported next to it)')
    for ds, (m, ctl) in meds.items():
        tag = 'worth learning' if m >= WORTH else ('dead' if m <= DEAD else 'inconclusive')
        print(f'  {ds:12s} {m:+.3f} (random wrong class {ctl:+.3f}) -> {tag}')
    meds = {k: v[0] for k, v in meds.items()}
    n_worth = sum(m >= WORTH for m in meds.values())
    n_dead = sum(m <= DEAD for m in meds.values())
    verdict = 'WORTH PURSUING' if n_worth >= MIN_DATASETS else ('DEAD' if n_dead >= MIN_DATASETS else 'INCONCLUSIVE')
    print(f'  -> {verdict} ({n_worth} worth, {n_dead} dead of {len(meds)})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', nargs='?', choices=list(DATASETS))
    ap.add_argument('--batches', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        print_summary()
    else:
        run(a.dataset, a.batches, a.seed)
