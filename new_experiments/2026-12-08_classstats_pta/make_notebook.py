"""
Write 01_classstats_pta.ipynb (all three datasets, seed 0) following
.claude/skills/ramen-experiment/references/notebook.md. Interpretation text lives in notebook_text.py.

    python make_notebook.py
    jupyter nbconvert --to notebook --execute --inplace 01_classstats_pta.ipynb
"""
import json

from notebook_text import INTERPRETATION

REGISTERED = 'mah_b0.001_M1_g0'
DIAGNOSTIC = 'gll_b0.01_M1_sign_g0'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': text.strip('\n').splitlines(keepends=True)}


HEADER = r"""
# ClassStats-RAMEN-PTA: can per-class running statistics replace Ramen's FIFO queues? (seed 0)

**Question.** Ramen keeps raw $(z_j, g_j)$ entries in one FIFO queue per class. ClassStats-RAMEN-PTA keeps only running
statistics per class (feature mean and diagonal variance, first and second moments of normalised entropy gradients),
weights classes by a Mahalanobis score, steps with a variance-preconditioned push $m_i/\sqrt{V_i}$, and predicts with a
blended text-visual prototype. Does it beat Ramen?

**Hypothesis (pre-registered 2026-12-08 21:55).** The configuration selected on CIFAR-10-C seed 0 beats Ramen by more than
the noise floor on the held-out EuroSAT (1.51) and ImageNet-C 5K (0.54).

**Why this test.** One GPU pass per dataset runs Ramen unchanged and evaluates every ClassStats arm from the same
$\theta_0$ on the same stream, so all arms are paired with Ramen image by image. A matched random control (weights
shuffled across classes) and an ORACLE (all weight on the true class) bracket the label-free weighting.

**Variants** (arm name = `<group>_g<γ>`; every push group is read at γ ∈ {0, 0.1, 0.3, 0.5, 1}).

| Group | What it does | True labels? |
|---|---|---|
| `mah_b<β>_M1` | spec: $\alpha = \operatorname{softmax}(-\beta d_{\text{Mah}})$, push $m/(\sqrt V+\epsilon)$, $\beta \in \{0.001, 0.01, 0.1, 1\}$ | No |
| `gll_b<β>_M1` | added: Gaussian log-likelihood (Mahalanobis + log-det) | No |
| `mah_b0.01_M3` | 3 sub-prototypes per class (seeded; see math) | No |
| `mah_b0.01_M1_fisher` | `--use_fisher`: final LayerNorm push scaled by the Fisher ratio | No |
| `perm_mah_b0.01_M1` | **matched random control**: each row's $\alpha$ shuffled across classes | No |
| `oracle_M1` | **ORACLE**: $\alpha$ = one-hot of the true class | **Yes** |
| `*_sign` | **diagnostic** (not the spec): $\theta_0 - \eta\,\operatorname{sign}(g^{\text{push}})$ | as its group |
| `cls_M<M>` | $\eta = 0$: blended classifier only (`cls_M1_g0` = zero-shot) | No |

**Data.** CIFAR-10-C (15 corruptions × 10,000, sev 5; 10 classes; ViT-B/32), EuroSAT (27,000, 1 domain; 10 classes;
ViT-B/16), ImageNet-C 5K (15 corruptions × 5,000, sev 5; 1,000 classes; ViT-B/16). Base config `cfg/<dataset>/Ramen.yaml`.

**Seeds.** Seed 0 only (screen). A seed sets the stream order; NoAdapt is seed-independent.

**How the runs were produced.** `run_classstats.py <dataset> 0` (held-out with `--quiet`), queued by `gpu_queue.sh` on the
2 × A5000 server. Caches: `results/<ds>_<model>_mixed_nall_bs100_s0_cs_pta_sweep{.pkl,_cs.npz}`. Ramen / NoAdapt baselines
were run on the same server (CIFAR-10-C: `2026-12-08_cifar10c_ramen`, ImageNet-C: `2026-12-08_domain_oracle`, EuroSAT: here).

**What counts as a result.** Registered arm − Ramen > noise floor (CIFAR-10-C 0.31, EuroSAT 1.51, ImageNet-C 0.54),
domain-averaged accuracy. Everything else is diagnostic or post hoc.

**Sections.** 1 Setup · 2 Data · 3 Sanity checks · 4 Pre-registered result · 5 All arms · 6 Mechanism · 7 Post hoc ·
8 Interpretation · 9 Glossary
"""

MATH = r"""
## Method: mathematical formulation

**Ramen** (`references/ramen.md`). $z_i = f_{\theta_0}(x_i)/\lVert\cdot\rVert$, $p_i = \operatorname{softmax}(100\,z_i^\top W)$,
$\hat y_i = \arg\max_c p_{ic}$, $H_i = -\sum_c p_{ic}\log p_{ic}$, $g_i = \nabla_\theta H_i|_{\theta_0}$. Write $(z_i, g_i, H_i)$ to
queue $\mathcal M_{\hat y_i}$; $\hat g_i = \frac{1}{|C_i|}\sum_{c\in C_i}\sum_{j\in\mathcal N_k^c(z_i)} e^{-H_j}e^{-\beta d_{ij}} g_j$;
$\theta_i = \theta_0 - \eta\operatorname{sign}(\hat g_i)$; predict with $f_{\theta_i}(x_i)$; reset.

**ClassStats-RAMEN-PTA** replaces the queues, the retrieval and the aggregation. State per class $c$, sub-prototype $m$:
$\mu_{cm}$ (init $w_c$), $\sigma^2_{cm}$ (init $\mathbf 1$), $\bar g_{cm}$ (init 0), $v_{cm}$ (init $\epsilon$), weight $n_{cm}$ (init 0).
With $\hat g_i = g_i/(\lVert g_i\rVert+\epsilon)$:

$$m^*(c) = \arg\max_m z_i^\top\mu_{cm}, \qquad
d_{ic} = \sum_h \frac{(z_{ih}-\mu_{cm^*h})^2}{\sigma^2_{cm^*h}+\epsilon}, \qquad
\alpha_{ic} = \operatorname{softmax}_c(-\beta\, d_{ic}) \;\;\text{(`mah`)}$$

$$\alpha^{\text{gll}}_{ic} = \operatorname{softmax}_c\Big(-\tfrac{\beta}{2}\big(d_{ic} + \textstyle\sum_h \log(\sigma^2_{cm^*h}+\epsilon)\big)\Big), \qquad
\alpha^{\text{perm}}_{i\cdot} = \alpha_{i\pi_i(\cdot)} \;(\pi_i \text{ random}), \qquad
\alpha^{\text{oracle}}_{ic} = \mathbb 1[c = y_i]\;\;(\textbf{ORACLE: } y_i \text{ is the true label})$$

$$g^{\text{push}}_i = \frac{\sum_c \alpha_{ic}\bar g_{cm^*}}{\sqrt{\sum_c \alpha_{ic} v_{cm^*}}+\epsilon}\quad(|g^{\text{push}}_{ih}|\le 1), \qquad
\theta_i = \theta_0 - \eta\, g^{\text{push}}_i \;\;(\texttt{sign}: \theta_0 - \eta\operatorname{sign}(g^{\text{push}}_i))$$

$$\text{logits}_{ic} = 100\; \frac{f_{\theta_i}(x_i)^\top}{\lVert f_{\theta_i}(x_i)\rVert}\operatorname{normalise}\big((1-\gamma)w_c + \gamma\,\mu_{cm^*}\big), \qquad \text{then } \theta_i \leftarrow \theta_0$$

Update after predicting, in stream order, for $c = \hat y_i$ and $m$ = first unused sub-prototype if any, else nearest:
$w = e^{-H_i}$, $n \mathrel{+}= w$, $\lambda = w/\min(n_0+n, N_{\max})$, $\delta = z_i-\mu$,
$\mu \leftarrow \operatorname{normalise}(\mu+\lambda\delta)$, $\sigma^2 \leftarrow (1-\lambda)(\sigma^2+\lambda\delta^2)$,
$\bar g \leftarrow \bar g + \lambda(\hat g_i-\bar g)$, $v \leftarrow v + \lambda(\hat g_i^2 - v)$.
Fisher: $r_h = \operatorname{Var}_c(\mu_{ch})/(\overline{\sigma^2_{\cdot h}}+\epsilon)$; $s = |P|\operatorname{softmax}(r)$ rescaled to mean 1
multiplies the `ln_post` slices of $g^{\text{push}}$ ($P$: CLIP projection; this size mapping is our reading of the spec).

| Symbol | Meaning | Code | Config key | Value |
|---|---|---|---|---|
| $M$ | sub-prototypes per class | `ClassStatistics.M` | `n_sub` | 1, 3 |
| $\beta$ | score temperature | `MahalanobisWeighting` / `GaussianLogLikWeighting` | `beta` | 0.001, 0.01, 0.1, 1 |
| $\gamma$ | visual share of the prototype | `ClassStatistics.blended_cosine` | `gamma` | 0, 0.1, 0.3, 0.5, 1 |
| $\eta$ | step size | `NormParams.step` | `eta` | 0.01 (0 for `cls_*`) |
| $n_0$, $N_{\max}$ | prior pseudo-weight, count cap | `ClassStatistics.update` | `prior_count`, `max_count` | 1, 100 |
| $\epsilon$ | numerical floor | `ClassStatistics.eps` | `eps` | $10^{-6}$ |
| $y_i$ | true label (**ORACLE** only) | `OracleTrueClassWeighting` | group `oracle` | — |

Deviations from the spec: sub-prototype seeding (as written, $M=3$ never used $m>0$: 3,000 of 3,000 smoke updates went to
$m=0$); the `gll` weighting (added beside the spec's `mah`); `*_sign` arms (diagnostic: $|g^{\text{push}}|\le 1$ makes the
spec's step about 7x smaller than Ramen's on average).
"""


def build():
    cells = [md(HEADER), md(MATH),
             md('## 1. Setup'),
             code(r"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from cs_experiment import ClassStatsExperiment
from cs_plots import gain_vs_floor, gamma_curves, weighting_diagnostics
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
REGISTERED, DIAGNOSTIC = %r, %r
DS = ['CIFAR10C', 'EuroSAT', 'ImageNetC5K']
N_CLASSES = {'CIFAR10C': 10, 'EuroSAT': 10, 'ImageNetC5K': 1000}
E = {ds: ClassStatsExperiment(ds, 0).run_sweep() for ds in DS}
T = {ds: E[ds].table() for ds in DS}
F = {ds: E[ds].frame() for ds in DS}
""" % (REGISTERED, DIAGNOSTIC)),
             md('## 2. The data the code ran on\n\nPooled counts; accuracies in later tables are domain-averaged.'),
             code(r"""
rows = []
for ds in DS:
    f = F[ds]; n = len(f); y = f.label.to_numpy()
    zs, r = (f.zero_shot.to_numpy() == y).sum(), (f.ramen.to_numpy() == y).sum()
    rows.append({'dataset': ds, 'images': f'{n:,}', 'domains': f.domain.nunique(), 'classes': N_CLASSES[ds],
                 'NoAdapt correct': f'{zs:,} of {n:,} ({zs / n:.1%})', 'Ramen correct': f'{r:,} of {n:,} ({r / n:.1%})',
                 'zero-shot wrong': f'{n - zs:,} ({(n - zs) / n:.1%})'})
pd.DataFrame(rows).set_index('dataset')
"""),
             md('## 3. Sanity checks\n\nThe sweep returns Ramen\'s own logits, so its predictions must equal this server\'s Ramen run '
                'on 100.00% of images. The zero-shot rows are reported, not asserted (fp16 numerics; see README).'),
             code(r"""
for ds in DS:
    assert E[ds].sanity_check(), ds
"""),
             md('## 4. Pre-registered result\n\nRegistered arm chosen on CIFAR-10-C (`%s`), read unchanged on EuroSAT and '
                'ImageNet-C. Diagnostic, control and ORACLE rows for scale.' % REGISTERED),
             code(r"""
KEY = {'registered: ' + REGISTERED: (REGISTERED, 'registered'),
       'diagnostic: ' + DIAGNOSTIC: (DIAGNOSTIC, 'diagnostic'),
       'control: perm_mah_b0.01_M1_g0': ('perm_mah_b0.01_M1_g0', 'control'),
       'control: perm_mah_b0.01_M1_sign_g0': ('perm_mah_b0.01_M1_sign_g0', 'control'),
       'ORACLE: oracle_M1_g0': ('oracle_M1_g0', 'oracle'),
       'ORACLE: oracle_M1_sign_g0': ('oracle_M1_sign_g0', 'oracle')}
cols = ['acc', 'vs_ramen', 'vs_ramen_img', 'correct', 'fixed_vs_zs', 'broken_vs_zs', 'verdict']
pd.concat({ds: T[ds].loc[['NoAdapt', 'Ramen'] + [a for a, _ in KEY.values()], cols] for ds in DS}).round(2)
"""),
             code(r"""
fig = gain_vs_floor({ds: (T[ds], E[ds].floor) for ds in DS}, KEY)
"""),
             md('## 5. All arms\n\nEvery arm, domain-averaged accuracy, vs Ramen in points and images, fixed / broken vs zero-shot, '
                'and the push-group diagnostics (cos with the ORACLE CE gradient, median over zero-shot-wrong / right images; '
                'mean $|g^{\\text{push}}|$; mean $\\alpha$ on the true class of zero-shot-wrong images; median $N_{\\text{eff}}$).'),
             code(r"""
for ds in DS:
    print(f'=== {ds} (floor {E[ds].floor}) ===')
    print(T[ds].drop(columns=['images']).round(3).to_string()); print()
"""),
             md('## 6. Mechanism\n\n**6a. Does the label-free weighting find the true class?** Mean $\\alpha_{i,y_i}$ on zero-shot-wrong '
                'images (ORACLE diagnostic), against chance $1/C$.'),
             code(r"""
G = ['mah_b0.001_M1', 'mah_b0.01_M1', 'mah_b0.1_M1', 'mah_b1_M1', 'gll_b0.01_M1', 'gll_b0.1_M1', 'perm_mah_b0.01_M1', 'oracle_M1']
fig = weighting_diagnostics({ds: (T[ds], E[ds].floor) for ds in DS}, G, N_CLASSES)
"""),
             md('**6b. Step size vs direction.** Same direction, spec step ($\\eta\\,g^{\\text{push}}$, mean $|g^{\\text{push}}|$ in '
                '`push_mag`) vs sign step (magnitude 1 per coordinate, like Ramen).'),
             code(r"""
pairs = [('mah_b0.01_M1_g0', 'mah_b0.01_M1_sign_g0'), ('gll_b0.01_M1_g0', 'gll_b0.01_M1_sign_g0'),
         ('perm_mah_b0.01_M1_g0', 'perm_mah_b0.01_M1_sign_g0'), ('oracle_M1_g0', 'oracle_M1_sign_g0')]
pd.DataFrame([{'dataset': ds, 'direction': a[:-3], 'push_mag': T[ds].loc[a, 'push_mag'],
               'spec step vs Ramen': T[ds].loc[a, 'vs_ramen'], 'sign step vs Ramen': T[ds].loc[b, 'vs_ramen']}
              for ds in DS for a, b in pairs]).set_index(['dataset', 'direction']).round(3)
"""),
             md('**6c. The blended classifier.** Accuracy against $\\gamma$ for the main push groups and the classifier-only arms.'),
             code(r"""
fig = gamma_curves({ds: (T[ds], E[ds].floor) for ds in DS},
                   ['mah_b0.001_M1', 'gll_b0.001_M1', 'mah_b0.01_M1_sign', 'oracle_M1', 'cls_M1'])
"""),
             md('**6d. Scale of the Mahalanobis distance and use of the sub-prototypes.** Quantiles over images of $d$ and of the '
                'Gaussian NLL ($M=1$, before each batch\'s update); updates per sub-prototype for $M=3$ (sum over classes).'),
             code(r"""
for ds in DS:
    print(f'=== {ds} ==='); print(E[ds].scale_table().round(1).to_string())
    n = E[ds].cs['n_updates_M3']
    print('M=3 updates per sub-prototype (sum over classes):', n.sum(0).tolist(),
          f'| classes with >1 sub-prototype holding >10 updates: {int(((n > 10).sum(1) > 1).sum()):,} of {len(n):,}'); print()
"""),
             md('## 7. Post hoc (not pre-registered)\n\nBest label-free, non-control arm per dataset, chosen after seeing that '
                'dataset\'s results. Optimistic by construction.'),
             code(r"""
pd.concat({ds: T[ds][~T[ds].index.str.contains('oracle|perm') & ~T[ds].index.isin(['Ramen', 'NoAdapt'])]
           .sort_values('acc', ascending=False).head(4)[['acc', 'vs_ramen', 'vs_ramen_img', 'fixed_vs_zs', 'broken_vs_zs']]
           for ds in DS}).round(2)
"""),
             md('## 8. Interpretation\n\n' + INTERPRETATION),
             md(r"""
## 9. Glossary

| Term | Meaning |
|---|---|
| Ramen | Baseline TTA: per-class FIFO queues of (feature, entropy gradient), kNN retrieval, one SignSGD step on norm affines, reset |
| ClassStats-RAMEN-PTA | This method: per-class running mean/variance of features and moments of normalised gradients instead of queues |
| push vector $g^{\text{push}}$ | $m_i/(\sqrt{V_i}+\epsilon)$, the update direction built from the class statistics |
| $\alpha_{ic}$ | weight of class $c$'s statistics for image $i$ |
| $N_{\text{eff}}$ | $1/\sum_c\alpha_{ic}^2$, effective number of classes contributing |
| `mah` / `gll` | Mahalanobis score (spec) / Gaussian log-likelihood score (Mahalanobis + log-det, added) |
| sign step | $\theta_0 - \eta\operatorname{sign}(g^{\text{push}})$, Ramen's SignSGD on our direction (diagnostic) |
| $\gamma$ | share of the visual mean in the classifier prototype; 0 = CLIP text classifier |
| matched random control | `perm_*`: the same weights per image, assigned to random classes |
| ORACLE | uses true labels; an upper bound, not a method |
| fixed / broken | zero-shot wrong → right / zero-shot right → wrong |
| noise floor | 2 × (max − min) of Ramen's accuracy over seeds 0–4 |
| registered arm | the configuration chosen on CIFAR-10-C before the held-out results were read |
| domain-averaged accuracy | mean of per-corruption (per-domain) accuracies |
""")]
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    with open('01_classstats_pta.ipynb', 'w') as f:
        json.dump(nb, f, indent=1)


if __name__ == '__main__':
    build()
