# Deep Dive: FOA — Forward-Optimization Adaptation (Niu et al., ICML 2024 Oral)

- **Paper:** *Test-Time Model Adaptation with Only Forward Passes*
- **Authors:** Shuaicheng Niu, Chunyan Miao, Guohao Chen, Pengcheng Wu, Peilin Zhao
- **Venue:** ICML 2024 (Oral) · `arXiv:2404.01650`
- **Local PDF:** [FOA_2404.01650.pdf](./FOA_2404.01650.pdf)
- **Official Code:** https://github.com/mr-eggplant/FOA

---

## 1. The Plain-Language Intuition

If backpropagating entropy gradients through a Vision Transformer is both **noisy** (causing collapse/overconfidence) and **expensive** (5+ GB memory, impossible on quantized 8-bit models), how can you still adapt the **internal representations** of the network—unlike pure output-space caches (TDA/DMN/TransCLIP) which freeze the encoder?

**FOA's two-part answer (zero backpropagation!):**
1. **Input-level black-box prompt search (CMA-ES):** Prepend just **3 learnable visual prompt tokens** ($N_p = 3$) to the ViT's patch embeddings. Instead of differentiating through the ViT, use **CMA-ES** (an evolutionary black-box optimizer that maintains a Gaussian search distribution over prompts, tries $K$ candidate prompts via forward passes, ranks them by a fitness score, and shifts/reshapes the Gaussian toward the winners).
   * *Crucial insight:* Optimizing **entropy alone** with CMA-ES collapses badly (`55.5% → 44.9%`, ECE `36.8%`!). What makes FOA work is a **distribution-level fitness term**: measure how far the batch's internal `[CLS]` token mean and standard deviation across *every transformer layer* have drifted from clean in-distribution (ID) source statistics!
2. **Output-level Back-to-Source Activation Shifting:** Even before optimizing prompts, measure the running average vector of the final `[CLS]` token on the shifted test stream $\mu_N(t)$, compare it to the clean source mean $\mu_N^S$, and literally **add the difference vector** $\mu_N^S - \mu_N(t)$ to every test image's `[CLS]` feature before the classifier head!

**Headline result:** Running **forward-only on an 8-bit quantized ViT-Base** (`208 MB` RAM), FOA achieves **63.5%** on ImageNet-C—beating full-precision 32-bit gradient-based **TENT** (`59.6%`, `5,165 MB` RAM) while cutting memory by **24×**! On 32-bit ViT-Base, FOA reaches **66.3%** (vs. SAR `62.7%`, CoTTA `61.7%`) with a dramatic drop in calibration error (ECE `18.5% → 3.2%`).

---

## 2. Mathematical Formulation

### 2.1 ViT & Low-Dimensional Prompt Parameterization
For an $N$-layer ViT $f_\Theta(\cdot)$ with patch embeddings $E_i = \{e_i^0, e_i^1, \dots, e_i^m\}$ where $e_i^0 \in \mathbb{R}^d$ is the `[CLS]` token at layer $i$:
$$E_i = L_i(E_{i-1}), \quad i = 1, \dots, N; \qquad \hat y = \operatorname{Head}(e_N^0).$$

CMA-ES scales quadratically with parameter dimension and fails on full weights or even 39,936 LayerNorm parameters. FOA shrinks the search space to $N_p = 3$ continuous input prompt tokens $p \in \mathbb{R}^{d \times N_p}$ prepended before $L_1$ (for ViT-B, $768 \times 3 = 2{,}304$ dimensions, keeping all model weights $\Theta$ frozen):
$$p^* = \arg\min_p \mathcal{L}\big(f_\Theta(p; \mathcal{X}_t)\big).$$

### 2.2 The Two-Term Unsupervised Fitness Function (Eq. 5)
Before test time, FOA runs a small set of **unlabeled** in-distribution source images $\mathcal{D}_S = \{x_q\}_{q=1}^Q$ (only $Q = 32$ images suffice!) through the frozen model once, recording the per-layer mean and std of the `[CLS]` token:
$$\big\{\mu_i^S, \sigma_i^S\big\}_{i=1}^N \quad \text{computed from } \{e_i^0(x_q)\}_{q=1}^Q.$$

At test step $t$, for batch $\mathcal{X}_t$ and candidate prompt $p$, FOA computes the batch `[CLS]` statistics $\{\mu_i(\mathcal{X}_t), \sigma_i(\mathcal{X}_t)\}_{i=1}^N$ and evaluates the fitness (Eq. 5):
$$\mathcal{L}\big(f_\Theta(p; \mathcal{X}_t)\big) = \underbrace{\sum_{x \in \mathcal{X}_t} \sum_{c \in C} -\hat y_c \log \hat y_c}_{\text{Prediction entropy}} \;+\; \lambda \underbrace{\sum_{i=1}^N \Big( \|\mu_i(\mathcal{X}_t) - \mu_i^S\|_2 + \|\sigma_i(\mathcal{X}_t) - \sigma_i^S\|_2 \Big)}_{\text{Multi-layer activation distribution discrepancy}}.$$
Default $\lambda = 0.4 \cdot \frac{\text{BS}}{64}$ on ImageNet-C/V2/Sketch ($0.2 \cdot \frac{\text{BS}}{64}$ on ImageNet-R).

> **Why the second term breaks confirmation bias:**
> Notice that $\|\mu_i(\mathcal{X}_t) - \mu_i^S\|_2 + \|\sigma_i(\mathcal{X}_t) - \sigma_i^S\|_2$ **never uses any class prediction $\hat y$**! Even when 70%+ of zero-shot predictions are wrong on severe corruptions (like Gaussian noise or contrast), the internal `[CLS]` activation statistics clearly reveal the domain shift across all $N$ transformer blocks and provide a clean, non-circular signal pulling the features back onto the clean manifold.

### 2.3 CMA-ES Derivative-Free Optimization (Eq. 6)
Instead of gradient descent on $p$, FOA maintains a multivariate Gaussian search distribution $\mathcal{N}(m^{(t)}, (\tau^{(t)})^2 \Sigma^{(t)})$ initialized at $m^{(0)} = 0, \Sigma^{(0)} = I, \tau^{(0)} = 1$:
1. Sample a population of $K$ candidate prompts ($K = 28$ default, works even down to $K = 2\text{–}6$):
   $$p_k^{(t)} \sim m^{(t)} + \tau^{(t)} \mathcal{N}\big(0, \Sigma^{(t)}\big), \qquad k = 1, \dots, K.$$
2. Run $K$ forward passes on batch $\mathcal{X}_t$ with $[p_k^{(t)}; \mathcal{X}_t]$ to get fitness values $\{v_k\}_{k=1}^K$ (Eq. 5).
3. Update $(m^{(t)}, \Sigma^{(t)}, \tau^{(t)})$ using standard CMA-ES rank-based updates (increasing likelihood of the top-ranked prompts and adapting the covariance ellipsoid along successful search directions).
4. Output predictions $\hat Y_t$ from the single best candidate $p_{k^*}^{(t)}$ in the batch.

*(For batch size = 1, **FOA-I** buffers every $I$ samples—e.g. $I = 4$ or $8$—and updates CMA once per interval, outperforming TENT BS=64!)*

### 2.4 Back-to-Source Activation Shifting (Eqs. 7–9)
In addition to prompt optimization, FOA directly shifts the final-layer `[CLS]` activation before the classification head:
$$e_N^0 \leftarrow e_N^0 + \gamma d_t, \qquad d_t = \mu_N^S - \mu_N(t),$$
where $\gamma = 1.0$ (exact mean alignment) and $\mu_N(t)$ is an exponential moving average of test `[CLS]` means (with $\alpha = 0.1$):
$$\mu_N(t) = \alpha \mu_N(\mathcal{X}_t) + (1 - \alpha)\mu_N(t - 1).$$

---

## 3. Key Empirical Findings & Ablations (ImageNet-C, ViT-Base)

Look closely at **Table 5** (component ablation on ImageNet-C sev. 5):

| Entropy | Act. Discrepancy | Act. Shifting | Accuracy (↑) | ECE (↓) |
|---|---|---|---|---|
| — (NoAdapt) | — | — | `55.5%` | `10.5%` |
| ✓ | ✗ | ✗ | **`44.9%`** (collapse!) | **`36.8%`** |
| ✗ | ✓ | ✗ | **`63.4%`** (+7.9%) | `9.4%` |
| ✗ | ✗ | ✓ | **`59.1%`** (+3.6%) | `12.7%` |
| ✓ | ✓ | ✗ | `63.8%` | `9.9%` |
| ✗ | ✓ | ✓ | `65.4%` | `3.3%` |
| ✓ | ✓ | ✓ | **`66.3%`** (+10.8%) | **`3.2%`** |

**The single most important takeaway from Table 5:**
* **Entropy alone hurts by −10.6 points!**
* **Activation Discrepancy + Activation Shifting WITHOUT ANY ENTROPY AT ALL gets `65.4%` (92% of the total gain!) and drops ECE from `10.5%` to `3.3%`!**
* Adding entropy on top of activation alignment only adds the last `+0.9%`.

---

## 4. Strengths, Limitations & Failure Modes

| Strengths | Limitations / Caveats |
|---|---|
| Adapts **deep internal transformer representations** (via input prompts) with **zero backprop** and **zero noisy gradients**. | **Requires source ID statistics $\{\mu_i^S, \sigma_i^S\}$** from ~32 unlabeled in-distribution images. For an ImageNet-trained ViT this is trivial; for web-pretrained **CLIP**, "source ID" is ambiguous (though a small set of clean ImageNet/CC/LAION/real photos works as a clean visual prior). |
| Proves empirically that **multi-layer feature-statistic alignment** outperforms entropy minimization by a massive margin under severe shift. | **Single-domain assumption for EMA shifting:** A single global mean $\mu_N(t)$ and a single CMA prompt mean $m^{(t)}$ assume the test stream comes from one coherent target domain at a time. On **mixed multi-domain streams** (like Ramen's 6-domain shuffled DomainNet or 15-corruption mixed ImageNet-C), one global shift vector $d_t$ averages across different domains! |
| Works on quantized (8-bit/6-bit) models and tiny memory budgets. | Forward-pass wall-clock time scales with population size $K$ (28× forward passes at default $K=28$, though $K=6$ already beats TENT). |

---

## 5. Direct Connection to Our Ramen Cosine Experiments

FOA is a **huge conceptual clue** for why our Ramen experiments behaved the way they did:
1. **Why Ramen's `shared_only` / `shared_+α` won on EuroSAT (`+2.46`) but failed on mixed ImageNet-C / DomainNet** ([2026-11-30_update_direction/README.md](file:///home/priyank1/Projects/Ramen/new_experiments/2026-11-30_update_direction/README.md)): EuroSAT is a single domain, so one shared mean shift aligns it; mixed DomainNet has 6 wildly different visual domains (quickdraw vs. real).
2. **Non-circular adaptation objective:** FOA's Table 5 confirms our exact conclusion from `2026-11-18_grad_alignment`: **pure entropy minimization is fundamentally weak/anti-aligned under heavy shift**, whereas **multi-layer activation moment alignment** needs zero ground-truth labels and zero pseudo-labels!
3. **A concrete Ramen-compatible hybrid idea ("Local Back-to-Source Activation Shifting"):** Instead of one global test mean $\mu_N(t)$ (which fails on mixed streams), compute a **query-conditioned local domain mean** from the $k$ nearest visual neighbors in Ramen's memory (e.g., neighbors of a quickdraw image are mostly quickdraw images!), and shift $z_i$ toward a clean-photo anchor mean $\mu_{\text{clean}}$ (or compute gradients of activation-discrepancy loss instead of entropy loss!). Because it never uses $\hat y_i$, it avoids the zero-shot confirmation-bias trap entirely.
