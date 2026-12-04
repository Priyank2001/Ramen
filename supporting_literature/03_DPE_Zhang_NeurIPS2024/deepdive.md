# Deep Dive: DPE — Dual Prototype Evolving (Zhang et al., NeurIPS 2024)

- **Paper:** *Dual Prototype Evolving for Test-Time Generalization of Vision-Language Models*
- **Authors:** Ce Zhang, Simon Stepputtis, Katia Sycara, Yaqi Xie (CMU)
- **Venue:** NeurIPS 2024 · `arXiv:2410.12790`
- **Local PDF:** [DPE_2410.12790.pdf](./DPE_2410.12790.pdf)
- **Official Code:** https://github.com/zhangce01/DPE-CLIP

---

## 1. The Plain-Language Intuition

Look at the two camps of CLIP test-time adaptation before DPE:
* **Camp A (Prompt Tuning — TPT, DiffTPT):** Adapts the **text** side per image by backpropagating through the text encoder, then resets everything for the next image. Problem: slow, and it *forgets* everything it learned from previous test images.
* **Camp B (Visual Caches — TDA, DMN-ZS):** Accumulates **visual** features across the stream, but leaves the text prototypes completely frozen. Problem: only adapts one modality (vision).

**DPE ("Dual Prototype Evolving")** combines the best of both worlds—and does it **directly in the low-dimensional embedding space** instead of backpropagating through CLIP's heavy visual or textual encoders!
1. It maintains **two evolving sets of class prototypes** across the test stream:
   * **Textual prototypes $t$** (one $d$-dim vector per class), updated by a running average of confident adapted prototypes.
   * **Visual prototypes $v$** (one $d$-dim vector per class), computed as the mean of the top-$M$ lowest-entropy test image features stored in a per-class priority queue.
2. For each incoming test image, DPE runs **1 fast gradient step** on tiny zero-initialized **embedding-space residual vectors** $(\hat t, \hat v)$—using two losses:
   * **Marginal entropy over augmented views** (like TPT/MEMO), AND
   * **A symmetric InfoNCE contrastive loss between $t_c$ and $v_c$** that explicitly pulls each class's visual prototype and textual prototype together while pushing different classes apart.
3. Because optimization only touches the $C \times d$ prototype residuals (not the CLIP encoders!), gradients never backpropagate through the image or text transformers—making it **5× faster than TPT** and **10× faster than DiffTPT**, while beating both TDA and DMN-ZS on average across 15 benchmarks.

---

## 2. Mathematical Formulation

### 2.1 Dual Prototypes and Prototype-Based Inference
At any point in the test stream, DPE maintains:
* Textual prototypes $t = [t_1, \dots, t_C]^\top \in \mathbb{R}^{C \times d}$ (initialized from prompt-ensembled CLIP text embeddings $t_c = \frac{1}{S}\sum_{i=1}^S E_t(T_c^{(i)})$).
* Visual prototypes $v = [v_1, \dots, v_C]^\top \in \mathbb{R}^{C \times d}$ (computed from per-class priority queues).

Given an image $X$ with frozen CLIP image feature $f_v = E_v(X)$, DPE combines textual cosine similarity with a Tip-Adapter-style visual affinity (Eq. 5):
$$P_{\text{Proto}}(y = y_c \mid X) = \frac{\exp\!\big((f_v^\top t_c + A(f_v^\top v_c)) / \tau\big)}{\sum_{c'=1}^C \exp\!\big((f_v^\top t_{c'} + A(f_v^\top v_{c'})) / \tau\big)},$$
where $A(x) = \alpha \exp\!\big(-\beta(1 - x)\big)$ with defaults $\alpha = 6.0$, $\beta = 5.0$, and softmax temperature $\tau$.

### 2.2 Per-Sample Prototype Residual Learning (Embedding-Space Optimization)
For the current test image $X_{\text{test}}$, DPE initializes zero residual matrices $\hat t \in \mathbb{R}^{C \times d}$ and $\hat v \in \mathbb{R}^{C \times d}$, forming unit-normalized adapted prototypes (Eq. 6):
$$t_c(\hat t) = \frac{t_c + \hat t_c}{\|t_c + \hat t_c\|_2}, \qquad v_c(\hat v) = \frac{v_c + \hat v_c}{\|v_c + \hat v_c\|_2}.$$

It generates $N = 64$ views (1 original + 63 random resized crops) $\{A_n(X_{\text{test}})\}_{n=1}^N$, filters to the top $\rho$-percentile most confident views (entropy $\le \tau_{\text{view}}$), and computes the average prediction (Eq. 8):
$$P_{\text{DPE}}(X_{\text{test}}) = \frac{1}{\rho N} \sum_{n=1}^N \mathbb{1}\!\big[H(P_{\text{Proto}}(A_n(X_{\text{test}}))) \le \tau_{\text{view}}\big]\, P_{\text{Proto}}(A_n(X_{\text{test}})).$$

The residuals $(\hat t, \hat v)$ are then updated by **a single AdamW step** ($\text{lr} = 5 \times 10^{-4}$) minimizing the **dual objective** (Eqs. 7, 9, 10):
$$\mathcal{L}_{\text{total}} = \underbrace{H\!\big(P_{\text{DPE}}(X_{\text{test}})\big)}_{\mathcal{L}_{\text{aug}}:\;\text{marginal entropy}} + \lambda \underbrace{\frac{1}{C} \sum_{c=1}^C \left[ -\log \frac{\exp(t_c^\top v_c)}{\sum_{c'} \exp(t_c^\top v_{c'})} - \log \frac{\exp(t_c^\top v_c)}{\sum_{c'} \exp(t_{c'}^\top v_c)} \right]}_{\mathcal{L}_{\text{align}}:\;\text{symmetric cross-modal InfoNCE}},$$
with default $\lambda = 0.5$.

> **Why $\mathcal{L}_{\text{align}}$ is mathematically critical:**
> Minimizing $\mathcal{L}_{\text{aug}}$ alone pushes prototypes toward overconfidence and can cause textual and visual prototypes of the same class to drift apart—or collapse different classes together.
> $\mathcal{L}_{\text{align}}$ is literally **CLIP's own pre-training loss (InfoNCE)** applied at the *class-prototype level*!
> * Numerator $\exp(t_c^\top v_c)$ pulls each class's visual centroid and textual prototype into alignment (fixing the modality gap caused by domain shift).
> * Denominators $\sum_{c'} \exp(t_c^\top v_{c'})$ and $\sum_{c'} \exp(t_{c'}^\top v_c)$ enforce **class separation** across all $C$ prototypes—acting as a label-free anti-collapse regularizer!

### 2.3 Online Evolution Across the Stream
After obtaining the single-step optimized prototypes $(t^*, v^*)$ and outputting the prediction for $X_{\text{test}}$:
1. **Textual Prototype Evolution (Eq. 3):** Only if the sample is confident ($H(P_{\text{CLIP}}(X_{\text{test}})) < \tau_t$, default $\tau_t = 0.1$ normalized entropy), fold $t^*$ into the persistent textual prototypes via spherical cumulative average:
   $$t \leftarrow \frac{(k - 1)t + t^*}{\|(k - 1)t + t^*\|_2}, \qquad k \leftarrow k + 1.$$
2. **Visual Prototype Evolution (Eq. 4):** Maintain a min-entropy priority queue $q_c$ of size $M = 3$ per class (filed by zero-shot pseudo-label $\ell = \arg\max_{y_c} P_{\text{CLIP}}$). Insert/replace the highest-entropy entry if the new sample has lower entropy, then recompute the visual prototype as the queue mean:
   $$v_c = \frac{1}{S_c} \sum_{m=1}^{S_c} f_c^{(m)}.$$

---

## 3. Key Empirical Results

* **ImageNet Natural Distribution Shifts (CLIP-ViT-B/16, Table 1):**
  * Zero-shot Ensemble: `59.42%` OOD Avg (`61.20%` overall)
  * TPT: `60.81%` OOD Avg · TDA: `63.89%` · DMN-ZS: `63.80%` · **DPE: `64.43%` OOD Avg (`65.93%` overall)**
* **Cross-Dataset Generalization (10 datasets, RN50, Table 2):**
  * Zero-shot Ensemble `56.63%` → TPT `57.66%` → TDA `61.03%` → **DPE `61.93%`** (DTD jumps `40.37% → 50.18%`, Aircraft `16.11% → 19.80%`).
* **Efficiency:** Since backprop never enters CLIP's visual or textual encoders (only $C \times d$ matrix multiplies in embedding space), DPE is **5× faster than TPT** and **>10× faster than DiffTPT**. However, note that computing 64 augmented image views through $E_v$ still makes DPE slower than single-pass methods like TDA / DMN-ZS.

---

## 4. Strengths, Limitations & Failure Modes

| Strengths | Limitations / Caveats |
|---|---|
| Optimizes in **low-dimensional prototype space** ($C \times d$) instead of 39,936-D internal LayerNorms—much tighter geometry, zero encoder backprop. | Requires 64 augmented forward passes through the CLIP image encoder per test image (heavy compute compared to 1-pass Ramen/TDA/DMN). |
| $\mathcal{L}_{\text{align}}$ (cross-modal InfoNCE) is **independent of the current image's zero-shot prediction $\hat y_i$**—it anchors adaptation using global inter-class structure across both modalities. | Textual prototype update $t \leftarrow \text{avg}(t, t^*)$ is global across all $C$ classes whenever a single confident image passes $H < \tau_t$, which could slowly drift on mixed multi-domain streams (e.g., DomainNet mixing quickdraw + real). |
| Online accumulation + per-sample residual gives both stream memory and instance adaptivity. | Visual prototype is a simple unweighted mean of $M=3$ entries—doesn't handle multi-modal domains (like quickdraw vs. real photos of the same class in a mixed stream) as flexibly as query-conditioned cross-attention (DMN). |

---

## 5. Direct Connection to Our Ramen Cosine Experiments

DPE answers a question your cosine experiments raised directly:
> *"If backpropagating entropy gradients into CLIP's 39,936 LayerNorm parameters gives near-zero cosine alignment with $g^{CE}$, what happens if we **still use gradient descent**, but move the adapted parameters out of the LayerNorms and into the **class prototypes** $(t, v)$?"*

Two specific ideas from DPE are directly transferable to our Ramen setup:
1. **Cross-modal prototype InfoNCE ($\mathcal{L}_{\text{align}}$) as a prediction-independent gradient:** Notice why `agree_aug` failed in [2026-11-30_update_direction/README.md](file:///home/priyank1/Projects/Ramen/new_experiments/2026-11-30_update_direction/README.md): $g^{\text{aug}}$ still used the image's wrong zero-shot prediction as its target. By contrast, $\mathcal{L}_{\text{align}}(t, v)$ depends on **stored visual prototypes vs. text prototypes**, not on the current query's wrong $\hat y_i$!
2. **Test without 64× augmentation overhead:** Because you already have cached zero-shot visual embeddings $z_i$ for DomainNet, ImageNet-C, and EuroSAT, you can isolate and test **DPE's dual-prototype mechanism** (without the 64-view crop loop—e.g., optimizing $(\hat t, \hat v)$ using single-view or neighborhood-smoothed entropy + $\mathcal{L}_{\text{align}}$) offline on cached embeddings to see how much of DPE's gain comes from prototype evolution vs. multi-view ensembling.
