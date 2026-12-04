# Deep Dive: FWCA / CoMM — Feature-Weight Cosine Alignment (Chuah et al., 2024)

- **Paper:** *Enhanced Online Test-time Adaptation with Feature-Weight Cosine Alignment*
- **Authors:** WeiQin Chuah, Ruwan Tennakoon, Alireza Bab-Hadiashar (RMIT University)
- **Venue:** Preprint (`arXiv:2405.07171`, May 2024)
- **Local PDF:** [FWCA_2405.07171.pdf](./FWCA_2405.07171.pdf)
- **Official Code:** https://github.com/waychin-weiqin/CoMM

---

## 1. The Plain-Language Intuition

This paper directly puts **Entropy Minimization (EM)**—the exact loss function inside TENT and Ramen—under a mathematical microscope and diagnoses **two structural bugs** in its gradients:

1. **Bug 1 — "Multi-class gradient ambiguity" near decision boundaries (Fig. 1):**  
   You might assume that minimizing softmax entropy $H(p)$ always increases the logit of the top-1 class and pushes down all other classes. **That is mathematically false!**  
   When an image sits near a decision boundary (e.g., 45% frog, 40% cat, 15% others), the negative entropy gradient $-\nabla_s H(p)$ actually has **positive entries for BOTH frog AND cat** (every class whose probability exceeds a threshold gets pulled *up*!). So a single EM step pulls the feature vector toward *multiple competing classes at once*, creating confusion.
2. **Bug 2 — Entropy is a poor correctness indicator & vanishes on overconfident errors (Fig. 2):**  
   On corrupted out-of-distribution data (CIFAR-10-C sev. 5), entropy has a mediocre AUROC (`0.761`) for separating correct vs. incorrect predictions because many wrong predictions still have low entropy—and near-zero entropy means near-zero gradient, so confident samples stop contributing learning signal. By contrast, the **cosine similarity between the feature vector $z_i$ and the classifier weight vector $\omega_c$** separates correct from wrong predictions much more cleanly (reported AUROC `0.993` on CIFAR-10-C with WRN-40-2).

**CoMM's proposed fix:** Replace entropy minimization with **Cosine Max-Min ($\mathcal{L}_{\text{CoMM}}$)**—a contrastive/cross-entropy-like objective directly on **feature-weight cosine similarities** that explicitly pulls the feature $z_i$ toward **one** class weight vector ($\omega_{\hat c_i}$) while actively pushing it away from *all* other class weight vectors ($\omega_{j \ne \hat c_i}$).

---

## 2. Mathematical Formulation

### 2.1 Why Entropy Minimization Has Ambiguous Logit Gradients (The Exact Calculus)
Let $s \in \mathbb{R}^C$ be logits, $p = \operatorname{softmax}(s)$, and $H(p) = -\sum_{c=1}^C p_c \log p_c$.
Differentiating $H(p)$ with respect to logit $s_k$ gives the classic identity:
$$\frac{\partial H(p)}{\partial s_k} = -p_k \Big(\log p_k + H(p)\Big).$$
Look closely at the **descent direction** $-\frac{\partial H}{\partial s_k} = p_k (\log p_k + H(p))$:
* Logit $s_k$ is **increased** whenever $\log p_k + H(p) > 0$, i.e., whenever:
  $$p_k > e^{-H(p)} = \frac{1}{\text{Perplexity}(p)}.$$
* **Concrete example:** Suppose $C = 10$ classes with $p = (0.45, 0.40, 0.05, \dots)$. Then $H(p) \approx 1.24 \implies e^{-H(p)} \approx 0.29$.
  * Both class 1 ($0.45 > 0.29$) **and** class 2 ($0.40 > 0.29$) satisfy $p_k > e^{-H(p)}$!
  * Therefore, gradient descent on $H(p)$ **increases BOTH $s_1$ and $s_2$ simultaneously**!
* Compare that to **Cross-Entropy** toward a single target $y$: $-\frac{\partial \mathcal{L}_{\text{CE}}}{\partial s_k} = \mathbb{1}[k = y] - p_k$, which is **strictly positive ONLY for $k = y$** and strictly negative for *every* other class $k \ne y$!

*(This elementary derivation is the exact mathematical mechanism behind Figure 1 in Chuah et al.—and directly confirms the hypothesis you wrote down in `2026-11-18_grad_alignment/README.md` about why low-confidence zero-shot-right images have lower $\cos(g^{\text{self}}, g^{\text{CE}})$!)*

### 2.2 Feature-Weight Cosine Similarity & Predicted Class
For a model $h = g \circ f$ with feature vector $z_i = f(x_i) \in \mathbb{R}^D$ and linear classifier weight rows $\omega_c \in \mathbb{R}^D$ (biases omitted):
$$\cos\!\big(\theta_{(\omega_c, z_i)}\big) = \frac{\omega_c \cdot z_i}{\|\omega_c\|_2 \|z_i\|_2}, \qquad \hat c_i = \arg\max_c \cos\!\big(\theta_{(\omega_c, z_i)}\big).$$
*(Note: in CLIP, $z_i$ and text embeddings $w_c$ are already $L_2$-normalized, so $\cos(\theta_{(w_c, z_i)}) = z_i^\top w_c$ is literally the unscaled CLIP logit!)*

### 2.3 Two Cosine Objectives: CoM vs. CoMM
1. **Ablation baseline — CoM (Cosine Max, Eq. 5):** Only pulls $z_i$ toward $\omega_{\hat c_i}$:
   $$\mathcal{L}_{\text{CoM}} = \frac{1}{N}\sum_{i=1}^N \arccos\!\Big(\max_c \cos(\theta_{(\omega_c, z_i)})\Big).$$
2. **Proposed dual objective — CoMM (Cosine Max-Min, Eq. 4):** Pulls $z_i$ toward $\omega_{\hat c_i}$ while pushing it away from all other $\omega_j$:
   $$\mathcal{L}_{\text{CoMM}} = -\frac{1}{N}\sum_{i=1}^N \log \frac{\cos(\theta_{(\omega_{\hat c_i}, z_i)})}{\sum_{j=1}^C \cos(\theta_{(\omega_j, z_i)})}.$$

> **Important Mathematical Caveat on Eq. (4):**
> Written literally as $\log \frac{\cos(\theta_{\hat c_i})}{\sum_j \cos(\theta_j)}$, this expression is only well-defined when the cosines are strictly positive (e.g., after ReLU activations on CNNs where $z_i \ge 0$ and weights produce positive cosines, or when wrapped in $\exp(\cdot/\tau)$ or shifted/clamped in code). On **CLIP** (where $z_i, w_c \in \mathbb{R}^{512}$ have both positive and negative coordinates and $\cos(w_j, z_i)$ can be negative), you **must** either exponentiate (which turns it into temperature-scaled hard pseudo-label cross-entropy over unit-normalized cosine logits, $-\log\frac{\exp(s_{\hat c_i}/\tau)}{\sum_j \exp(s_j/\tau)}$) or shift/clamp cosines to $(0, 2]$ before taking $\log$.
>
> **Why CoMM behaves more smoothly than raw Hard Pseudo-Labeling (PL) on standard logits:**
> Standard PL applies cross-entropy to unnormalized dot products $\omega_c \cdot z_i = \|\omega_c\|\|z_i\|\cos\theta$. When $\|z_i\|$ is large or unconstrained, gradients can explode or satisfy the loss merely by inflating feature norm $\|z_i\|$ without rotating $z_i$ toward $\omega_{\hat c_i}$. Optimizing pure **cosine similarity** removes the radial norm shortcut and forces purely **angular** updates—giving the "less aggressive, better-regularized" trajectory the authors show in Fig. 4 & 5 (especially at small batch sizes like BS=8).

---

## 3. Key Empirical Findings

Adapting only normalization-layer affine parameters via SGD (exact same trainable subset as TENT/Ramen):
* **CIFAR-10-C (WRN-40-2, Table 1):** Source error `18.3%` → TENT `11.5%` → **CoMM `10.0%`**.
* **CIFAR-100-C (WRN-40-2, Table 2):** Source error `46.8%` → TENT `35.3%` → **CoMM `32.5%`**.
* **ImageNet-C (ResNet-50, Table 3):** Source error `82.0%` → TENT `57.4%` → **CoMM `53.9%`** (ResNet-18: `86.2% → 67.2% → 62.3%`).
* **DomainNet (ResNet-50, Table 5):** Source error `78.54%` → TENT `77.40%` → **CoMM `73.50%`** (notably Quickdraw drops from `96.69%` to `87.70%` vs TENT `92.86%`).
* **Ablation (Table 6):** CoM (pull only) barely matches EM (`67.77%` vs `67.22%` on ImageNet-C); **CoMM (pull + push)** drops error to **`62.33%`** (`−4.89%`).
* **Small batch resilience (Fig. 5, ImageNet-C BS=8):** PL collapses to `12.7%` acc, EM drops to `23.7%`, while CoMM holds **`41.8%`**.

---

## 4. Strengths, Limitations & Failure Modes

| Strengths | Limitations / Caveats |
|---|---|
| Gives a crystal-clear geometric explanation of **why entropy gradients fail near decision boundaries** (multiple positive logit gradients). | **Still targets the top-1 pseudo-label $\hat c_i$!** If the model's initial prediction $\hat c_i$ is *wrong*, CoMM's gradient STILL points toward the wrong class—so it cannot by itself turn a negative cosine on zero-shot-wrong images into a positive cosine. |
| Decoupling angle from feature norm prevents norm-inflation shortcuts and makes small-batch updates much more stable than EM or unnormalized PL. | **CLIP already uses $L_2$-normalized cosine logits** ($s_c = 100\, z^\top w_c$)! So the norm-decoupling advantage over CNN classifiers is smaller on CLIP than on ResNet/WRN, though the **EM vs. single-target angular loss** difference (fixing Bug 1!) *still applies 100% to CLIP*. |
| Zero extra forward passes, zero external memory, drop-in replacement for $H(p)$ in any gradient-based TTA loop. | Eq. (4) as printed lacks a positivity safeguard ($\exp$ or shift) for negative cosines—important to handle carefully if implementing on CLIP. |

---

## 5. Direct Connection to Our Ramen Cosine Experiments

This paper connects to **two very specific puzzles** in [2026-11-18_grad_alignment/README.md](file:///home/priyank1/Projects/Ramen/new_experiments/2026-11-18_grad_alignment/README.md):

1. **Explains your "broken images" finding (Section 4 / Notebook 04):**  
   In `04_broken_images.ipynb`, you found that zero-shot-right images that Ramen breaks had median $p(\text{true}) \approx 0.25\text{–}0.32$ and notably lower $\cos(g^{\text{self}}, g^{\text{CE}})$ (`0.71–0.82` vs `0.88–0.92` for kept images), and you wrote:
   > *"That at low confidence entropy partly sharpens the runner-up is a hypothesis, not measured."*
   
   Section 2.1 above proves this mathematically: whenever $p_{\text{runner-up}} > e^{-H(p)}$, Shannon entropy **literally sharpens the runner-up class alongside the true class**, reducing $\cos(g^{\text{self}}, g^{\text{CE}})$ even when the zero-shot prediction is right!
2. **Concrete drop-in test for Ramen's stored gradients:**  
   What happens if Ramen stores gradients of a **single-target cosine loss** (e.g., $\mathcal{L}_{\text{CoMM}}$ or temperature-scaled cosine CE toward $\hat y_i$, where temperature $\tau$ is softer than CLIP's sharp 100) instead of Shannon entropy $H(p)$?
   * **Expected effect on zero-shot-right images:** Eliminates runner-up sharpening, pushing $\cos(g^{\text{self}}, g^{\text{CE}}) \to 1.00$ even at low confidence ($p \approx 0.25\text{–}0.35$).
   * **Honest expectation on zero-shot-wrong images:** Because it still targets $\hat y_i$, it will *still* be anti-aligned on wrong images—so it can reduce **breaks** and strengthen cleaner class queues, but won't magically redirect wrong images on its own without fixing Ramen's $1/|C|$ retrieval dilution or adding a non-circular signal.
