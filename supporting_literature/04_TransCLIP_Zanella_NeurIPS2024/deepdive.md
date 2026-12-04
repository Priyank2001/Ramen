# Deep Dive: TransCLIP — Boosting Vision-Language Models with Transduction (Zanella et al., NeurIPS 2024 Spotlight)

- **Paper:** *Boosting Vision-Language Models with Transduction*
- **Authors:** Maxime Zanella, Benoît Gérin, Ismail Ben Ayed
- **Venue:** NeurIPS 2024 (Spotlight) · `arXiv:2406.01837`
- **Local PDF:** [TransCLIP_2406.01837.pdf](./TransCLIP_2406.01837.pdf)
- **Official Code:** https://github.com/MaxZanella/transduction-for-vlms

---

## 1. The Plain-Language Intuition

Standard zero-shot CLIP classifies each test image **in isolation** (inductive inference): it compares image $x_i$ to the text embeddings and ignores all other test images.
**Transduction** flips this around: if you have a pool (or batch/window) of unlabeled test images from the same target dataset, their visual embeddings naturally form **clusters** in CLIP space!

* **Why standard vision-only clustering fails on VLMs:** Classical transductive methods (LaplacianShot, TIM, PT-MAP) cluster visual embeddings while completely ignoring CLIP's text encoder. Without language anchors, clusters drift and collapse—often scoring **worse** than plain zero-shot CLIP!
* **TransCLIP's core idea:** Treat all unlabeled test embeddings as a **Gaussian Mixture Model (GMM)** with **one Gaussian per class**, add a **nearest-neighbor graph smoothness penalty** (visually similar images should share the same class), and **tether every prediction to CLIP's zero-shot text probabilities via a KL-divergence anchor**.
* **No gradients, no backprop, closed-form guaranteed convergence:** TransCLIP never touches CLIP's weights—it operates purely as a black-box post-processor on the frozen 512-D embeddings. Using a clean optimization trick (**Block Majorize-Minimize**), all sample assignments update in parallel in closed form, running over **ImageNet + 10 datasets in ~14 seconds total** while gaining **+5.0% average accuracy** over zero-shot CLIP ViT-B/16!

---

## 2. Mathematical Formulation

### 2.1 Setup & Gaussian Mixture Likelihood
Let $\mathcal{D} = \mathcal{S} \cup \mathcal{Q}$ be the dataset indices ($\mathcal{S} = \emptyset$ in the pure zero-shot setting; $\mathcal{Q}$ is the set of unlabeled query images), with $K$ classes.
* Normalized visual embeddings: $f_i = \theta_v(x_i) \in \mathbb{R}^d$, $\|f_i\|_2 = 1$.
* Normalized text embeddings: $t_k = \theta_t(c_k) \in \mathbb{R}^d$, $\|t_k\|_2 = 1$.
* Zero-shot CLIP probability vector on the simplex $\Delta_K$ (Eq. 1):
  $$\hat y_{i,k} = \frac{\exp(\tau f_i^\top t_k)}{\sum_{j=1}^K \exp(\tau f_i^\top t_j)}, \qquad \hat y_i \in \Delta_K.$$

TransCLIP models visual embeddings in class $k$ as a multivariate Gaussian with **class-specific mean $\mu_k \in \mathbb{R}^d$** and a **shared diagonal covariance matrix $\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$**:
$$p_{i,k} = \Pr(f_i, k; \mu_k, \Sigma) \propto \det(\Sigma)^{-1/2} \exp\!\left(-\frac{1}{2}(f_i - \mu_k)^\top \Sigma^{-1}(f_i - \mu_k)\right).$$

> **Why a shared *diagonal* covariance $\Sigma$ matters enormously:**
> * Full per-class covariances ($K \times d \times d$) overfit wildly and don't scale to $K = 1{,}000$ classes.
> * Isotropic covariance ($\Sigma = \sigma^2 I_d$) treats all embedding dimensions equally—and Table 6d shows it **loses −10.4% on ImageNet** (`59.9%` vs `70.3%`)!
> * A **shared diagonal $\Sigma$** learns only $d$ variance parameters (e.g., 512 numbers), effectively re-weighting CLIP's anisotropic feature dimensions into a **data-adaptive Mahalanobis distance** $(f_i - \mu_k)^\top \Sigma^{-1} (f_i - \mu_k)$!

### 2.2 The Three-Term Objective Function (Eq. 2)
Let $z_i = (z_{i,1}, \dots, z_{i,K})^\top \in \Delta_K$ be the soft class assignment to optimize for each query image $i \in \mathcal{Q}$. TransCLIP minimizes:
$$\mathcal{L}_{\text{ZERO-SHOT}}(z, \mu, \Sigma) = \underbrace{-\frac{1}{|\mathcal{Q}|}\sum_{i\in \mathcal{Q}} z_i^\top \log(p_i)}_{\text{(1) GMM clustering}} \;-\; \underbrace{\sum_{i\in\mathcal{D}}\sum_{j\in\mathcal{D}} w_{ij}\, z_i^\top z_j}_{\text{(2) Laplacian graph reg.}} \;+\; \underbrace{\sum_{i\in\mathcal{Q}} \operatorname{KL}_\lambda(z_i \| \hat y_i)}_{\text{(3) Text-guided KL anchor}},$$
where:
* **Pairwise visual affinity:** $w_{ij} = \max(0, f_i^\top f_j)$, truncated to the **3 nearest neighbors** per sample for sparsity. Crucially, the $\max(0, \cdot)$ truncation keeps the affinity matrix $W = [w_{ij}]$ **positive semi-definite (PSD)** (or symmetric non-negative for the concave bound).
* **Parameterized KL divergence (Eq. 3):**
  $$\operatorname{KL}_\lambda(z_i \| \hat y_i) = z_i^\top \log z_i - \lambda z_i^\top \log \hat y_i, \qquad \lambda > 0.$$
  Notice this is standard KL when $\lambda = 1$ (default for zero-shot; $\lambda = 0.5$ for few-shot): $z_i^\top \log z_i$ is **negative entropy** (keeps assignments smooth/convex), while $-\lambda z_i^\top \log \hat y_i$ is **cross-entropy toward CLIP's zero-shot probabilities** (tethers clusters to text semantics).
* **Few-shot extension (Eq. 4):** Simply adds $-\frac{\gamma}{|\mathcal{S}|}\sum_{i\in\mathcal{S}} z_i^\top \log(p_i)$ with $z_i = y_i$ fixed to ground-truth one-hot labels for labeled shots $i \in \mathcal{S}$.

### 2.3 Block Majorize-Minimize (BMM) Derivation & Closed-Form Updates
The objective is alternatingly minimized over the three blocks $(z, \mu, \Sigma)$:

#### Step A: Decoupled $z$-update via Majorize-Minimize (Eq. 5)
With $(\mu, \Sigma)$ fixed:
* The GMM term and $\operatorname{KL}_\lambda$ term are **convex** in $z_i$ and decoupled across samples $i$.
* The Laplacian term can be written as $z^\top \Psi z$ with $\Psi = -W \otimes I_K$. Since $W \succeq 0$, $\Psi \preceq 0$, so $z^\top \Psi z$ is **concave** in $z$.
* Because a concave function always lies **below** its first-order Taylor tangent plane, at iterate $z^{(l)}$ we get a **tight linear upper bound (majorizer)**:
  $$z^\top \Psi z \;\le\; (z^{(l)})^\top \Psi z^{(l)} + \big(\Psi z^{(l)}\big)^\top (z - z^{(l)}).$$
* Replacing the quadratic Laplacian term by this linear bound **completely decouples** every sample $i$'s subproblem! Setting the Lagrangian derivative (with simplex constraint $z_i^\top \mathbf{1}_K = 1$) to zero yields the exact closed-form parallel update:
  $$z_i^{(l+1)} = \frac{\hat y_i^{\lambda} \odot \exp\!\left(\log(p_i) + \sum_{j \in \mathcal{D}} w_{ij} z_j^{(l)}\right)}{\left(\hat y_i^{\lambda} \odot \exp\!\left(\log(p_i) + \sum_{j \in \mathcal{D}} w_{ij} z_j^{(l)}\right)\right)^\top \mathbf{1}_K}.$$

Read that equation in plain English! In log-probability space, each sample $i$'s updated logit for class $k$ is literally a **sum of three votes**:
$$\log z_{i,k}^{(l+1)} = \underbrace{\lambda \log \hat y_{i,k}}_{\text{CLIP text prior}} \;+\; \underbrace{\log p_{i,k}(\mu_k, \Sigma)}_{\text{Mahalanobis GMM fit}} \;+\; \underbrace{\sum_{j \in \mathcal{N}_3(i)} w_{ij} z_{j,k}^{(l)}}_{\text{3-NN neighbor consensus}} \;-\; \text{const}.$$

#### Step B & C: Closed-Form $\mu$ and $\Sigma$ Updates (Eqs. 6 & 7)
With $z$ fixed, the objective is strictly convex in $\mu_k$ and $\Sigma^{-1}$, giving exact weighted-mean and weighted-variance M-steps (shown for zero-shot $\mathcal{S}=\emptyset$):
$$\mu_k = \frac{\sum_{i\in\mathcal{Q}} z_{i,k} f_i}{\sum_{i\in\mathcal{Q}} z_{i,k}}, \qquad \operatorname{diag}(\Sigma) = \frac{1}{|\mathcal{Q}|}\sum_{i\in\mathcal{Q}}\sum_{k=1}^K z_{i,k} (f_i - \mu_k)^{\odot 2}.$$
Initialization for zero-shot: $\mu_k$ starts as the mean of the **top-8 most confident** samples per class.

#### Convergence Guarantee (Theorem 1)
Because each block minimizes a tight quasi-convex majorizer with a unique solution, BMM monotonically decreases $\mathcal{L}(z, \mu, \Sigma)$ at every iteration and every limit point is guaranteed to be a coordinate-wise minimum.

---

## 3. Key Empirical Findings & Ablations

* **Zero-shot CLIP ViT-B/16 (11-dataset average, Table 1):** `65.3% → 70.3%` (**+5.0%**), including ImageNet `66.6% → 70.3%` (+3.7%), EuroSAT `48.3% → 65.1%` (+16.8%), SUN397 `62.5% → 68.9%` (+6.3%), DTD `43.5% → 49.5%` (+6.0%).
* **Domain Generalization on ImageNet OOD (ViT-B/16 w/ custom templates, Table 3):** ImageNet `68.8→71.5`, ImageNet-A `50.6→52.1`, ImageNet-V2 `62.3→63.4`, ImageNet-R `77.8→78.1`, ImageNet-Sketch `48.4→51.1` (OOD avg `+1.3%`).
* **Ablations (Table 6):**
  * Removing **text KL anchor** ($\lambda = 0$, Table 4) collapses 1-shot ImageNet from `69.8%` to `30.2%`!
  * Replacing **diagonal $\Sigma$ with isotropic $\Sigma$** (Table 6d) drops ImageNet from `70.3%` to `59.9%` (**−10.4%**).
  * Removing **$\Sigma$ updates** (Table 6a) drops EuroSAT from `65.1%` to `51.6%` (**−13.5%**).
* **Speed (Table 5):** **14.4 seconds** total across ImageNet + 10 datasets vs. `>150 min` for unsupervised prompt learning (UPL).

---

## 4. Strengths, Limitations & Failure Modes

| Strengths | Limitations / Caveats |
|---|---|
| Mathematically airtight: explicit objective, closed-form updates, provable monotonic convergence, zero gradient noise. | **Batch/offline transductive protocol**, not strictly single-sample online! Requires a pool $\mathcal{Q}$ of test samples (though can be adapted to an online sliding buffer / memory bank of the last $B$ samples). |
| **Shared diagonal $\Sigma$** directly fixes CLIP's embedding anisotropy (one of the biggest single wins in the paper). | Assumes a **balanced** Gaussian mixture (equal class priors in $p_{i,k}$). On strongly imbalanced streams like DomainNet (where class counts range 878–2,799) or mixed-domain streams (6 domains per class = multi-modal clusters!), a single Gaussian per class can struggle unless extended to multi-component/domain-aware mixtures or class priors $\pi_k$. |
| Purely black-box on embeddings—works even on 8B-parameter VLMs (EVA-CLIP-8B) and stacks on top of *any* adapted model (even Ramen!). | Cannot repair severely corrupted early-layer features because the visual encoder stays frozen. |

---

## 5. Direct Connection to Our Ramen Cosine Experiments

TransCLIP connects to **three** of our exact empirical observations:
1. **Why our earlier GMM experiment worked on EuroSAT (`2026-11-18_gmm_labels`):** TransCLIP reveals *why* naive GMM can fail on large-$K$ datasets like ImageNet/DomainNet unless you combine **(a) shared diagonal covariance $\Sigma$** (not isotropic!), **(b) the text-guided KL anchor $\lambda \log \hat y_i$**, and **(c) sparse 3-NN Laplacian smoothing**.
2. **Direct link to our distance/hubness experiments (`01_dino_keys_domainnet.ipynb`, `2026-11-21_hubness`):** Table 6d (`−10.4%` for isotropic vs diagonal $\Sigma$) shows Euclidean distance on raw CLIP embeddings is severely distorted by high-variance nuisance dimensions. Even if you keep Ramen's gradient cache, replacing Euclidean key distance $\|z_i - z_j\|_2$ with **diagonal-covariance Mahalanobis distance** $(z_i - z_j)^\top \Sigma^{-1} (z_i - z_j)$ (estimated online from the stream!) is a zero-label, mathematically principled test.
3. **Online-TransCLIP / Post-Ramen plug-in:** Since TransCLIP is purely black-box over embeddings and logits, you can test it **completely offline in seconds** on your cached DomainNet, ImageNet-C, and EuroSAT embeddings—both standalone (as a sliding-window online transductive baseline) and stacked *on top of* Ramen's adapted features/logits!
