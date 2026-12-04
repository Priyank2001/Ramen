# Supporting Literature — Track 4: Bypassing Noisy Parameter-Space Gradients

This folder collects papers and mathematical + plain-language deep dives motivated directly by our cosine-alignment and update-direction experiments on **Ramen**:
- [2026-11-18_grad_alignment/README.md](../new_experiments/2026-11-18_grad_alignment/README.md): Ramen's 39,936-D LayerNorm step has near-zero cosine similarity with the true-label cross-entropy gradient $g^{CE}$ on zero-shot-wrong images (`−0.035` on DomainNet, `+0.038` on ImageNet-C), and equal $1/|C|$ queue averaging drowns out the true-class queue on large label spaces (345–1,000 classes).
- [2026-11-30_update_direction/README.md](../new_experiments/2026-11-30_update_direction/README.md): Second label-free gradients derived from the same zero-shot head (augmentation consistency, GraTa, PCGrad, running mean) inherit the zero-shot error and hurt across datasets.

All six papers below explore **how to sidestep noisy high-dimensional entropy gradients**—by moving adaptation into key-value caches, sample-adaptive prototypes, transductive GMMs, derivative-free activation alignment, or angular feature-weight losses.

---

## Paper Index & Comparison Against Ramen

| # | Folder | Method & Paper | Adaptation Space | Backprop? | Uses $\hat y_i$? | Avoids $1/|C|$ Dilution? | Key Idea for Our Project |
|---|---|---|---|---|---|---|---|
| 1 | [01_TDA_Karmanov_CVPR2024](./01_TDA_Karmanov_CVPR2024/deepdive.md) | **TDA** (Karmanov et al., CVPR 2024) | Logit space (Pos + Neg key-value caches) | No | Yes (Pos) + Plausible mask (Neg) | Yes | Entropy-priority eviction; **negative cache** uses $P \le p_l$ (which is still mostly accurate even when top-1 $\hat y_i$ is wrong). |
| 2 | [02_DMN_Zhang_CVPR2024](./02_DMN_Zhang_CVPR2024/deepdive.md) | **DMN** (Zhang et al., CVPR 2024) | $D$-dim adaptive visual classifier $C^d$ via cross-attention | No (`DMN-ZS`) / Optional (`DMN`) | Yes (filing) | Yes | Cleanest foil to Ramen: same per-class memory layout, but synthesizes an **$L_2$-normalized class prototype per class** instead of averaging 39,936-D gradients across all $C$ queues. |
| 3 | [03_DPE_Zhang_NeurIPS2024](./03_DPE_Zhang_NeurIPS2024/deepdive.md) | **DPE** (Zhang et al., NeurIPS 2024) | $C \times d$ textual & visual prototype residuals | Prototype space only (not encoders) | Yes (queue) + **No** ($\mathcal{L}_{\text{align}}$) | Yes | **Cross-modal prototype InfoNCE ($\mathcal{L}_{\text{align}}$)** aligns visual and text prototypes without relying on the current image's potentially wrong $\hat y_i$. |
| 4 | [04_TransCLIP_Zanella_NeurIPS2024](./04_TransCLIP_Zanella_NeurIPS2024/deepdive.md) | **TransCLIP** (Zanella et al., NeurIPS 2024) | Black-box embedding space (GMM + 3-NN graph + KL anchor) | No (closed-form BMM) | Anchored via $\operatorname{KL}_\lambda(z_i\|\hat y_i)$ | Yes | **Shared diagonal covariance $\Sigma$** (worth `+10.4%` over isotropic on ImageNet!) fixes CLIP's embedding anisotropy; plug-and-play on cached embeddings. |
| 5 | [05_FOA_Niu_ICML2024](./05_FOA_Niu_ICML2024/deepdive.md) | **FOA** (Niu et al., ICML 2024 Oral) | Input prompts ($N_p=3$) via CMA-ES + `[CLS]` shifting | No (forward-only) | Entropy minor; **No** for main signal | Yes (no per-class queues) | Proves **multi-layer activation moment alignment** beats pure entropy by +18.5% (Table 5: `44.9%` vs `63.4%`), completely breaking prediction circularity. |
| 6 | [06_FWCA_Chuah_2024](./06_FWCA_Chuah_2024/deepdive.md) | **FWCA / CoMM** (Chuah et al., 2024) | Norm-layer affine params (like Ramen/TENT) | Yes | Yes ($\hat c_i$) | N/A | Proves mathematically **why $\nabla_s H(p)$ sharpens runner-up classes** near boundaries ($p_k > e^{-H(p)}$), directly explaining our broken-image findings in `04_broken_images.ipynb`. |

---

## Concrete Cheapest Experiments Suggested by This Reading

Because we already have **cached zero-shot CLIP embeddings, probabilities, and Ramen outputs** for DomainNet, ImageNet-C 5K, and EuroSAT, several decisive tests can be run **completely offline (no GPU backprop)** before writing any new GPU training loop:

1. **Offline Cache Baselines vs. Ramen (TDA, DMN-ZS, Online-TransCLIP):**  
   Replay TDA (positive + negative cache), DMN-ZS (sample-adaptive visual prototypes), and sliding-window TransCLIP directly on cached zero-shot embeddings for DomainNet, ImageNet-C 5K, and EuroSAT. This directly tests whether **leaving 39,936-D LayerNorm gradient space for 512-D prototype/logit space** beats Ramen—especially on large-$|C|$ datasets (DomainNet 345, ImageNet-C 1,000) where Ramen's $1/|C|$ averaging fails.
2. **Diagonal-Covariance Distance in CLIP Space (from TransCLIP Table 6d):**  
   Test whether whitening / diagonal-$\Sigma^{-1}$ Mahalanobis distance improves retrieval neighbor purity (`true_share_others`) over raw CLIP Euclidean distance—using the exact same diagnostic framework as [01_dino_keys_domainnet.ipynb](../new_experiments/2026-11-26_dino_keys/01_dino_keys_domainnet.ipynb).
3. **Verify Runner-Up Sharpening on Broken Images (from FWCA/CoMM Sec. 2.1):**  
   Check on cached zero-shot probabilities whether the broken zero-shot-right images in `04_broken_images.ipynb` systematically satisfy $p_{\text{runner-up}} > e^{-H(p)}$ (the exact condition where $-\nabla_s H(p)$ pushes up the runner-up class), and test whether replacing Shannon entropy with a single-target angular loss reduces breaks.
4. **Local Query-Conditioned Activation Shifting (from FOA Sec. 3.2):**  
   Since mixed-domain streams defeat FOA's single global shift vector $\mu_N^S - \mu_N(t)$, test shifting each image's embedding using the local mean of its nearest visual neighbors (same-domain proxy) toward a clean reference distribution—a zero-label, zero-pseudo-label signal.
