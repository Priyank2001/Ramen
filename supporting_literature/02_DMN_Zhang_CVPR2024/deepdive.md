# Deep Dive: DMN — Dual Memory Networks (Zhang et al., CVPR 2024)

- **Paper:** *Dual Memory Networks: A Versatile Adaptation Approach for Vision-Language Models*
- **Authors:** Yabin Zhang, Wenjie Zhu, Hui Tang, Zhiyuan Ma, Kaiyang Zhou, Lei Zhang
- **Venue:** CVPR 2024 · `arXiv:2403.17589`
- **Local PDF:** [DMN_2403.17589.pdf](./DMN_2403.17589.pdf)
- **Official Code:** https://github.com/YBZh/DMN

---

## 1. The Plain-Language Intuition

Most CLIP adaptation methods only solve one problem: either zero-shot test-time adaptation (like TPT/TDA), or few-shot training (like CoOp), or training-free few-shot caching (like Tip-Adapter). **DMN** unifies all three with one simple architectural primitive: **turning a memory bank of image features into a custom, per-image classifier via cross-attention**.

* **How DMN differs from TDA / Tip-Adapter:**
  * TDA computes similarities to cached images and directly sums scalar votes into class logits.
  * DMN instead asks: *"For this specific test image $v$, what should the prototype vector for class 'dog', class 'cat', etc. look like?"* For each class $y$, it looks up the stored images in class $y$'s memory slot, weights them by how close they are to $v$, and **combines them into a sample-adaptive visual prototype $C_y^m$** (in the same $D$-dimensional space as CLIP's text classifier $C$).
  * Then it simply classifies $v$ using that custom visual classifier $C^m$ (dot product + softmax), and blends its probabilities with CLIP's text classifier!
* **Why "Dual" Memory?**
  1. **Dynamic Memory ($M^d$):** Continuously stores the lowest-entropy historical *test* features during inference (works even with **zero** labeled training data → **DMN-ZS**). Importantly, it appends the original CLIP text embedding $C$ as an extra slot in $M^d$, so when a class's memory is empty, it gracefully falls back to zero-shot CLIP.
  2. **Static Memory ($M^s$):** Optionally caches labeled *few-shot training* features separately so labeled data never gets diluted as the dynamic test memory fills up (→ **DMN-TF** if training-free, or **DMN** if residual linear projections are trained).

---

## 2. Mathematical Formulation

### 2.1 Setup
For a $C$-class task with frozen CLIP encoders producing $L_2$-normalized features:
* Test image feature: $v \in \mathbb{R}^D$ ($\|v\|_2 = 1$).
* Text classifier matrix: $C \in \mathbb{R}^{C \times D}$ (each row $L_2$-normalized).
* Zero-shot text prediction (Eq. 1, temperature omitted for brevity):
  $$P^t = \operatorname{Softmax}(v C^\top) \in \mathbb{R}^C.$$

### 2.2 Category-Split Memory & Min-Entropy Update
DMN allocates a category-split memory tensor $M \in \mathbb{R}^{C \times L \times D}$, where each class $y \in \{1,\dots,C\}$ has $L$ feature slots $M_y \in \mathbb{R}^{L \times D}$ initialized to zeros, alongside cached prediction entropies.

When test sample $v$ arrives:
1. Compute zero-shot pseudo-label $y = \arg\max_j P_j^t$ (Eq. 7) and its entropy $H(P^t)$.
2. Locate sub-memory $M_y$:
   * If there is an empty slot $i$, write $M_{y,i} = v$ (Eq. 2).
   * If all $L$ slots are full, find the slot $i^*$ with **maximum entropy**; if $H(P^t) < H(M_{y,i^*})$, overwrite $M_{y,i^*} = v$.

### 2.3 Cross-Attention ReadOut (Sample-Adaptive Classifier)
Given test feature $v$ and memory $M$, DMN synthesizes a **sample-adaptive classifier** $C^m = \operatorname{ReadOut}(v, M) \in \mathbb{R}^{C \times D}$ whose $y$-th class weight vector is (Eq. 4):
$$C_y^m = \omega_o\!\Big(\varphi\!\big(\omega_q(v)\,\omega_k(M_y)^\top\big)\,\omega_v(M_y)\Big),$$
where:
* $\varphi(x) = \exp\!\big(-\beta(1 - x)\big)$ is the sharpness-modulated similarity kernel.
* $\omega_q, \omega_k, \omega_v, \omega_o$ are residual projection layers (Eq. 6):
  $$\omega_*(x) = L_2\!\big(x + \operatorname{Linear}(x)\big),$$
  with $\operatorname{Linear}(\cdot)$ zero-initialized.

**Training-Free Collapse (DMN-ZS and DMN-TF):**
When no training is performed, $\operatorname{Linear}(\cdot) \equiv 0$, so every $\omega_*(x) = L_2(x) = x$ (identity on unit vectors!). Equation (4) simplifies cleanly to:
$$C_y^m = L_2\!\left(\sum_{i=1}^{L} \exp\!\big(-\beta(1 - v^\top M_{y,i})\big)\, M_{y,i}\right).$$
Look at what this is mathematically: **$C_y^m$ is a local, query-conditioned visual centroid for class $y$**, normalized onto the unit hypersphere!

### 2.4 Dynamic Memory with Text Anchor (DMN-ZS)
For the dynamic test memory $M^d$, DMN concatenates the text prototype $C$ as an $(L+1)$-th slot:
$$\widehat{M}^d = [M^d, C] \in \mathbb{R}^{C \times (L+1) \times D}, \qquad C^d = \operatorname{ReadOut}(v, \widehat{M}^d).$$
* **Why append $C$?** Early in the stream when $M_y^d = 0$, $C_y^d$ automatically reduces to the text prototype $C_y$ instead of a zero vector. As test images accumulate, $C_y^d$ smoothly interpolates between the text embedding and the most visually similar cached test images of class $y$.
* Note: $v$ is written to $M^d$ *before* readout, so the query can attend to itself (just like Ramen!).

The dynamic memory probability is then (Eq. 5 & 9):
$$P^d = \operatorname{M2P}(v, C^d) = \operatorname{Softmax}\!\big(v (C^d)^\top\big) \in \mathbb{R}^C.$$

### 2.5 Full Dual Memory Aggregation (Eq. 12)
When optional few-shot labeled data $M^s \in \mathbb{R}^{C \times K \times D}$ exists, DMN computes a separate static-memory readout $C^s = \operatorname{ReadOut}(v, M^s)$ and $P^s = \operatorname{Softmax}(v (C^s)^\top)$ so labeled shots are never diluted by unlabeled test samples. The final prediction is a probability ensemble:
$$P_{\text{dmn}} = \alpha_1 P^t + \alpha_2 P^d + \alpha_3 P^s.$$
In the **pure zero-shot TTA setting (DMN-ZS)**, $\alpha_3 = 0$ and $\omega_* = \text{id}$, giving a 100% training-free, gradient-free online adapter:
$$P_{\text{DMN-ZS}} = \alpha_1 \operatorname{Softmax}(v C^\top) + \alpha_2 \operatorname{Softmax}\!\big(v (C^d)^\top\big).$$

---

## 3. Mathematical Comparison: DMN-ZS vs. TDA

Both are training-free dynamic caches, yet their geometry differs subtly:
* **TDA** computes an **unnormalized sum of RBF similarities** per class: $s_y^{\text{TDA}} = \sum_{i} \varphi(v^\top M_{y,i})$, then adds it to CLIP logits. If class $y$ has more filled slots (class imbalance / early stream), $s_y^{\text{TDA}}$ can be larger purely from having more entries!
* **DMN-ZS** first constructs a **unit-normalized adaptive prototype** $C_y^d = L_2(\sum_i \varphi(v^\top M_{y,i}) M_{y,i})$, and *then* computes the cosine similarity $v^\top C_y^d \in [-1, 1]$.
  * Because $C_y^d$ is $L_2$-normalized, **a class with 10 filled slots does not automatically overpower a class with 1 filled slot**.
  * Furthermore, because $C^d$ is a single $D$-dimensional prototype per class, **probability calibration** via $\operatorname{Softmax}(\tau\, v (C^d)^\top)$ stays on the exact same scale as zero-shot CLIP's $\operatorname{Softmax}(\tau\, v C^\top)$!

---

## 4. Key Empirical Results

* **Zero-shot 11-dataset benchmark (DMN-ZS, zero external data, zero backprop):**
  * **CLIP-RN50:** Zero-shot `56.04%` → TPT `57.94%` → DiffTPT `59.94%` → CaFo (uses external synthetic data) `62.23%` → **DMN-ZS `63.71%`** (+7.67% over CLIP, +5.77% over TPT).
  * **CLIP-ViT-B/16 (ImageNet):** Zero-shot `66.73%` (Ensemble `68.34%`) → TPT `68.98%` → **DMN-ZS `72.25%`** (and `55.85%` on DTD vs `44.27%`, `74.49%` on Flowers vs `67.44%`).
* **OOD Robustness (ViT-B/16, from DPE Table 1 comparison):** ImageNet-Sketch jumps from `48.24%` (Ensemble) to **`53.20%`** (vs TDA `50.54%`, TPT `47.94%`).

---

## 5. Strengths, Limitations & Failure Modes

| Strengths | Limitations / Caveats |
|---|---|
| $L_2$-normalized class prototypes eliminate slot-count bias (unlike TDA's raw similarity sums) and avoid Ramen's $1/|C|$ dilution. | Self-write before readout: just like Ramen, writing $v$ into $M_{\hat y}^d$ before querying means $v$ matches itself with similarity $1.0$, which can reinforce a wrong pseudo-label $\hat y$ if $\beta$ is too large! |
| Appending text embedding $C$ to $\widehat{M}^d$ handles cold-start / unseen classes seamlessly. | Purely operates in CLIP's frozen feature space—cannot fix feature collapse inside early ViT layers under severe pixel corruptions (though works remarkably well on style/domain shifts like Sketch). |
| Cleanly bridges zero-shot TTA (`DMN-ZS`) and active/few-shot TTA (`DMN-TF` / `DMN`) via the separate static memory $M^s$. | Still relies on zero-shot pseudo-label $y = \arg\max P^t$ for filing, so systematic confusion sinks (like DomainNet quickdraw) can pollute queues. |

---

## 6. Direct Connection to Our Ramen Cosine Experiments

DMN-ZS is arguably the **cleanest direct architectural foil to Ramen**:
* **Same memory layout:** Both use category-split memory $M \in \mathbb{R}^{C \times L \times D}$ filed by zero-shot $\hat y_i$, and both weight retrieved entries by $\exp(-\beta d)$.
* **Key difference:** Ramen stores **39,936-D LayerNorm entropy gradients** and averages them equally across all $C$ queues; DMN-ZS stores **512-D visual embeddings**, builds a **separate $L_2$-normalized prototype per class**, and evaluates $v^\top C_y^d$ directly.
* **Why DMN's design directly avoids our two cosine failure modes:**
  1. No noisy, near-orthogonal 39,936-D LayerNorm step (`cos_step` $\approx 0$).
  2. No $1/|C|$ drowning of the true class on DomainNet (345 classes) or ImageNet-C (1,000 classes).
* **Bonus link to our "remaining route" (held-out labeled data):** DMN's **residual projections $\omega_*(x) = L_2(x + \operatorname{Linear}(x))$** offer a tiny, low-dimensional alternative to MGTTA—you could train $\omega_*$ on held-out domains so cross-attention retrieval aligns features cleanly, AND test `DMN-ZS` **completely offline on your cached DomainNet/ImageNet-C embeddings** in under a minute!
