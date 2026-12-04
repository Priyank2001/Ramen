# Deep Dive: TDA — Training-Free Dynamic Adapter (Karmanov et al., CVPR 2024)

- **Paper:** *Efficient Test-Time Adaptation of Vision-Language Models*
- **Authors:** Adilbek Karmanov, Dayan Guan, Shijian Lu, Abdulmotaleb El Saddik, Eric Xing
- **Venue:** CVPR 2024 · `arXiv:2403.18293`
- **Local PDF:** [TDA_2403.18293.pdf](./TDA_2403.18293.pdf)
- **Official Code:** https://kdiaaa.github.io/tda/

---

## 1. The Plain-Language Intuition

Imagine you are classifying a stream of unfamiliar photos with CLIP, one image at a time, and you have **no labels** and **no time to run backpropagation**.

* **Why backprop TTA struggles:** Prompt-tuning methods like TPT generate 64 augmented crops per image and run backprop through CLIP's text encoder on every single test image (~13 hours on ImageNet). Worse, if you update weights with noisy entropy gradients, a single bad update can distort the model.
* **TDA's core idea:** Do **not** touch CLIP's weights at all. Instead, keep two tiny "cheat-sheet notebooks" (key-value caches) in embedding space as test images stream in:
  1. **Positive Cache ("Best examples so far"):** For each class, keep the $k$ (default $k=3$) most confident (lowest-entropy) test images seen so far. When a new test image arrives, check which stored images look visually similar to it and add a bonus score to their classes.
  2. **Negative Cache ("Definitely not these classes"):** When CLIP is *moderately* unsure about an image, it may not know the exact right class, **but it usually knows which 990+ classes the image is definitely NOT**. TDA stores moderately uncertain images along with a mask of their plausible vs. absent classes, so when a similar uncertain image arrives later, impossible classes get ruled out.
* **Result:** Pure matrix multiplication on top of frozen CLIP features. On ImageNet (50k images), TDA runs in **16 minutes** (vs. 12 min for zero-shot CLIP and 12h 50m for TPT) while beating TPT by **+2.7% to +3.1%** on ImageNet OOD benchmarks.

---

## 2. Mathematical Formulation

### 2.1 Setup & Zero-Shot CLIP
For an $N$-class task, let $E_v$ and $E_t$ be CLIP's frozen visual and textual encoders:
* Normalized image feature: $f_{\text{test}} = E_v(x_{\text{test}}) \in \mathbb{R}^{1 \times d}$, with $\|f_{\text{test}}\|_2 = 1$.
* Normalized text embeddings (ensemble of hand-crafted prompts): $W_c \in \mathbb{R}^{N \times d}$.
* Zero-shot logits and probabilities:
  $$s = f_{\text{test}} W_c^\top \in \mathbb{R}^{1 \times N}, \qquad p = \operatorname{softmax}(\tau s), \qquad H(p) = -\sum_{c=1}^{N} p_c \log p_c.$$

### 2.2 Adaptation Kernel (from Tip-Adapter)
Given cosine similarity $z \in [-1, 1]$ between a query image feature and a cached image feature, TDA maps similarity to an unnormalized affinity weight via:
$$A(z) = \alpha \exp\!\big(-\beta(1 - z)\big),$$
where $\alpha > 0$ scales the cache's logit contribution relative to CLIP's zero-shot logits, and $\beta > 0$ controls kernel sharpness (larger $\beta$ concentrates weight on very close visual neighbors).

Note the exact geometry on the unit hypersphere: since $\|f\|_2 = \|q\|_2 = 1$,
$$\|f - q\|_2^2 = 2(1 - f q^\top) \implies A(f q^\top) = \alpha \exp\!\left(-\frac{\beta}{2}\|f - q\|_2^2\right).$$
So $A(\cdot)$ is a standard **Gaussian RBF kernel** over unit-normalized CLIP embeddings.

### 2.3 Positive Cache $\{Q_p, \hat L_p\}$
For each class $c \in \{1, \dots, N\}$, TDA maintains a **min-entropy priority queue** of capacity $k$ (default $k = 3$ shots per class):
* Each entry stores key $q \in \mathbb{R}^d$ (image feature), value $\hat l \in \{0, 1\}^N$ (one-hot hard pseudo-label $\arg\max_c p_c$), and its entropy $H$.
* **Update rule** when $x_{\text{test}}$ arrives with pseudo-label $\hat c$ and entropy $H_{\text{test}}$:
  1. If queue $\hat c$ has fewer than $k$ entries, insert $(f_{\text{test}}, \hat l, H_{\text{test}})$.
  2. If queue $\hat c$ is full, find the stored entry $q_{\text{ent}}$ with maximum entropy in queue $\hat c$. If $H_{\text{test}} < H(q_{\text{ent}})$, replace $q_{\text{ent}}$ with $f_{\text{test}}$; otherwise discard.
* **Prediction (Eq. 3):** Stacking all stored keys into $Q_p \in \mathbb{R}^{M_p \times d}$ and one-hot values into $\hat L_p \in \{0,1\}^{M_p \times N}$:
  $$P_{\text{pos}}(f_{\text{test}}) = A(f_{\text{test}} Q_p^\top)\,\hat L_p.$$

Mathematically, for each class $c$, the $c$-th entry of $P_{\text{pos}}$ is a **Nadaraya-Watson / Parzen kernel density vote**:
$$\big[P_{\text{pos}}(f_{\text{test}})\big]_c = \alpha_p \sum_{q \in \mathcal{Q}_{p,c}} \exp\!\big(-\beta_p(1 - f_{\text{test}} q^\top)\big).$$

### 2.4 Negative Cache $\{Q_n, \hat L_n\}$
Positive caches amplify errors when a confident pseudo-label is wrong. To counteract noise, TDA adds a second per-class priority queue of capacity $\tilde k$ (default $\tilde k = 2$) specifically for **moderately uncertain** samples:
* **Admission filter (Eq. 5):** A sample enters the negative cache only if its normalized entropy lies in a middle band:
  $$\gamma(f_{\text{test}}): \quad \tau_l < H(f_{\text{test}} W_c^\top) < \tau_h, \qquad [\tau_l, \tau_h] = [0.2, 0.5].$$
  * *Why not $< \tau_l$?* Very low entropy samples are already confident (handled by the positive cache).
  * *Why not $> \tau_h$?* Very high entropy samples are near-uniform noise where even "absent" classes are unreliable.
* **Negative pseudo-label mask (Eq. 4):** Using probability threshold $p_l = 0.03$:
  $$\hat L_n = -\mathbb{1}\big[p_l < P(Q_n)\big] \in \{0, -1\}^{M_n \times N}.$$
* **Negative cache prediction (Eq. 6):**
  $$P_{\text{neg}}(f_{\text{test}}) = -A(f_{\text{test}} Q_n^\top)\,\hat L_n.$$

> **Subtle Mathematical Note on the Sign in Eqs. (4) & (6):**
> At first glance, writing $\hat L_n = -\mathbb{1}[p_l < P(Q_n)]$ and $P_{\text{neg}} = -A(f_{\text{test}} Q_n^\top)\hat L_n$ produces a **positive** vector $+A(f_{\text{test}} Q_n^\top)\mathbb{1}[p_l < P(Q_n)]$ on the classes *above* $p_l$, and $0$ on classes $\le p_l$. Why is this still "negative learning"?
> Because softmax / argmax is **invariant to adding a constant across all classes**! Letting $a_j = A(f_{\text{test}} q_j^\top)$:
> $$+a_j \mathbb{1}[P_c(q_j) > p_l] \;=\; a_j \cdot \mathbf{1} \;-\; a_j \mathbb{1}[P_c(q_j) \le p_l].$$
> Up to the class-independent constant $a_j \mathbf{1}$, boosting the few plausible classes ($P > 0.03$) by $+a_j$ is **mathematically identical** to penalizing all the absent classes ($P \le 0.03$) by $-a_j$ — effectively pruning the 990+ impossible classes when a test image falls near a moderately uncertain cluster.

### 2.5 Final Prediction (Eq. 7)
$$P_{\text{TDA}}(f_{\text{test}}) = f_{\text{test}} W_c^\top + P_{\text{pos}}(f_{\text{test}}) + P_{\text{neg}}(f_{\text{test}}).$$
Notice: **zero gradients, zero backpropagation, zero weight modifications**.

---

## 3. Key Empirical Findings & Ablations

* **ImageNet OOD benchmark (CLIP-ViT-B/16):** Zero-shot CLIP `59.42%` → TPT `60.81%` → **TDA `63.89%`** (+4.47% over zero-shot; ImageNet-A jumps from `49.89%` to `60.11%`).
* **Cross-domain benchmark (10 datasets, ViT-B/16):** Zero-shot `64.59%` → TPT `65.10%` → **TDA `67.53%`** (EuroSAT `50.42% → 58.00%`).
* **Positive vs. Negative cache ablation (ImageNet, RN50):** Zero-shot `59.81%` → Positive only `60.82%` → Negative only `60.83%` → Combined `61.35%`. Both caches contribute roughly equally and are complementary.
* **Shot capacity sensitivity (Fig. 4):** Optimal capacity is tiny ($k = 3$ positive, $\tilde k = 2$ negative). Making the negative cache larger *hurts* because it admits higher-entropy, noisier entries.

---

## 4. Strengths, Limitations & Failure Modes

| Strengths | Limitations / Caveats |
|---|---|
| Completely eliminates noisy parameter-space gradients (0 backprop). | Frozen visual encoder: if a severe corruption (like Gaussian noise or quickdraw) collapses CLIP's embedding geometry itself, a logit-space cache cannot repair the representation. |
| No $1/|C|$ dilution: each class's score is summed over *its own* neighbors, weighted sharply by visual similarity $A(f q^\top)$. | Sensitive to early-stream errors if the wrong class fills a queue before cleaner samples arrive (though entropy-priority eviction gradually cleans it). |
| Very cheap: $O(N \cdot k \cdot d)$ matrix multiply per sample; batch size = 1 natively. | Thresholds ($p_l=0.03$, $[\tau_l,\tau_h]=[0.2,0.5]$, $\alpha, \beta$) were tuned on ImageNet validation and may miscalibrate on datasets with very different class counts $N$ (e.g., 10 vs. 1,000 classes). |

---

## 5. Direct Connection to Our Ramen Cosine Experiments

In our Ramen analysis ([2026-11-18_grad_alignment/README.md](file:///home/priyank1/Projects/Ramen/new_experiments/2026-11-18_grad_alignment/README.md)), we found two structural defects in Ramen's memory:
1. **Equal $1/|C|$ queue averaging** drowns out the true-class queue (1/345 on DomainNet, 1/974 on ImageNet-C).
2. **Storing FIFO entropy gradients** fills queues with mediocre/noisy entries (and freezes on DomainNet due to fp16 priority overflow) and takes steps in 39,936-D LayerNorm space that are near-orthogonal to $g^{CE}$.

**What TDA teaches us for Ramen:**
* **Entropy-priority eviction** (keeping the top-$k$ lowest-entropy samples per class instead of FIFO) directly improves queue purity without needing ground-truth labels.
* **Logit-space retrieval doesn't suffer $1/|C|$ dilution** because each retrieved neighbor votes directly for its class coordinate rather than getting averaged into one shared 39,936-D parameter vector.
* **Negative cache as a label-free pruning signal:** Even when CLIP's top-1 zero-shot prediction is wrong (the exact 47% of DomainNet images where Ramen's own-entropy gradient has cosine $-0.363$), the set of classes with $P \le 0.03$ is still mostly right! That suggests a cheap, zero-backprop baseline (and a potential hybrid with Ramen) that can be tested **offline on your already-cached zero-shot CLIP embeddings** in seconds.
