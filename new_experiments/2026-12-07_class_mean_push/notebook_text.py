"""
Dataset-specific prose for the generated notebooks (interpretation cells and chart titles), written from the
executed seed-0 v2 results. make_notebook.py imports INTERPRETATION and TITLES; edit here, then regenerate.

    from notebook_text import INTERPRETATION, TITLES
"""

TITLES = {
    'ImageNetC5K': dict(
        split='ImageNet-C: label-free arms gain by breaking fewer images, not by fixing more (only the ORACLE adds fixes)',
        domain='ImageNet-C: gain vs Ramen per corruption (points)',
        cancel='ImageNet-C: on zs-wrong images the push is a near-cancellation (net +0.006 from +0.046 / −0.040)',
        auc='ImageNet-C: no per-entry feature predicts which entries push toward the true class (all AUC ≈ 0.5)',
    ),
    'DomainNet': dict(
        split='DomainNet: cm_local is the only label-free arm that fixes more images than Ramen (+2,125)',
        domain='DomainNet: cm_local gains in all 6 domains; global class means lose on quickdraw',
        cancel='DomainNet: on zs-wrong images Ramen\'s net push points slightly away from the true class (−0.0046)',
        auc='DomainNet: no per-entry feature predicts helpful entries on zs-wrong images (AUC 0.49–0.51)',
    ),
}

INTERPRETATION = {
    'ImageNetC5K': """## 6. Interpretation

**What the numbers show (seed 0, floor 0.54 pts, domain-averaged).**
- Four label-free arms clear the floor, all narrowly: `cm_blend` +0.71 pts (+536 images), `cm_global` +0.69 (+517),
  `cm_local` +0.59 (+443), `cm_blend_trojan` +0.59 (+444). The prior best selector `zs_prob` is +0.51 (+384), just
  under the floor. The class-mean arms beat `zs_prob` by only +0.08 to +0.20 pts, below the floor: **no evidence that
  visual class means are better queue weights than zero-shot probabilities.**
- **Where the gain comes from (Section 4b):** every label-free arm that gains fixes *fewer* zero-shot errors than Ramen
  (96 to 644 fewer images) and breaks fewer zero-shot-right images (584 to 1,087 fewer). Their weight on the true-class queue rises 40–150×
  on zs-right images (0.0011 → 0.040–0.167, because there the top-ranked queue *is* the true queue) but only 4–7× on
  zs-wrong images (0.0010 → 0.0041–0.0069). Only the ORACLE `oracle_cm_true` adds fixes (+574) with 0.0134 on wrong images.
- The class-mean classifier alone is 5.56 pts *worse* than zero-shot (21.73% vs 27.29%), yet `cm_global` matches
  `zs_prob` as a queue weight: the gain is from soft concentration (N_eff 996 → 150–505), not from better labels.
  Concentration on *random* queues (`ctrl_perm`, same N_eff as `cm_global`) loses 0.50 pts.
- `cm_trojan` is null (−0.07; with k = 1 it only rescales each queue's single entry). Hard queue choice hurts:
  `cm_top1` −6.24, `cm_top5` −4.08, `zs_top1` −3.04 (the known hard-top-m dead end).

**Per-entry log (Section 5b).**
- On zs-wrong queries, entries pushing toward the true class (+0.0460 per query) and away from it (−0.0400) nearly
  cancel; the net +0.0060 comes from the ~1,000 "other" queues; the zero-shot queue (−0.0002) and the true-class queue
  (+0.0001) contribute almost nothing. 58.3% of zs-wrong queries get a net push toward the true class (87.6% of zs-right).
- No per-entry feature predicts which entries help: all AUCs 0.474–0.516 on zs-wrong queries (best: nearer entries,
  distance 0.476), and the ORACLE features too ("entry filed correctly" 0.507, "same class as query" 0.500).
  **Entry gating cannot work on ImageNet-C, whatever the feature.**
- The nearest entry in the true-class queue does help (68.6% of 53,076 cases, mean proj +1.44) and the query's own
  entry in the zero-shot queue hurts (43.5%, −1.27), but each is 1 of ~1,000 terms. Only picking the true queue pays
  (`oracle_true_q` +14.17), and that needs the label.

**What this does not show.** One seed; arms were not tuned. With k = 1 and β = 0 the "local" class mean is the single
nearest entry per queue, which can be the same photo under another corruption (a 13% same-photo neighbour rate was
found in `2026-12-06_sink_anatomy`); `cm_local` here is not checked with `exclude_groups`.

**Next step.** Seeds 1–4 for `cm_blend` / `cm_local` vs `zs_prob` (needs > 0.54 over `zs_prob`, not just over Ramen,
to count as a class-mean effect). Two untested arms aimed at keeping Ramen's fixes while cutting breaks: a broad + sharp
mixture $(1-\\alpha)\\hat g^{\\text{Ramen}} + \\alpha \\hat g^{\\text{sharp}}$, and β > 0 (distance-weighted queues).""",

    'DomainNet': """## 6. Interpretation

**What the numbers show (seed 0, floor 0.11 pts, domain-averaged).**
- `cm_local` is the best label-free arm: **+0.48 pts (+2,529 images)**, positive in all 6 domains (clipart +0.76,
  infograph +0.28, painting +0.38, quickdraw +0.45, real +0.22, sketch +0.81). `zs_prob` is +0.25 (+1,078),
  matching the known T3 result (+0.24); `cm_local` beats it by +0.24, about 2× the floor.
- **`cm_local` is the only label-free arm, on either dataset, that fixes more zero-shot errors than Ramen**
  (+2,125 fixed, −404 broken). `zs_prob` gains only by breaking fewer images (−23 fixed, −1,101 broken).
  Its weight on the true-class queue on zs-wrong images (0.0124) is no higher than `zs_prob`'s (0.0130), so the extra
  fixes are *not* explained by more true-queue weight; the mechanism is unmeasured (hypothesis: the β-weighted local
  means favour queues whose nearest entries are same-domain).
- Global class means hurt: `cm_global` −0.17 pts (−2,705 images; quickdraw −1.96), and even the ORACLE true-label
  global means are only +0.15 (quickdraw −1.05). Pooling a class over all domains mixes domains (consistent with
  `2026-11-22_domainnet_embeddings`); every class-mean classifier alone is below zero-shot (global 46.04%, local 52.72%,
  ORACLE 48.39% vs 55.37%). `cm_blend` +0.12 pts domain-averaged but −276 images pooled: null.
- `cm_trojan` −0.08 (null), `ctrl_perm` −0.21, hard queue choice hurts (`cm_top1` −4.59, `cm_top5` −1.91, `zs_top1` −1.26).

**Per-entry log (Section 5b).**
- On zs-wrong queries Ramen's net push points slightly *away* from the true class: −0.0046 per query (positive
  +0.0485, negative −0.0531); only 43.7% of zs-wrong queries are pushed toward their label (85.7% of zs-right).
- No per-entry feature predicts helpful entries on zs-wrong queries (AUC 0.488–0.509, ORACLE features included).
  On zs-right queries a little signal exists (class-mean margin 0.541, entry gradient norm 0.446), too weak to gate on.
- The 10 nearest true-class-queue entries help 67.9% of the time (mean proj +1.70); zero-shot-queue entries help 36.7%
  (−1.53). The query's own entry is among them in only 2.5% of rows: with fp16 priorities most late images are never
  written (the known freeze), so the DomainNet memory is mostly early-stream.

**What this does not show.** One seed, and `cm_local` was picked after the fact as the best of 7 label-free arms.
The run uses Ramen's default fp16 priorities (frozen memory); results with `priority_fp32` may differ.

**Next step.** Seeds 1–4 for `cm_local` vs `zs_prob` and `ramen` on DomainNet (and ImageNet-C), with a slim arm list
and no entry log. If it holds (> 0.11 over `zs_prob` on 5/5 seeds), log what the local means select (domain of the
top-weighted queues' entries) to explain the extra fixes.""",
}
