# Pre-registration — CIFAR-10-C blur / weather / digital groups under different stream protocols (2026-12-02)

Written before any blur/weather/digital stream result. Follow-up to `PREREGISTRATION.md` (noise group), whose result
is known: noise average stable across protocols (all within floor), shot +1.90 after gaussian, impulse flat.

## Groups (CIFAR-10-C standard grouping, severity 5, 10,000 images per corruption)
| Group | Forward order (seq_fwd) | Reversed (seq_rev) |
|---|---|---|
| blur | defocus → glass → motion → zoom | zoom → motion → glass → defocus |
| weather | snow → frost → fog → brightness | brightness → fog → frost → snow |
| digital | contrast → elastic → pixelate → jpeg | jpeg → pixelate → elastic → contrast |
| noise (done) | gaussian → shot → impulse | impulse → shot → gaussian |

## Runs (ViT-B/32, B = 100, paper config K = 7,500, k = 50, β = 5, lr 0.01, fp16 priorities, seeds 0–4)
Per group: independent (reset per corruption), seq_fwd, seq_rev (never reset), mixed (one shuffled stream of the
group's 40,000 images). Reference: mixed_15 (paper protocol, cached). Seed 0 mixed with fp32 priorities as a check
(40,000 < 65,520, so no fp16 freeze is expected; only queue-full eviction order could differ).

## Hypotheses
- G1 (sanity, must hold exactly): the first corruption of seq_fwd / seq_rev gives predictions identical to independent.
- G2 (stability): for every group, no protocol differs from independent on the group average by more than the floor
  (as for noise).
- G3 (transfer needs similarity): in the sequential streams, per-corruption gains over independent above the floor
  appear only where the previous corruptions look alike. Prediction: blur (defocus, motion, zoom are all low-pass blurs)
  shows a gain on at least one later corruption; weather and digital (heterogeneous corruptions) show none.
- G4 (paper protocol): mixed_15 − independent on each group average is within the floor (as noise: +0.14).

## Decision rule
Paired per-seed difference; real if |mean| > noise floor = 2 × (max − min) over seeds 0–4 of the reference protocol
(independent unless stated). Report mean ± s.d., k of 5 seeds with the same sign, fixed/broken images per seed.
