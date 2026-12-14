## Interpretation

**Sanity.** The re-run reproduces the cached Ramen run exactly: 100.00% identical predictions on 75,000 images. Rebuilding each captured image's
adapted encoder in fp32 gives Ramen's prediction for 594 of 600 images; the 6 misses are near-ties (top-2 gap ≤ 0.03 logit units). So the maps
in columns 4–5 are those of the encoder that made Ramen's prediction.

**What the pictures show.**
- *Ramen does not change where the encoder looks in any systematic way.* The zero-shot map and Ramen's map share the same bright patches in almost
  every row, fixed and broken alike. Median correlation is 0.79 (fixed), 0.80 (broken) and 0.86 (unchanged); about 16% of the relevance mass changes
  place for fixed and broken images, 13% for unchanged ones.
- *The encoder update reshapes the map by the same amount whatever the outcome.* With the class held fixed, Ramen's per-image LayerNorm step alone
  leaves a correlation of 0.86 for fixed, broken and unchanged images. The extra change in fixed and broken images comes from the class switching
  (0.92–0.94 when only the class changes), and notebook 01 found that switching class barely changes these maps anyway.
- *No move onto the object.* The share of the map on the object (top 20% of the clean image's true-class map) is 0.250 → 0.256 for fixed images,
  0.262 → 0.263 for broken, 0.268 → 0.265 for unchanged. Ramen fixes images without making the encoder look at the object more.
- Individual rows can differ (the king penguin under gaussian noise: correlation 0.51, Ramen's map lights up the penguin). They are the tail, not
  the rule: the 10th percentile of map correlation is 0.59 for fixed images (0.67 broken, 0.73 unchanged).

**What does differ: the classes.** Ramen's prediction changes mostly between near-neighbour classes. For the 2,864 broken images, Ramen's wrong
class has median text cosine 0.756 to the true class (banana → jackfruit, handkerchief → dishcloth, breakwater → pier, squirrel monkey → patas
monkey), against 0.715 between zero-shot errors and their true class and 0.626 for random class pairs. For the 7,205 fixed images, the zero-shot
error was itself close to the truth (0.731). Of the fixed images, 1,443 (20.0%) were zero-shot sink errors; Ramen fixes 1,443 of the 12,824 sink
errors (11.3%).

**Reading.** At this resolution Ramen acts on the *feature*, not on the spatial attention: its LayerNorm step moves the final feature (cosine to
the zero-shot feature 0.87 for fixed images, 0.91 for unchanged) and re-ranks close classes, while the relevance map, which on CLIP mostly tracks
where the encoder is salient (notebook 01), stays put. Whether a fix or a break happens is then decided by which way the feature moved between
neighbouring classes, which is consistent with the earlier finding that Ramen's step runs along the decision boundary (gradient-alignment notes).

**Limits.** One seed, 200 images per category (random out of 7,205 / 2,864 / 35,619). One attribution method, whose maps are largely class-agnostic
on CLIP, so a change in *which class's evidence* is used may not show in them. Text cosine is only a proxy for semantic closeness.
