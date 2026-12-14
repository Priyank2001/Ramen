# What kind of images does Ramen break? (2026-12-11)

**Question.** Which images does zero-shot CLIP get right and Ramen get wrong ("broken"), and how do they differ from the ones
Ramen fixes? This is descriptive only: offline, seed 0, from the October 3090 caches in `../results/`. Labels are used only to describe the images, and no method is tested.

| File | Job |
|---|---|
| `01_broken_anatomy.ipynb` | **results notebook**: data, sanity, composition, confidence, class moves, domains, classes, broken and fixed image grids, interpretation, glossary |
| `describe.py` | `BrokenProfile(ds)`: groups, `summary()`, `confidence()`, `moves()` / `move_split()` (the same move as fix vs break), `domains()`, `sources()`, `pairs()`, `destinations()`, `proto_cos()`; `report()` writes `tables/<ds>_*.csv` |
| `describe_out.txt` | printed output for CIFAR-10-C, CIFAR-100-C, ImageNet-C, DomainNet (EuroSAT: rerun `describe.py EuroSAT`) |
| `tables/` | CSV per dataset × part |
| `show_examples.py` | `ExampleGrid`: rows of 6 random images per class move $a\to b$, either broken (truth $a$) or fixed (truth $b$); `figs/<ds>_{broken_examples,fixed_same_moves,fixed_top_moves}.png`; every label checked against the cache |
| `plots.py` | one function per notebook chart |
| `notebook_text.py`, `make_notebook.py` | markdown cells and the notebook writer |
| `figs/` | the 15 image grids (5 datasets × 3) |

Run:
```bash
PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
$PY describe.py [DATASET ...]          # printed tables + tables/*.csv
$PY make_notebook.py && JUPYTER_PATH=/home/liyana/.local/share/jupyter $PY -m jupyter nbconvert --to notebook --execute \
    --inplace --ExecutePreprocessor.kernel_name=tta --ExecutePreprocessor.timeout=1800 01_broken_anatomy.ipynb   # ~3 min
```

## Findings (seed 0)

| | C10-C | C100-C | IN-C | DomainNet | EuroSAT |
|---|---|---|---|---|---|
| broken | 8,498 of 150,000 (5.7%) | 6,800 of 150,000 (4.5%) | 2,864 of 75,000 (3.8%) | 10,298 of 596,006 (1.7%) | 1,075 of 27,000 (4.0%) |
| fixed | 25,381 (16.9%) | 20,300 (13.5%) | 7,205 (9.6%) | 20,419 (3.4%) | 5,007 (18.5%) |
| zero-shot conf., median: broken / fixed / stable | 0.35 / 0.31 / 0.83 | 0.18 / 0.14 / 0.56 | 0.25 / 0.17 / 0.60 | 0.29 / 0.26 / 0.91 | 0.33 / 0.26 / 0.62 |
| zero-shot top-1 − top-2 margin, median: broken / fixed | 0.12 / 0.09 | 0.05 / 0.04 | 0.07 / 0.05 | 0.07 / 0.07 | 0.07 / 0.07 |
| Ramen's wrong class was zero-shot's #2 / in top 5 | 44% / 83% | 42% / 73% | 45% / 73% | 65% / 90% | 56% / 90% |
| Ramen conf. on its prediction, median: broken / fixed | 0.56 / 0.78 | 0.36 / 0.53 | 0.35 / 0.43 | 0.39 / 0.44 | 0.48 / 0.66 |
| broken landing in classes Ramen over-predicts (>1.5× true share) | 0% | 22% | 41% | 25% | 57% |

1. **Broken images were right by a hair.** Zero-shot was barely right on them: 77–95% have confidence below 0.5, with a median margin of 0.05–0.12.
   The images Ramen fixes come from the same low-confidence band (0.14–0.31). Images both get right sit at 0.56–0.91.
2. **Ramen moves them one class over.** In 73–90% of cases, Ramen's wrong class was already in zero-shot's top 5. It is a near neighbour of the true class
   (median prototype-neighbour rank 2–19), e.g. toy terrier → Miniature Pinscher, violin → cello, coffee cup → mug, woman → girl.
3. **The same class move both fixes and breaks** (corrected 2026-12-11, see below). A move $a \to b$ (zero-shot $a$, Ramen $b$)
   breaks images whose truth is $a$ and fixes those whose truth is $b$. On CIFAR-10-C, 7,970 of 8,498 broken images (93.8%) sit in moves
   that fix more than they break: frog → deer breaks 847 and fixes 1,123; bird → deer breaks 777 and fixes 1,612; automobile → truck breaks 846 and fixes 2,302.
   The share is 55.8% on CIFAR-100-C, 26.4% on EuroSAT, 22.5% on DomainNet and 5.8% on ImageNet-C. On the last two, the 21,718 / 24,633 distinct moves
   carry only a few images each. EuroSAT has real losing moves: river → highway breaks 137 and fixes 5; permanent → annual crop breaks 156 and fixes 38.
   **Correction:** the first version of this README called frog → deer, bird → deer and automobile → truck "one-way pulls". It set
   their breaks against the *reverse* move (deer → frog on true frogs). That compared two different moves; the fair comparison is the same move with
   the other truth, as above.
4. **Fragile classes.** Some classes lose most of what zero-shot got right: EuroSAT herbaceous vegetation 193 of 200 (96.5%, only 2 fixed) and permanent crop 196 of 359;
   C100 keyboard 340 of 932 (36%); IN-C gossamer-winged butterfly 22 of 32 and German Shepherd 16 of 25.
5. **Harder domains break more, but they also gain more.** The break rate (broken ÷ zero-shot right) is highest under noise (C10-C 19–21%, IN-C 22–25%) and DomainNet quickdraw (14.2% vs real 1.6%).
   Yet fixed outnumber broken in every domain (lowest: DomainNet real 1.11, IN-C brightness 1.21), so no domain is worth switching off.

**Reading.** Most broken images are not a separate kind of image. They are low-margin cases between neighbouring classes,
the same band the fixes come from, which is why confidence-based gates fail. On CIFAR the breaks are mostly the price of
moves that pay off. The only clearly systematic loss is a few class moves on EuroSAT (river → highway, permanent → annual crop).

## What the example images show (`figs/`)

- **Many breaks are ambiguous images where Ramen's class is defensible.** CIFAR-10-C bird → deer is mostly ostriches and emus (long-necked brown animals).
  Automobile → truck includes pickups and vans. ImageNet-C overskirt → gown shows ball gowns, and toy terrier → Miniature Pinscher shows a dog that looks like a min-pin.
  On DomainNet, house → barn and pear → teapot are quickdraw doodles that fit either class. EuroSAT river → highway shows straight, canal-like rivers, and permanent ↔ annual crop
  shows field patterns that look the same.
- **Brown, low-detail blobs go to deer** (CIFAR-10-C frog → deer, bird → deer). The same moves' fixed images are equally
  blurry deer, so the broken and fixed grids for one move look alike.
- **The most common fixes are clearer.** On DomainNet, zero-shot names a shape and Ramen names the object: squiggle → zigzag, envelope → pillow,
  ear → headphones (126 fixed, 3 broken), zigzag → stairs.
- **Photo-level clustering.** On CIFAR-10-C, the corrupted copies of one photo are broken together more often than chance:
  75.6% of broken images share their photo with another broken image, against 59.9% for a random draw of zero-shot-right images
  (1,084 vs 604 photos broken ≥3 times). On CIFAR-100-C the excess is smaller (68.1 vs 62.5%); on ImageNet-C there is none (58.1 vs 60.5%).
  The ImageNet-C rows repeat photos only because each pair has just 10–13 broken images.
