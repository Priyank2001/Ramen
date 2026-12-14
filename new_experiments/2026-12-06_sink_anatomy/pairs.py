"""
Image paths in the row order of the cached runs, and the clean ImageNet val image behind every ImageNet-C image.

    from pairs import corrupted_rows, clean_rows
    inc = corrupted_rows()   # DataFrame, 75,000 rows in the seed-0 NoAdapt order: path, label, domain, clean_idx
    cln = clean_rows()       # DataFrame, 50,000 rows in labels.csv order (= sample_idx of the VLMB_ImageNet cache)
    cln.loc[inc.clean_idx]   # the clean partner of each corrupted row

Pairing: ImageNet-C keeps the original file names (ILSVRC2012_val_XXXXXXXX.JPEG). The clean images on disk were extracted from
the HF parquet in row order (file NNNNNN.jpg = row NNNNNN), and the parquet keeps each image's original file name, so
name -> clean index is exact. Both labels are in sorted-wnid order and are checked to agree.
"""
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
DATA = os.path.expanduser('~/data')
PARQUET = '/data/priyank1/downloads/imagenet_val/validation-*.parquet'
RESULTS = os.path.join(ROOT, 'new_experiments', 'results')
OUT = os.path.join(RESULTS, 'sink_anatomy')
NOADAPT = os.path.join(RESULTS, 'ImageNetC5K_clip_vitbase16_mixed_nall_bs100_s0_NoAdapt.pkl')


def clean_rows():
    base = os.path.join(DATA, 'imagenet')
    with open(os.path.join(base, 'labels.csv')) as f:
        rows = [(os.path.join(base, 'val', r['path']), int(r['label'])) for r in csv.DictReader(f)]
    return pd.DataFrame(rows, columns=['path', 'label'])


def original_names():
    """Original ILSVRC file name of every clean row (from the parquet's image.path column, in row order)."""
    cache = os.path.join(OUT, 'clean_original_names.npy')
    if os.path.exists(cache):
        return np.load(cache, allow_pickle=True)
    import pyarrow.parquet as pq
    names = []
    for f in sorted(glob.glob(PARQUET)):
        col = pq.read_table(f, columns=['image']).column('image').combine_chunks()
        names += [p.split('_n')[0] + '.JPEG' for p in col.field('path').to_pylist()]  # ILSVRC2012_val_X_nWNID.JPEG
    names = np.array(names, dtype=object)
    os.makedirs(OUT, exist_ok=True)
    np.save(cache, names)
    return names


def corrupted_rows():
    from datasets.corruption.ImageNetC5K import ImageNetC5K
    ds = ImageNetC5K(root=DATA, severity=5)
    df = pd.read_pickle(NOADAPT)
    paths = [ds.datasets[d].samples[s] for d, s in zip(df.domain_idx.values, df.sample_idx.values)]
    out = pd.DataFrame(dict(path=[p for p, _ in paths], label=[y for _, y in paths], domain=df.domain.astype(str).values,
                            domain_idx=df.domain_idx.values, sample_idx=df.sample_idx.values))
    assert (out.label.values == df.label.values).all(), 'dataset labels differ from the cached run'
    index = {n: i for i, n in enumerate(original_names())}
    out['clean_idx'] = [index[os.path.basename(p)] for p in out.path]
    clean = clean_rows()
    assert (clean.label.values[out.clean_idx.values] == out.label.values).all(), 'clean partner has another label'
    return out
