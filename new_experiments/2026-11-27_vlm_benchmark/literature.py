"""
Published CLIP ViT-B/16 results on the benchmark, for comparison tables (no GPU).

    from literature import LITERATURE
    LITERATURE.loc['TDA', 'DTD']        # 45.09

Source: PTA, arXiv 2604.21360v1 (ICML 2026), Table 1 (cross-domain) and Table 2 (ImageNet + OOD), read verbatim on
2026-11-26. All methods there use batch size 1. 'CLIP (single prompt)' is Table 2's CLIP row (TPT's single-prompt
baseline); 'CLIP dagger' is Table 1's row. Methods absent from a table are NaN. DLAE (CVPR 2026) is not included: its
numbers were only seen in a secondary summary.
"""
import numpy as np
import pandas as pd

CROSS = ['Flowers102', 'DTD', 'OxfordPets', 'StanfordCars', 'UCF101', 'Caltech101', 'Food101', 'SUN397', 'Aircraft',
         'EuroSAT']
IMAGENET = ['ImageNet', 'ImageNetA', 'ImageNetV2', 'ImageNetR', 'ImageNetSketch']
OOD = IMAGENET[1:]

_TABLE1 = {  # cross-domain, column order = CROSS
    'CLIP dagger': [71.34, 44.39, 89.10, 65.91, 66.72, 94.12, 86.08, 66.31, 24.78, 47.69],
    'TPT': [68.98, 47.75, 87.79, 68.50, 68.04, 94.16, 84.67, 65.50, 24.78, 42.44],
    'DiffTPT': [70.10, 47.00, 88.22, 67.01, 62.67, 92.49, 87.23, 65.74, 25.60, 43.13],
    'DPE': [75.07, 54.20, 91.14, 67.31, 70.44, 94.81, 86.17, 70.07, 28.95, 55.79],
    'HisTPT': [71.20, 48.90, 89.10, 69.20, 70.10, 94.50, 89.30, 67.20, 26.90, 49.70],
    'GS-Bias': [71.94, 46.10, 90.38, 67.33, 67.59, 94.60, 86.09, 67.40, 26.49, 52.42],
    'BoostAdapter': [71.66, 45.69, 89.51, 69.30, 71.93, 94.77, 87.17, 68.09, 27.45, 61.22],
    'MTA': [71.34, 44.68, 89.37, 66.43, 67.33, 94.32, 86.25, 66.82, 25.23, 47.75],
    'TDA': [71.50, 45.09, 89.37, 67.03, 70.82, 94.08, 86.27, 67.81, 25.32, 62.51],
    'BCA': [70.77, 44.62, 89.02, 66.80, 67.12, 93.91, 86.04, 66.57, 24.87, 49.23],
    'TCA': [73.33, 46.16, 89.53, 65.33, 72.38, 93.69, 85.31, 65.92, 24.87, 70.43],
    'SCA': [74.45, 47.72, 89.91, 67.57, 71.34, 93.91, 86.16, 68.84, 25.03, 52.57],
    'ADAPT': [73.28, 46.57, 91.58, 68.56, 70.58, 93.39, 85.72, 69.09, 25.59, 63.06],
    'PTA': [75.23, 47.70, 91.06, 68.55, 73.12, 94.81, 86.44, 69.21, 26.10, 61.57],
}
_TABLE2 = {  # ImageNet + OOD, column order = IMAGENET
    'CLIP (single prompt)': [66.73, 47.87, 60.86, 73.98, 46.09],
    'TPT': [68.98, 54.77, 63.45, 77.06, 47.94],
    'DiffTPT': [70.30, 55.68, 65.10, 75.00, 46.80],
    'GS-Bias': [70.57, 56.61, 64.62, 80.49, 50.33],
    'DPE': [71.91, 59.63, 65.44, 80.40, 52.26],
    'MTA': [70.08, 58.06, 64.24, 78.33, 49.61],
    'TDA': [69.51, 60.11, 64.67, 80.24, 50.54],
    'BCA': [70.22, 61.14, 64.90, 80.72, 50.87],
    'SCA': [70.21, 61.13, 64.01, 80.93, 51.11],
    'ADAPT': [70.55, 60.87, 64.44, 80.85, 51.49],
    'PTA': [70.28, 61.15, 64.85, 80.79, 51.00],
}


def _frame():
    rows = {}
    for method, values in _TABLE1.items():
        rows.setdefault(method, {}).update(dict(zip(CROSS, values)))
    for method, values in _TABLE2.items():
        rows.setdefault(method, {}).update(dict(zip(IMAGENET, values)))
    return pd.DataFrame(rows).T.reindex(columns=IMAGENET + CROSS).astype(float)


LITERATURE = _frame()


def add_averages(table):
    """Columns 'ImageNet avg (5)', 'OOD avg (4)', 'Cross-domain avg (10)'; NaN where a dataset is missing."""
    out = table.copy()
    out['ImageNet avg (5)'] = table[IMAGENET].mean(axis=1, skipna=False)
    out['OOD avg (4)'] = table[OOD].mean(axis=1, skipna=False)
    out['Cross-domain avg (10)'] = table[CROSS].mean(axis=1, skipna=False)
    return out


assert np.isclose(add_averages(LITERATURE).loc['PTA', 'Cross-domain avg (10)'], 69.38, atol=0.01)
assert np.isclose(add_averages(LITERATURE).loc['PTA', 'OOD avg (4)'], 64.45, atol=0.01)
