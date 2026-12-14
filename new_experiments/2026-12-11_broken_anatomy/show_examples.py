"""
Example-image grids for class moves (zero-shot said a, Ramen says b), seed 0.

kind='broken': images of true class a (Ramen's move was wrong).
kind='fixed' : images of true class b (the same move was right).
Each row is one move; up to 6 random images (rng seed 0). Caption: domain, zero-shot prob of a, Ramen prob of b.
Raw images come from the repo's dataset classes (transform=None); every image's label is checked against the cache.

In a notebook:
    prof = BrokenProfile('CIFAR10C'); grid = ExampleGrid(prof)
    grid.plot(MOVES['CIFAR10C'], 'broken'); grid.plot(MOVES['CIFAR10C'], 'fixed'); grid.plot(grid.top_fixed_moves(), 'fixed')
CLI (writes figs/<ds>_<kind>_*.png):
    HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python show_examples.py [DATASET ...]
"""
import os
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, '..')
from describe import BrokenProfile  # noqa: E402

DATA = os.path.expanduser('~/data')
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
N_PER_ROW = 6

# moves (zero-shot class -> Ramen class) chosen from the most common broken pairs per dataset (describe.py)
MOVES = {
    'CIFAR10C': [('frog', 'deer'), ('bird', 'deer'), ('automobile', 'truck'), ('cat', 'dog')],
    'CIFAR100C': [('worm', 'snake'), ('woman', 'girl'), ('keyboard', 'television'), ('willow_tree', 'oak_tree')],
    'ImageNetC5K': [('gossamer-winged butterfly', 'ringlet butterfly'), ('toy terrier', 'Miniature Pinscher'),
                    ('dingo', 'dhole'), ('overskirt', 'gown')],
    'DomainNet': [('coffee_cup', 'teapot'), ('violin', 'cello'), ('house', 'barn'), ('pear', 'teapot')],
    'EuroSAT': [('Herbaceous Vegetation Land', 'Forest'), ('Permanent Crop Land', 'Annual Crop Land'),
                ('Pasture Land', 'Permanent Crop Land'), ('River', 'Highway or Road')],
}


class ImageSource:
    """(domain_idx, sample_idx) -> (PIL image, label) from the repo's dataset classes, untransformed."""

    def __init__(self, ds):
        if ds in ('CIFAR10C', 'CIFAR100C'):
            from datasets.corruption.CIFAR10C import CIFAR10C
            from datasets.corruption.CIFAR100C import CIFAR100C
            self.d = (CIFAR10C if ds == 'CIFAR10C' else CIFAR100C)(DATA)
        elif ds == 'EuroSAT':
            from datasets.eurosat import EuroSAT
            self.d = EuroSAT(DATA)
        elif ds == 'DomainNet':
            from datasets.domainbed import DomainNet
            self.d = DomainNet(DATA)
        elif ds == 'ImageNetC5K':
            from datasets.corruption.ImageNetC5K import ImageNetC5K
            self.d = ImageNetC5K(DATA)
        else:
            raise KeyError(ds)
        self.envs = [str(e) for e in self.d.environments]

    def get(self, dom, i):
        sub = self.d.datasets[dom]
        if hasattr(sub, 'samples'):
            path, y = sub.samples[i]
            return Image.open(path).convert('RGB'), int(y)
        return Image.fromarray(np.asarray(sub.X[i], dtype=np.uint8)), int(sub.Y[i])


class ExampleGrid:
    """Draws rows of example images for class moves, broken or fixed."""

    def __init__(self, prof: BrokenProfile, src: ImageSource = None):
        self.prof, self.src = prof, src or ImageSource(prof.ds)
        df = prof.z
        seen = df.drop_duplicates('domain_idx').set_index('domain_idx').domain.astype(str)
        assert all(self.src.envs[k] == v for k, v in seen.items()), 'domain order mismatch'
        self.checked = 0  # images whose label was checked against the cache

    def members(self, a, b, kind):
        p = self.prof
        truth = a if kind == 'broken' else b
        return np.where((p.zp == a) & (p.rp == b) & (p.y == truth))[0]

    def top_fixed_moves(self, k=4):
        g = self.prof.moves().sort_values('fixed', ascending=False).head(k)
        return [(self.prof.names[a], self.prof.names[b]) for a, b in zip(g.a, g.b)]

    def plot(self, moves, kind, n=N_PER_ROW, seed=0, title=None, save=None):
        p, df, names = self.prof, self.prof.z, self.prof.names
        rng = np.random.default_rng(seed)
        fig, axes = plt.subplots(len(moves), n, figsize=(2.2 * n, 2.75 * len(moves)), squeeze=False)
        for r, (a, b) in enumerate(moves):
            ai, bi = names.index(a), names.index(b)
            idx = self.members(ai, bi, kind)
            n_brk, n_fix = len(self.members(ai, bi, 'broken')), len(self.members(ai, bi, 'fixed'))
            pick = rng.choice(idx, size=min(n, len(idx)), replace=False) if len(idx) else []
            for c in range(n):
                ax = axes[r, c]; ax.axis('off')
                if c >= len(pick):
                    if c == 0:
                        ax.text(0.5, 0.5, 'no images', ha='center', va='center', transform=ax.transAxes)
                    continue
                j = pick[c]
                img, y = self.src.get(int(df.domain_idx.iloc[j]), int(df.sample_idx.iloc[j]))
                assert y == p.y[j], (p.ds, j, y, p.y[j]); self.checked += 1
                ax.imshow(img.resize((160, 160), Image.NEAREST if img.size[0] <= 64 else Image.BICUBIC))
                ax.set_title(f'{df.domain.iloc[j]}\nZS {a[:12]} {p.p0[j, ai]:.2f}\nRamen {b[:12]} {p.p1[j, bi]:.2f}',
                             fontsize=7.5)
            truth = a if kind == 'broken' else b
            axes[r, 0].text(-0.08, 0.5, f'move {a}\n→ {b}\ntrue class: {truth}\nmove: {n_brk:,} broken,\n{n_fix:,} fixed',
                            transform=axes[r, 0].transAxes, ha='right', va='center', fontsize=9)
        what = ('zero-shot right, Ramen wrong (broken)' if kind == 'broken'
                else 'zero-shot wrong, Ramen right (fixed)')
        fig.suptitle(title or f'{p.ds}: {what}, seed 0, random examples', fontsize=11)
        fig.tight_layout(rect=(0.11, 0, 1, 0.97))
        if save:
            os.makedirs(FIG, exist_ok=True)
            fig.savefig(os.path.join(FIG, save), dpi=110)
        return fig


if __name__ == '__main__':
    matplotlib.use('Agg')
    for ds in sys.argv[1:] or list(MOVES):
        grid = ExampleGrid(BrokenProfile(ds))
        for kind, moves, name in [('broken', MOVES[ds], 'broken_examples'), ('fixed', MOVES[ds], 'fixed_same_moves'),
                                  ('fixed', grid.top_fixed_moves(), 'fixed_top_moves')]:
            plt.close(grid.plot(moves, kind, save=f'{ds}_{name}.png'))
        print(ds, 'labels checked:', grid.checked)
