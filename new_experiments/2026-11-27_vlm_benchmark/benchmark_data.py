"""
Test sets of the standard VLM test-time-adaptation benchmark (TPT / TDA / DPE / PTA / DLAE), as harness datasets.

    from benchmark_data import CoOpSplit, ImageNetVal
    data = CoOpSplit('dtd', 'images', 'split_zhou_DescribableTextures.json', 'dtd')(root='/home/liyana/priyank/data')
    data.datasets[0].samples[:2], data.classes[:3]      # [(path, label)], class names in label order

Every loader returns a `SingleDomain`: the interface the harness reads (environments, datasets, classes,
num_classes, indexing). Test sets and class names follow CoOp (github.com/KaiyangZhou/CoOp, DATASETS.md):
- 10 cross-domain datasets: the `test` list of CoOp's split_zhou_*.json (Aircraft: the official test split, as in CoOp).
- ImageNet val / V2 / Sketch: 1,000 classes; ImageNet-A / -R: their own 200 classes (a 200-way head, as in the
  literature), labels 0..199 in sorted-wnid order. Class names: CLIP's curated ImageNet names (ImageNet-C classnames.txt).
Data provenance: /home/liyana/priyank/data/VLM_BENCH_README.md.
"""
import csv
import json
import os

from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_CLASSNAMES = os.path.join('corruption', 'ImageNet-C', 'classnames.txt')  # "<wnid> <CLIP name>", sorted wnids


class ListedImages(Dataset):
    """Images on disk as the harness expects them: `.samples` = [(path, label)], `.targets`, items are (image, label)."""

    def __init__(self, samples, transform=None):
        self.samples = list(samples)
        self.targets = [label for _, label in self.samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as img:
            image = img.convert('RGB')
        return (self.transform(image) if self.transform else image), label


class SingleDomain:
    """One test set as one domain (the literature adapts on each dataset separately)."""

    def __init__(self, environment, samples, classes, transform):
        self.environments = [environment]
        self.datasets = [ListedImages(samples, transform)]
        self.classes = list(classes)
        self.num_classes = len(self.classes)

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


def _coop_test(split_file):
    """CoOp split json -> (test entries [(relative path, label, name)], class names ordered by label)."""
    with open(split_file) as f:
        test = json.load(f)['test']
    names = {}
    for _, label, name in test:
        assert names.setdefault(label, name) == name, f'label {label} has two names in {split_file}'
    assert sorted(names) == list(range(len(names))), f'labels in {split_file} are not 0..C-1'
    return test, [names[i] for i in range(len(names))]


class CoOpSplit:
    """
    A dataset whose images are named in CoOp's split json: root/<folder>/<image_dir>/<path from the json>.
    Class names come from the json (the harness's prompt builder replaces '_' with ' ', as CoOp and TDA do).
    """

    def __init__(self, folder, image_dir, split_file, environment):
        self.folder, self.image_dir, self.split_file, self.environment = folder, image_dir, split_file, environment

    def __call__(self, root, transform=None):
        base = os.path.join(root, self.folder)
        test, classes = _coop_test(os.path.join(base, self.split_file))
        samples = [(os.path.join(base, self.image_dir, path), label) for path, label, _ in test]
        return SingleDomain(self.environment, samples, classes, transform)


class ExtractedParquet:
    """
    Stanford Cars / SUN397: test images extracted from Hugging Face parquet mirrors without their original filenames
    (root/<folder>/test/<label>/<n>.jpg, listed in labels.csv). The mirrors hold the same test set as CoOp's split with
    the same label order (per-class counts checked 2026-11-27), so the class names are taken from CoOp's json.
    """

    def __init__(self, folder, split_file, environment):
        self.folder, self.split_file, self.environment = folder, split_file, environment

    def __call__(self, root, transform=None):
        base = os.path.join(root, self.folder)
        test, classes = _coop_test(os.path.join(base, self.split_file))
        with open(os.path.join(base, 'labels.csv')) as f:
            samples = [(os.path.join(base, 'test', row['path']), int(row['label'])) for row in csv.DictReader(f)]
        assert len(samples) == len(test), f'{len(samples)} images on disk, CoOp test split has {len(test)}'
        return SingleDomain(self.environment, samples, classes, transform)


class Aircraft:
    """FGVC-Aircraft 2013b: CoOp uses the official variant test split (3,333 images, 100 variants)."""
    environment = 'aircraft'

    def __call__(self, root, transform=None):
        data = os.path.join(root, 'fgvc-aircraft-2013b', 'data')
        with open(os.path.join(data, 'variants.txt')) as f:
            classes = [line.strip() for line in f if line.strip()]
        index = {name: i for i, name in enumerate(classes)}
        samples = []
        with open(os.path.join(data, 'images_variant_test.txt')) as f:
            for line in f:
                image_id, variant = line.strip().split(' ', 1)  # variant names can contain spaces
                samples.append((os.path.join(data, 'images', image_id + '.jpg'), index[variant]))
        return SingleDomain(self.environment, samples, classes, transform)


def imagenet_names(root):
    """{wnid: CLIP class name} for the 1,000 ImageNet classes, in sorted-wnid (= label) order."""
    names = {}
    with open(os.path.join(root, IMAGENET_CLASSNAMES)) as f:
        for line in f:
            wnid, name = line.strip().split(' ', 1)
            names[wnid] = name
    assert list(names) == sorted(names) and len(names) == 1000
    return names


class ImageNetVal:
    """ILSVRC2012 val, 50,000 images (root/imagenet/val/<label>/..., labels.csv; labels in sorted-wnid order)."""
    environment = 'imagenet'

    def __call__(self, root, transform=None):
        base = os.path.join(root, 'imagenet')
        with open(os.path.join(base, 'labels.csv')) as f:
            samples = [(os.path.join(base, 'val', row['path']), int(row['label'])) for row in csv.DictReader(f)]
        return SingleDomain(self.environment, samples, imagenet_names(root).values(), transform)


class ImageNetV2:
    """ImageNet-V2 matched-frequency, 10,000 images; folder names are the labels 0..999 (sorted-wnid order)."""
    environment = 'imagenet-v2'

    def __call__(self, root, transform=None):
        base = os.path.join(root, 'imagenetv2', 'imagenetv2-matched-frequency-format-val')
        samples = [(os.path.join(base, d, f), int(d)) for d in sorted(os.listdir(base), key=int)
                   for f in sorted(os.listdir(os.path.join(base, d)))]
        return SingleDomain(self.environment, samples, imagenet_names(root).values(), transform)


class ImageNetWnidFolders:
    """
    ImageNet-A / -R / -Sketch: root/imagenet_variants/<folder>/<wnid>/*. The head covers only the wnids present
    (200 for A and R, 1,000 for Sketch), labelled 0..C-1 in sorted-wnid order.
    """

    def __init__(self, folder, environment):
        self.folder, self.environment = folder, environment

    def __call__(self, root, transform=None):
        base = os.path.join(root, 'imagenet_variants', self.folder)
        names = imagenet_names(root)
        wnids = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
        assert set(wnids) <= set(names), f'unknown wnids in {base}'
        samples = [(os.path.join(base, w, f), label) for label, w in enumerate(wnids)
                   for f in sorted(os.listdir(os.path.join(base, w)))]
        return SingleDomain(self.environment, samples, [names[w] for w in wnids], transform)
