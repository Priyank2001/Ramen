"""Offline exact replay of "hide the own entry only when the image is likely misclassified".

Why the replay is exact: dino_cm and cm_noself share the memory (filed by zero-shot class, never written from the adapted
model), every image's step starts from theta_0 (predict-and-reset), and hiding the own entry changes only that image's
own update. So a rule that hides for a flagged set F gives, per image,
    pred_rule[i] = pred_noself[i] if i in F else pred_cm[i].
The flag must be computable before the step (or, for `disagree`, after a first dino_cm step; see README).

Usage:
    from cn_replay import Replay
    r = Replay('ImageNetC5K', seed=1)
    r.flags()            # dict name -> bool array (label-free flags + ORACLE + random control)
    r.acc(r.mix(flag))   # domain-averaged accuracy of the conditional rule
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXP = os.path.dirname(HERE)
NS_DIR = os.path.join(NEW_EXP, '2026-12-13_cm_noself_seeds')
sys.path.insert(0, NS_DIR)
from ns_configs import DATASETS, MECH_RESULTS, ORDER, SEEDS  # noqa: E402,F401
from ns_harness import NoSelfDataset  # noqa: E402
from dpa_harness import domain_avg  # noqa: E402

KEY = ['domain_idx', 'sample_idx']
ENT_GRID = tuple(np.round(np.arange(0.1, 0.95, 0.05), 2))   # normalised zero-shot entropy thresholds
TUNE_DATASET = 'ImageNetC5K'                                  # tau tuned here, seed 0 only (pre-registered)
RAND_SEED = 7
NUM_CLASSES = {'ImageNetV2': 1000, 'ImageNetC5K': 1000, 'ImageNetVariants': 1000, 'EuroSAT': 10,
               'CIFAR100C': 100, 'DomainNet': 345}


class Replay:
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed
        self.ns = NoSelfDataset(dataset)
        self.cm = self.ns.frame('dino_cm', seed)
        self.nself = self.ns.frame('cm_noself', seed)
        if self.nself is None and seed == 0:             # seed 0 from the probe column (gated identical)
            self.nself = self.cm.copy()
            self.nself['pred'] = self.ns.probe_column()
        assert (self.cm['sample_idx'].values == self.nself['sample_idx'].values).all()
        self.y = self.cm['label'].to_numpy()
        self.dom = self.cm['domain'].to_numpy()
        self.zs = self._zero_shot()
        self.n_classes = NUM_CLASSES[dataset]

    def _zero_shot(self):
        """Zero-shot (NoAdapt) per image, mapped by (domain_idx, sample_idx) from this seed's cache or from seed 0."""
        na = self.ns.frame('NoAdapt', self.seed)
        if na is None:
            na = self.ns.frame('NoAdapt', 0)
        m = self.cm[KEY].merge(na[KEY + ['pred', 'conf', 'entropy']], on=KEY, how='left', validate='one_to_one')
        assert m['pred'].notna().all()
        return m

    # ------------------------------------------------------------------ flags
    def norm_entropy(self):
        return self.zs['entropy'].to_numpy() / np.log(self.n_classes)

    def flags(self, tau=None):
        zs_pred = self.zs['pred'].to_numpy()
        f = {'disagree': self.cm['pred'].to_numpy() != zs_pred}
        if tau is not None:
            f['high_entropy'] = self.norm_entropy() > tau
        if self.seed == 0:
            L = np.load(self._probe_npz(), allow_pickle=True)
            assert (L['label'] == self.y).all()
            f['cm_top_not_zs'] = ~L['cm_top_is_zs'].astype(bool)
        f['ORACLE_zs_wrong'] = zs_pred != self.y
        rng = np.random.default_rng(RAND_SEED + self.seed)
        f['random_like_disagree'] = rng.random(len(self.y)) < f['disagree'].mean()
        return f

    def _probe_npz(self):
        from mech_experiment import MechExperiment
        return MechExperiment(self.dataset, results_dir=MECH_RESULTS).npz_path()

    # ------------------------------------------------------------------ accuracy
    def mix(self, flag):
        return np.where(flag, self.nself['pred'].to_numpy(), self.cm['pred'].to_numpy())

    def acc(self, pred):
        return domain_avg(pred == self.y, self.dom)

    def base(self):
        return dict(dino_cm=self.acc(self.cm['pred'].to_numpy()), cm_noself=self.acc(self.nself['pred'].to_numpy()))


def tune_tau(dataset=TUNE_DATASET):
    """Seed 0 of the tuning dataset only: the normalised-entropy threshold that maximises the rule's accuracy."""
    r = Replay(dataset, 0)
    scores = {t: r.acc(r.mix(r.norm_entropy() > t)) for t in ENT_GRID}
    return max(scores, key=scores.get), scores
