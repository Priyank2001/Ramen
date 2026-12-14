"""
RamenBlendRecorder: Ramen, unchanged (returns Ramen's exact logits, so the harness's pickle is a Ramen run), that also
logs per image the logits of blended text-visual classifiers, for offline scoring and offline knn / pc stacking.

Per batch, hooked into Ramen.forward through model.classify (no line of Ramen is copied):
    call 1 (zero-shot):  z0, zero-shot logits                                   -> stashed
    call 2 (prediction): z' = Ramen's adapted features, Ramen's logits          -> every arm is scored here, then
                         means.update(z0, zero-shot label, exp(-H(zero-shot)))       (causal: after predicting)
Arms (all logits on CLIP's 100 * cos scale):
    zero_shot, ramen                 the two baselines
    ramen_g{gamma}                   blend on Ramen's adapted features z'                (the arm under test)
    zs_g{gamma}                      blend on zero-shot features z0, no adaptation       (= sweep arm cls_M1_g{gamma})
    oracle_ramen_g{gamma}            ORACLE: means filed under the TRUE label (same weights); ceiling only
cfg keys: gammas, prior_count, max_count. ORACLE: labels feed only `oracle_means`, never Ramen or a label-free arm.

    r = RamenBlendRecorder(clip, datasets, args); logits = r(x, labels=y); r.save_log(prefix)   # <prefix>_blend.npz
"""
import numpy as np
import torch

from methods.losses import softmax_entropy   # src/ is on sys.path once ramen_analysis is imported
from methods.Ramen import Ramen

from eb_means import RunningClassMeans


class RamenBlendRecorder(Ramen):
    records_labels = True   # ORACLE: labels used only by the oracle-filed means

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        cfg = self.cfg
        self.gammas = [float(g) for g in cfg['gammas']]
        kw = dict(prior_count=cfg.get('prior_count', 1.0), max_count=cfg.get('max_count', 100.0))
        self.means = RunningClassMeans(self.model.text_feature, **kw)
        self.oracle_means = RunningClassMeans(self.model.text_feature, **kw)
        self.arms = ['zero_shot', 'ramen'] + [f'{p}_g{g:g}' for p in ('ramen', 'zs', 'oracle_ramen')
                                              for g in self.gammas]
        self._classify, self.model.classify = self.model.classify, self._classify_and_record
        self.log = {k: [] for k in ('logits', 'z0', 'label', 'zs_ent')}

    def forward(self, x, labels=None):
        if labels is None:
            raise ValueError('RamenBlendRecorder logs an ORACLE arm: run it through the harness')
        self._y, self._call = labels.to(self.device), 0
        out = super().forward(x)
        assert self._call == 2, f'expected 2 classify calls per batch (zero-shot, prediction), got {self._call}'
        return out

    def _classify_and_record(self, feats):
        logits = self._classify(feats)
        if self._call == 0:
            self._z0, self._zs_logits = feats.detach().float(), logits.detach().float()
        elif self._call == 1:
            self._record(feats.detach().float(), logits.detach().float())
        self._call += 1
        return logits

    @torch.no_grad()
    def _record(self, z_adapted, ramen_logits):
        z0, zs = self._z0, self._zs_logits
        out = {'zero_shot': zs, 'ramen': ramen_logits}
        for g in self.gammas:
            out[f'ramen_g{g:g}'] = self.means.blended_logits(z_adapted, g)
            out[f'zs_g{g:g}'] = self.means.blended_logits(z0, g)
            out[f'oracle_ramen_g{g:g}'] = self.oracle_means.blended_logits(z_adapted, g)
        ent = softmax_entropy(zs, reduction='none')
        L = self.log
        L['logits'].append(torch.stack([out[a] for a in self.arms], 1).cpu().numpy().astype(np.float16))
        L['z0'].append(z0.cpu().numpy().astype(np.float16))
        L['label'].append(self._y.cpu().numpy().astype(np.int16))
        L['zs_ent'].append(ent.cpu().numpy().astype(np.float32))
        w = torch.exp(-ent)                               # Ramen's own entry weight
        self.means.update(z0, zs.argmax(1), w)
        self.oracle_means.update(z0, self._y, w)

    def reset(self):
        # the harness calls reset() before save_log(): keep the final per-class update counts
        self._final_updates = self.means.n_updates.cpu().numpy()
        super().reset()
        self.means.reset()
        self.oracle_means.reset()

    def save_log(self, prefix):
        out = {k: np.concatenate(v) for k, v in self.log.items() if v}
        out['arms'] = np.array(self.arms)
        if hasattr(self, '_final_updates'):
            out['n_updates'] = self._final_updates
        np.savez_compressed(prefix + '_blend.npz', **out)
