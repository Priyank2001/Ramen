"""Methods for the all-dataset DINOv2 push experiment.

    SweepWithSpeed  RamenDinoPushSweep (all 11 arms from theta_0, Ramen's memory and step) on EVERY batch, plus the
                    stand-alone per-arm timing of bench_speed.SpeedBenchSweep on `bench_every`-th batches. One pass
                    gives the sweep's _dp.npz log and a _speed.csv.
    RamenDinoCM     the deployed `dino_cm` method on its own (no other arm, no ORACLE logging): Ramen's front end and
                    memory (+ DINOv2 keys and running DINOv2 class means), centred DINOv2 class-mean queue weights
                    softmax(s^DINO-cm / T), DINOv2 top-k search with beta_DINO = 0.5 beta, then
                    theta_i = theta_0 - lr * sign(g_hat_i) and the adapted forward. Label-free.
                    Sanity: at seed 0 its predictions must equal the sweep's `dino_cm` column (100.00%).

Usage (through the harness registry in dpa_harness.py):
    exp.run('RamenDinoCM', name='dino_cm', cfg={'dino_T': 3.0})
"""
import os
import sys

import torch
import torch.nn.functional as F

from dpa_configs import DINO_PUSH_DIR

sys.path.insert(0, DINO_PUSH_DIR)
from bench_speed import SpeedBenchSweep  # noqa: E402
from dp_methods import DualKeyMeanCache, DualWriteTracker, FrozenDinoEncoder, RamenDinoPushSweep  # noqa: E402
from methods.Ramen import Ramen  # noqa: E402
from methods.losses import softmax_entropy  # noqa: E402


class SweepWithSpeed(SpeedBenchSweep):
    """Full 11-arm sweep on every batch + stand-alone per-arm timing on the timed batches."""

    def _bench_step(self):
        if self.timed:
            self._stamp('step_entry')
            # _time_arms ends with model.reset_parameters(), which sets every BySample layer's recent_B to None;
            # get_by_sample_grad would then return max_batch_size rows on a partial last batch (Aircraft: 33 < 100)
            saved = [(m, m.recent_B) for m in self.model.model.modules() if hasattr(m, 'recent_B')]
            self._time_arms()
            for m, b in saved:
                m.recent_B = b
        self._arms_then_step()

    def _arms_then_step(self):
        RamenDinoPushSweep._arms_then_step(self)
        if self.timed:
            ref = self._logs[-1]['pred']
            for r in self._pending:
                j = self.arm_names.index(r['arm'])
                r['pred_match'] = float((r.pop('pred') == ref[:, j]).mean())
                self.rows.append(r)
            self._pending = []

    def save_log(self, prefix):
        RamenDinoPushSweep.save_log(self, prefix)
        SpeedBenchSweep.save_log(self, prefix)


class RamenDinoCM(Ramen):
    """Deployed dino_cm (label-free). cfg: dino_T (3.0); beta_DINO = 0.5 * cfg beta; lr from cfg."""

    _apply_sign_step = RamenDinoPushSweep._apply_sign_step
    _std_match_scores = RamenDinoPushSweep._std_match_scores

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.lr = float(self.cfg['lr'])
        self.T = float(self.cfg.get('dino_T', 3.0))
        self.beta_dino = 0.5 * float(self.beta)
        self.params = [p for p in self.model.model.parameters() if p.requires_grad]
        self.dino = FrozenDinoEncoder(self.device)
        self.tracker = DualWriteTracker()
        self.cache = [
            DualKeyMeanCache(max_capacity=self.cfg['max_capacity'], key_dim=self.feat_dim, value_dim=self.grad_dim,
                             device=self.device, dtype=self.dtype, priority_dtype=self.priority_dtype,
                             dino_dim=self.dino.dim, tracker=self.tracker)
            for _ in range(self.num_classes)
        ]

    def forward(self, x):
        B = x.shape[0]
        u = self.dino.embed(x)
        self.tracker.begin_batch(u, self.counter)

        feats = self.model.featurize(x)
        logits = self.model.classify(feats)
        init_preds = logits.argmax(-1)
        self.loss_fn(logits).backward()
        grads = self.model.get_by_sample_grad()

        with torch.no_grad():
            priorities = torch.arange(self.counter, self.counter + B, device=self.device, dtype=self.priority_dtype)
            entropies = softmax_entropy(logits, reduction='none')
            self.counter += B
            for b in range(B):
                self.cache[init_preds[b]].add(keys=feats[b].unsqueeze(0), values=grads[b].unsqueeze(0),
                                              entropies=entropies[b].unsqueeze(0),
                                              priorities=priorities[b].unsqueeze(0))
            g = self._push(u, logits.detach().float())
            self.model.optimizer.zero_grad()
            self.model.reset_parameters()
            self._apply_sign_step(g, B)
            out = self.model(x)
            self.model.reset_parameters()
        return out

    @torch.no_grad()
    def _push(self, u, zs_logits):
        act = [c for c in range(self.num_classes) if self.cache[c].size > 0]
        act_t = torch.tensor(act, device=self.device, dtype=torch.long)
        means = torch.stack([F.normalize(self.cache[c].dino_mean_sum.unsqueeze(0), dim=1).squeeze(0) for c in act])
        bar = means.mean(dim=0, keepdim=True)
        u_c = F.normalize(u.float() - bar, dim=1)
        m_c = F.normalize(means - bar, dim=1)
        w = F.softmax(self._std_match_scores(u_c @ m_c.T, zs_logits[:, act_t]) / self.T, dim=1)

        topk = int(self.cfg['topk'])
        g = torch.zeros((u.shape[0], self.grad_dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act):
            q = self.cache[c]
            d = torch.cdist(u, q.dino_keys[:q.size], compute_mode='use_mm_for_euclid_dist').float()
            ds, di = torch.topk(d, k=min(topk, q.size), dim=1, largest=False, sorted=True)
            wt = torch.exp(-q.entropies[di].float()) * torch.exp(-self.beta_dino * ds)
            g.addcmul_(w[:, i:i + 1], (q.values[di].float() * wt.unsqueeze(2)).sum(dim=1))
        return g

    def reset(self):
        super().reset()
        self.tracker.reset()
        for c in self.cache:
            c.reset()


LOCAL_METHODS = {'SweepWithSpeed': SweepWithSpeed, 'RamenDinoCM': RamenDinoCM}
