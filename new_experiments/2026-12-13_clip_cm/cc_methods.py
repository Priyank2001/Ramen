"""clip_cm: dino_cm with every DINOv2 feature replaced by Ramen's own CLIP feature (no second encoder).

    RamenClipCM          RamenDinoCM (2026-12-12_dino_push_all) with u_i := z_i, the normalised theta_0 CLIP feature
                         Ramen already computes and stores as its key. So the running class means, the centring, the
                         std-matched score s^cm, the softmax(s^cm / T) queue weights and the within-queue top-k search
                         (beta_search = 0.5 beta) all run on CLIP features. Label-free. DINOv2 is never loaded.
                         Logs per image: class-mean top-1, top-n queue weights (class ids + weights), weight on the
                         zero-shot queue, N_eff = 1 / sum_c w_c^2  ->  <run>_cc.npz (stream order).
    RamenClipZsProbGate  GATE ONLY: the same push code with zs_prob queue weights softmax(s_i / 3) and Ramen's beta.
                         This is exactly the 12-12 sweep's `zs_prob` arm, so at seed 0 its predictions must equal that
                         column (100.00%). It checks the CLIP-key plumbing, search, fp32 aggregation and sign step;
                         the class-mean code it skips is RamenDinoCM's, unchanged.

Usage (through cc_harness):
    exp.run('RamenClipCM', name='clip_cm', cfg={'cm_T': 3.0})
"""
import numpy as np
import torch
import torch.nn.functional as F

import cc_configs  # noqa: F401  (puts 2026-12-12_dino_push_all on sys.path)
from cc_configs import TOPN_LOG
from dpa_methods import RamenDinoCM  # noqa: I001  (first: it puts 2026-12-11_dino_push and src/ on sys.path)
from dp_methods import DualKeyMeanCache, DualWriteTracker
from methods.Ramen import Ramen
from methods.losses import softmax_entropy


class ClipKeySource:
    """Stands where FrozenDinoEncoder stood: the 'second' key is the CLIP feature itself, so there is nothing to run."""

    def __init__(self, dim):
        self.dim = dim


class RamenClipCM(RamenDinoCM):
    """dino_cm on CLIP features only. cfg: cm_T (3.0); beta_search = beta_scale (0.5) * cfg beta."""

    beta_scale = 0.5

    def __init__(self, model, datasets, args):
        Ramen.__init__(self, model, datasets, args)      # skip RamenDinoCM.__init__: it loads DINOv2
        self.lr = float(self.cfg['lr'])
        self.T = float(self.cfg.get('cm_T', 3.0))
        self.beta_dino = self.beta_scale * float(self.beta)   # name kept: RamenDinoCM's search reads it
        self.params = [p for p in self.model.model.parameters() if p.requires_grad]
        self.dino = ClipKeySource(self.feat_dim)
        self.tracker = DualWriteTracker()
        self.cache = [
            DualKeyMeanCache(max_capacity=self.cfg['max_capacity'], key_dim=self.feat_dim, value_dim=self.grad_dim,
                             device=self.device, dtype=self.dtype, priority_dtype=self.priority_dtype,
                             dino_dim=self.feat_dim, tracker=self.tracker)
            for _ in range(self.num_classes)
        ]
        self._log = {k: [] for k in ('cm_top1', 'top_c', 'top_w', 'w_zs', 'neff')}

    def forward(self, x):
        B = x.shape[0]
        feats = self.model.featurize(x)
        u = feats.detach().to(self.dtype)                # the same fp16 vector the cache stores as its CLIP key
        self.tracker.begin_batch(u, self.counter)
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

    # ------------------------------------------------------------------ push
    @torch.no_grad()
    def _queue_weights(self, u, zs_logits, act_t):
        """Centred CLIP class-mean weights softmax(s^cm / T): RamenDinoCM._push's first half, on CLIP keys."""
        means = torch.stack([F.normalize(self.cache[c].dino_mean_sum.unsqueeze(0), dim=1).squeeze(0)
                             for c in act_t.tolist()])
        bar = means.mean(dim=0, keepdim=True)
        u_c = F.normalize(u.float() - bar, dim=1)
        m_c = F.normalize(means - bar, dim=1)
        scores = self._std_match_scores(u_c @ m_c.T, zs_logits[:, act_t])
        return F.softmax(scores / self.T, dim=1), scores

    @torch.no_grad()
    def _push(self, u, zs_logits):
        act = [c for c in range(self.num_classes) if self.cache[c].size > 0]
        act_t = torch.tensor(act, device=self.device, dtype=torch.long)
        w, scores = self._queue_weights(u, zs_logits, act_t)
        self._record(w, scores, zs_logits, act_t)

        topk = int(self.cfg['topk'])
        g = torch.zeros((u.shape[0], self.grad_dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act):
            q = self.cache[c]
            # top-k on the fp16 distances, then fp32: Ramen's PriorityCache.query convention (same tie-breaking)
            d = torch.cdist(u, q.dino_keys[:q.size], compute_mode='use_mm_for_euclid_dist')
            ds, di = torch.topk(d, k=min(topk, q.size), dim=1, largest=False, sorted=True)
            wt = torch.exp(-q.entropies[di].float()) * torch.exp(-self.beta_dino * ds.float())
            g.addcmul_(w[:, i:i + 1], (q.values[di].float() * wt.unsqueeze(2)).sum(dim=1))
        return g

    # ------------------------------------------------------------------ logging
    @torch.no_grad()
    def _record(self, w, scores, zs_logits, act_t):
        n = min(TOPN_LOG, w.shape[1])
        tw, ti = torch.topk(w, k=n, dim=1)
        zs = zs_logits.argmax(1)
        zs_in = (act_t.unsqueeze(0) == zs.unsqueeze(1))           # the zero-shot class is always active (just written)
        self._log['cm_top1'].append(act_t[scores.argmax(1)].cpu().numpy().astype(np.int32))
        self._log['top_c'].append(act_t[ti].cpu().numpy().astype(np.int32))
        self._log['top_w'].append(tw.cpu().numpy().astype(np.float32))
        self._log['w_zs'].append((w * zs_in.float()).sum(1).cpu().numpy().astype(np.float32))
        self._log['neff'].append((1.0 / (w ** 2).sum(1)).cpu().numpy().astype(np.float32))

    def save_log(self, prefix):
        np.savez_compressed(prefix + '_cc.npz', keys_identical=np.array(self.keys_identical()),
                            **{k: np.concatenate(v) for k, v in self._log.items()})
        parent = super()
        if hasattr(parent, 'save_log'):
            parent.save_log(prefix)

    def keys_identical(self):
        """Self-check: the 'second' key equals Ramen's CLIP key bitwise in every slot of every queue."""
        return all(torch.equal(q.dino_keys[:q.size], q.keys[:q.size]) for q in self.cache)


class RamenClipZsProbGate(RamenClipCM):
    """GATE ONLY (not a method under test): zs_prob weights softmax(s_i / 3) with Ramen's own beta."""

    beta_scale = 1.0

    @torch.no_grad()
    def _queue_weights(self, u, zs_logits, act_t):
        zs_act = zs_logits[:, act_t]
        return F.softmax(zs_act / 3.0, dim=1), zs_act


CC_METHODS = {'RamenClipCM': RamenClipCM, 'RamenClipZsProbGate': RamenClipZsProbGate}
