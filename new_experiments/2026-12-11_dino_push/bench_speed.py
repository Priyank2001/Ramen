"""Per-arm wall-clock benchmark for the DINOv2 push-vector arms (deployed cost of each arm on its own).

The sweep (RamenDinoPushSweep) evaluates all 11 arms in one pass, so its log only gives the total. This script
replays the same seed-0 stream with Ramen's exact memory (Ramen's own step on every batch) and, on every
`bench_every`-th batch, times each arm as a stand-alone method would run it, on the memory state at that point:

    t_total(arm) = t_fwdbwd + t_write + [t_dino if the arm uses DINOv2] + t_push(arm) + t_step_reforward

    t_dino            frozen DINOv2 ViT-B/14 CLS embedding of the batch (fp16)
    t_fwdbwd          CLIP featurize + classify + entropy backward + per-sample gradients
    t_write           cache write of the batch (dual-key CLIP+DINO write; Ramen alone would skip the DINO key)
    t_push(arm)       that arm's push vector g_hat: queue weights + per-queue retrieval + aggregation
    t_step_reforward  theta_0 - lr * sign(g_hat), then the adapted CLIP forward that gives the prediction
    t_noadapt         one CLIP forward at theta_0 (zero-shot reference)

Every timing is CUDA-synchronised, the median of `bench_reps` repeats. Data loading is not timed.
Correctness: each timed arm's adapted predictions are compared with the sweep's logged predictions on the same batch
(the full sweep runs on timed batches only). `oracle_true_q` uses TRUE labels (ORACLE, not a method).

Usage:
    CUDA_VISIBLE_DEVICES=0 HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python bench_speed.py ImageNetC5K
Writes speed/<dataset>_speed.csv (one row per timed batch x arm).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_dino_push import DinoPushExperiment  # noqa: E402  (puts src/ on sys.path)
from dp_configs import ARMS, FROZEN_KEEP_Q  # noqa: E402
from dp_methods import DualKeyMeanCache, RamenDinoPushSweep  # noqa: E402
from methods.Ramen import Ramen  # noqa: E402

SPEED_DIR = os.path.join(HERE, 'speed')
DINO_ARMS = {'dino_search', 'dino_dist_keep', 'dino_cm', 'dino_blend', 'dino_blend_noself',
             'dino_global_m64', 'ctrl_perm_dino', 'oracle_true_q'}


def _sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


class TimedDualKeyCache(DualKeyMeanCache):
    """DualKeyMeanCache that stamps the first add() and first query() of each batch on its owner's clock."""

    def add(self, *a, **k):
        self.owner._stamp('first_add')
        return super().add(*a, **k)

    def query(self, *a, **k):
        self.owner._stamp('first_query')
        return super().query(*a, **k)


class SpeedBenchSweep(RamenDinoPushSweep):
    """Ramen's stream + memory; on timed batches, times each arm's stand-alone push vector and adapted forward."""

    def __init__(self, model, datasets, args):
        super().__init__(model, datasets, args)
        self.every = int(self.cfg['bench_every'])
        self.reps = int(self.cfg['bench_reps'])
        for c in self.cache:
            c.__class__ = TimedDualKeyCache
            c.owner = self
        self.model.step_and_zero_grad = self._bench_step
        self.batch_idx = 0
        self.timed = False
        self.stamps = {}
        self.rows = []
        self._feats = None

    # ---------------------------------------------------------------- clock
    def _stamp(self, key):
        if self.timed and key not in self.stamps:
            self.stamps[key] = _sync_time()

    def _timeit(self, fn):
        out, ts = None, []
        for _ in range(self.reps):
            t0 = _sync_time()
            out = fn()
            ts.append(_sync_time() - t0)
        return out, float(np.median(ts))

    # ---------------------------------------------------------------- stream
    def forward(self, x, labels=None):
        self.timed = (self.batch_idx % self.every == self.every // 2)   # offset: batch 0 carries CUDA warm-up
        self.stamps = {}
        self._x = x
        self._y = labels.to(self.device)
        t0 = _sync_time() if self.timed else 0.0
        self._u = self.dino.embed(x)
        if self.timed:
            self.stamps['t0'] = t0
            self.stamps['dino_done'] = _sync_time()
        self._base_pos = int(self.counter)
        self._first_classify = True
        out = Ramen.forward(self, x)
        self.batch_idx += 1
        return out

    def _classify_and_stash(self, feats):
        if self._first_classify:
            self._feats = feats.detach()
        return super()._classify_and_stash(feats)

    def _bench_step(self):
        if self.timed:
            self._stamp('step_entry')
            self._time_arms()
            self._arms_then_step()          # full sweep: logs the reference predictions, then Ramen's step
        else:
            self._ramen_step()

    # ---------------------------------------------------------------- arms (stand-alone, deployed form)
    def _active(self):
        act = [c for c in range(self.num_classes) if self.cache[c].size > 0]
        return act, torch.tensor(act, device=self.device, dtype=torch.long)

    def _retrieve(self, cache, q, dino, beta, noself=False, cur_pos=None):
        sz = cache.size
        tk = min(int(self.cfg['topk']), sz)
        keys = cache.dino_keys[:sz] if dino else cache.keys[:sz]
        d = torch.cdist(q, keys, compute_mode='use_mm_for_euclid_dist').float()
        if noself:
            d = torch.where(cache.slot_pos[:sz].unsqueeze(0) == cur_pos, torch.full_like(d, float('inf')), d)
        ds, di = torch.topk(d, k=tk, dim=1, largest=False, sorted=True)
        return ds, di

    def _aggregate(self, cache, ds, di, beta, noself=False):
        ent = cache.entropies[di].float()
        if noself:
            valid = torch.isfinite(ds).float()
            w = torch.exp(-ent) * torch.exp(-beta * ds.clamp_max(20.0)) * valid
        else:
            w = torch.exp(-ent) * torch.exp(-beta * ds)
        return (cache.values[di].float() * w.unsqueeze(2)).sum(dim=1)

    def _push_ramen(self):
        feats = self._feats
        g = torch.zeros((feats.shape[0], self.grad_dim), device=self.device, dtype=self.params[0].dtype)  # == zeros_like(grads)
        n = 0
        for c in range(self.num_classes):
            if self.cache[c].size == 0:
                continue
            vals, _, ent, sd = DualKeyMeanCache.query(self.cache[c], feats, topk=self.cfg['topk'])
            w = torch.exp(-ent) * torch.exp(-self.beta * sd)
            g += (vals * w.unsqueeze(2)).sum(dim=1)
            n += 1
        return (g / n).float()

    def _push_weighted(self, weights, dino, beta, noself=False, alpha_uniform=None):
        q = self._u if dino else self._feats
        B = q.shape[0]
        cur_pos = torch.arange(self._base_pos, self._base_pos + B, device=self.device).unsqueeze(1)
        act, _ = self._active()
        g = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act):
            ds, di = self._retrieve(self.cache[c], q, dino, beta, noself, cur_pos)
            g_c = self._aggregate(self.cache[c], ds, di, beta, noself)
            if alpha_uniform is not None:
                g.add_(g_c, alpha=alpha_uniform)
            else:
                g.addcmul_(weights[:, i:i + 1], g_c)
        return g

    def _push_dist_keep(self, dino, beta):
        q = self._u if dino else self._feats
        B = q.shape[0]
        act, _ = self._active()
        n_act = len(act)
        min_d = torch.empty((B, n_act), device=self.device, dtype=torch.float32)
        topk_cache = []
        for i, c in enumerate(act):                       # pass 1: distance to every active queue
            ds, di = self._retrieve(self.cache[c], q, dino, beta)
            min_d[:, i] = ds[:, 0]
            topk_cache.append((ds, di))
        k_keep = max(1, math.ceil(FROZEN_KEEP_Q * n_act))
        _, keep = torch.topk(min_d, k=k_keep, dim=1, largest=False)
        w = torch.zeros((B, n_act), device=self.device)
        w.scatter_(1, keep, 1.0 / k_keep)
        g = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act):                       # pass 2: gather gradients only for kept (query, queue)
            col = w[:, i]
            nz = (col > 0).nonzero(as_tuple=True)[0]
            if nz.numel() == 0:
                continue
            ds, di = topk_cache[i]
            g_sub = self._aggregate(self.cache[c], ds[nz], di[nz], beta)
            g.index_add_(0, nz, g_sub * col[nz].unsqueeze(1))
        return g

    def _dino_cm_scores(self, act_t):
        act, _ = self._active()
        means = torch.stack([F.normalize(self.cache[c].dino_mean_sum.unsqueeze(0), dim=1).squeeze(0) for c in act])
        bar = means.mean(dim=0, keepdim=True)
        u_c = F.normalize(self._u.float() - bar, dim=1)
        m_c = F.normalize(means - bar, dim=1)
        return self._std_match_scores(u_c @ m_c.T, self._zs_logits[:, act_t])

    def _push_global(self, M=64):
        B = self._u.shape[0]
        cur_pos = torch.arange(self._base_pos, self._base_pos + B, device=self.device).unsqueeze(1)
        act, _ = self._active()
        top_d = torch.full((B, M), float('inf'), device=self.device)
        top_w = torch.zeros((B, M), device=self.device)
        top_q = torch.zeros((B, M), device=self.device, dtype=torch.long)
        top_s = torch.zeros((B, M), device=self.device, dtype=torch.long)
        for c in act:
            cache = self.cache[c]
            ds, di = self._retrieve(cache, self._u, True, 0.0, noself=True, cur_pos=cur_pos)
            k = min(M, ds.shape[1])
            valid = torch.isfinite(ds[:, :k]).float()
            w = torch.exp(-cache.entropies[di[:, :k]].float()) * torch.exp(-2.5 * ds[:, :k].clamp_max(20.0)) * valid
            cat_d = torch.cat([top_d, ds[:, :k]], 1)
            new_d, sel = torch.topk(cat_d, k=M, dim=1, largest=False, sorted=True)
            top_w = torch.gather(torch.cat([top_w, w], 1), 1, sel)
            top_q = torch.gather(torch.cat([top_q, torch.full((B, k), c, device=self.device, dtype=torch.long)], 1), 1, sel)
            top_s = torch.gather(torch.cat([top_s, di[:, :k]], 1), 1, sel)
            top_d = new_d
        valid = torch.isfinite(top_d)
        eff_w = torch.where(valid, top_w, torch.zeros_like(top_w))
        g = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
        for c in act:
            mask = valid & (top_q == c)
            if not mask.any():
                continue
            b_idx, m_idx = mask.nonzero(as_tuple=True)
            g.index_add_(0, b_idx, self.cache[c].values[top_s[b_idx, m_idx]].float() * eff_w[b_idx, m_idx].unsqueeze(1))
        return g

    def _push_oracle(self):
        """ORACLE: weight 1 on the true-class queue (uses TRUE labels); only queues holding a true class are visited."""
        y = self._y
        act, act_t = self._active()
        match = act_t.unsqueeze(0) == y.unsqueeze(1)
        has = match.any(dim=1, keepdim=True)
        w = torch.where(has, match.float(), torch.full_like(match, 1.0 / len(act), dtype=torch.float32))
        B = y.shape[0]
        beta_d = float(self.beta) * 0.5
        g = torch.zeros((B, self.grad_dim), device=self.device, dtype=torch.float32)
        for i, c in enumerate(act):
            nz = (w[:, i] > 0).nonzero(as_tuple=True)[0]
            if nz.numel() == 0:
                continue
            ds, di = self._retrieve(self.cache[c], self._u[nz], True, beta_d)
            g.index_add_(0, nz, self._aggregate(self.cache[c], ds, di, beta_d) * w[nz, i:i + 1])
        return g

    def _arm_fns(self):
        _, act_t = self._active()
        n_act = act_t.numel()
        beta_d = float(self.beta) * 0.5
        zs = self._zs_logits[:, act_t]
        gen_state = self._gen_state = self.ctrl_gen.get_state()

        def cm_w():
            return F.softmax(self._dino_cm_scores(act_t) / 3.0, dim=1)

        def blend_w():
            return F.softmax((0.5 * zs + 0.5 * self._dino_cm_scores(act_t)) / 3.0, dim=1)

        def ctrl():
            self.ctrl_gen.set_state(gen_state)            # same permutation the sweep will draw
            w = cm_w()
            perm = torch.argsort(torch.rand(w.shape, generator=self.ctrl_gen, device=self.device), dim=1)
            return self._push_weighted(torch.gather(w, 1, perm), True, beta_d)

        return {
            'ramen': self._push_ramen,
            'zs_prob': lambda: self._push_weighted(F.softmax(zs / 3.0, dim=1), False, self.beta),
            'clip_dist_keep': lambda: self._push_dist_keep(False, self.beta),
            'dino_search': lambda: self._push_weighted(None, True, beta_d, alpha_uniform=1.0 / n_act),
            'dino_dist_keep': lambda: self._push_dist_keep(True, beta_d),
            'dino_cm': lambda: self._push_weighted(cm_w(), True, beta_d),
            'dino_blend': lambda: self._push_weighted(blend_w(), True, beta_d),
            'dino_blend_noself': lambda: self._push_weighted(blend_w(), True, beta_d, noself=True),
            'dino_global_m64': self._push_global,
            'ctrl_perm_dino': ctrl,
            'oracle_true_q': self._push_oracle,
        }

    @torch.no_grad()
    def _time_arms(self):
        x, B = self._x, self._x.shape[0]
        st = self.stamps
        act, _ = self._active()
        shared = dict(
            batch=self.batch_idx,
            n_active=len(act),
            mem_entries=int(sum(self.cache[c].size for c in act)),
            t_dino=st['dino_done'] - st['t0'],
            t_fwdbwd=st['first_add'] - st['dino_done'],
            t_write=st['first_query'] - st['first_add'],
            t_ramen_query_inline=st['step_entry'] - st['first_query'],
        )
        self.model.reset_parameters()
        _, shared['t_noadapt'] = self._timeit(lambda: self.model(x))
        self._pending = []
        for name, fn in self._arm_fns().items():
            g, t_push = self._timeit(fn)

            def step_and_forward():
                self.model.reset_parameters()
                self._apply_sign_step(g, B)
                return self.model(x).argmax(dim=1)

            pred, t_sr = self._timeit(step_and_forward)
            self.ctrl_gen.set_state(self._gen_state)
            self._pending.append(dict(shared, arm=name, t_push=t_push, t_step_reforward=t_sr,
                                      uses_dino=name in DINO_ARMS, pred=pred.cpu().numpy()))
        self.model.reset_parameters()

    def _arms_then_step(self):
        super()._arms_then_step()
        ref = self._logs[-1]['pred']
        for r in self._pending:
            j = self.arm_names.index(r['arm'])
            r['pred_match'] = float((r.pop('pred') == ref[:, j]).mean())
            self.rows.append(r)
        self._logs.clear()                              # keep host memory flat; only timings are saved

    def save_log(self, prefix):
        df = pd.DataFrame(self.rows)
        df.to_csv(prefix + '_speed.csv', index=False)
        print(f'wrote {prefix}_speed.csv ({len(df)} rows)', flush=True)


class BenchMethodsMixin:
    def build_method(self, algo, cfg=None):
        if algo != 'SpeedBenchSweep':
            return super().build_method(algo, cfg)
        from copy import deepcopy
        from types import SimpleNamespace
        args = SimpleNamespace(config={**self._load_cfg('Ramen'), **(cfg or {})}, device=self.device,
                               max_batch_size=self.batch_size, use_tbn=False)
        return SpeedBenchSweep(deepcopy(self.clip), self.datasets, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets')
    ap.add_argument('--n_timed', type=int, default=30, help='timed batches spread evenly over the stream')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n_per_domain', type=int, default=None)
    a = ap.parse_args()
    for ds in a.datasets.split(','):
        e = DinoPushExperiment(ds, seed=0, n_per_domain=a.n_per_domain, results_dir=SPEED_DIR)
        e.exp.__class__ = type(f'Bench{type(e.exp).__name__}', (BenchMethodsMixin, type(e.exp)), {})
        e.exp.load()
        n_batches = math.ceil(sum(len(d) for d in e.exp.datasets) / 100)
        every = max(1, n_batches // a.n_timed)
        print(f'{ds}: {n_batches} batches, timing every {every}', flush=True)
        df = e.exp.run('SpeedBenchSweep', name='speed_bench', use_cache=False,
                       cfg={'arms': ARMS, 'ctrl_seed': 0, 'bench_every': every, 'bench_reps': a.reps})
        if a.n_per_domain is None:
            ram = pd.read_pickle(os.path.join(HERE, 'results', os.path.basename(e.exp._cache_path('Ramen'))))
            same = (df.sort_values('position')['pred'].to_numpy() == ram.sort_values('position')['pred'].to_numpy())
            print(f'[SANITY {ds}] bench stream == cached Ramen: {int(same.sum()):,} of {len(same):,}', flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
