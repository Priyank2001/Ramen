"""Experiment harness, sanity checks, analysis tables, and CLI runner for Priority 2: DINOv2 push-vector sweep.

Usage:
    CUDA_VISIBLE_DEVICES=0 HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python run_dino_push.py EuroSAT 0 --smoke
    CUDA_VISIBLE_DEVICES=0 HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python run_dino_push.py EuroSAT,ImageNetC5K,ImageNetVariants 0
    HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen \
        /home/liyana/anaconda3/envs/tta/bin/python run_dino_push.py --summary
"""
import argparse
import gc
import os
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ramen_analysis import EXPERIMENTS  # noqa: E402

sys.path.insert(0, HERE)
from dp_configs import ARMS, DATA_ROOT, DATASETS, RESULTS_DIR, RUN_NAME, SMOKE_DIR  # noqa: E402
from dp_registry import config_name, get_method_class  # noqa: E402


class LocalMethodsMixin:
    def build_method(self, algo, cfg=None):
        args = SimpleNamespace(
            config={**self._load_cfg(config_name(algo)), **(cfg or {})},
            device=self.device,
            max_batch_size=self.batch_size,
            use_tbn=False,
        )
        return get_method_class(algo)(deepcopy(self.clip), self.datasets, args)


def domain_avg(correct, domain):
    return float(100.0 * pd.Series(np.asarray(correct)).groupby(np.asarray(domain)).mean().mean())


class DinoPushExperiment:
    def __init__(self, dataset, seed=0, n_per_domain=None, results_dir=RESULTS_DIR, arms=ARMS):
        self.dataset = dataset
        self.seed = seed
        d = DATASETS[dataset]
        os.makedirs(results_dir, exist_ok=True)
        base = EXPERIMENTS[dataset]
        cls = type(f'DP{base.__name__}', (LocalMethodsMixin, base), {})
        self.exp = cls(
            data_root=DATA_ROOT,
            results_dir=results_dir,
            model=d['model'],
            num_workers=d['num_workers'],
            tta_mode='mixed',
            batch_size=100,
            n_per_domain=n_per_domain,
            seed=seed,
        )
        self.floor = d['floor']
        self.arms = list(arms)
        self.run_name = RUN_NAME
        self.loaded = False
        self.dp = None

    def _npz_path(self):
        return self.exp._cache_path(self.run_name)[:-4] + '_dp.npz'

    def _ensure_loaded(self):
        if not self.loaded:
            self.exp.load()
            self.loaded = True

    def run(self, use_cache=True):
        for base_name in ('NoAdapt', 'Ramen'):
            cp = self.exp._cache_path(base_name)
            if use_cache and os.path.exists(cp):
                self.exp.results[base_name] = pd.read_pickle(cp)
            else:
                self._ensure_loaded()
                self.exp.run(base_name, use_cache=use_cache)
                gc.collect()
                torch.cuda.empty_cache()

        sw_cp = self.exp._cache_path(self.run_name)
        if not (use_cache and os.path.exists(sw_cp) and os.path.exists(self._npz_path())):
            self._ensure_loaded()
            cfg = {'arms': self.arms, 'ctrl_seed': self.seed}
            self.exp.run('RamenDinoPushSweep', name=self.run_name, cfg=cfg, use_cache=False)
            gc.collect()
            torch.cuda.empty_cache()

        self.exp.results[self.run_name] = pd.read_pickle(sw_cp)
        self.dp = dict(np.load(self._npz_path(), allow_pickle=True))
        return self

    def frame(self):
        ref = self.exp.results['NoAdapt'].sort_values('position').reset_index(drop=True)
        out = ref[['position', 'domain', 'domain_idx', 'sample_idx', 'label']].copy()
        for col, name in (('zero_shot', 'NoAdapt'), ('cached_ramen', 'Ramen'), ('run', self.run_name)):
            df = self.exp.results[name].sort_values('position').reset_index(drop=True)
            assert (df['sample_idx'].to_numpy() == ref['sample_idx'].to_numpy()).all(), f'{name} sample mismatch'
            assert (df['domain_idx'].to_numpy() == ref['domain_idx'].to_numpy()).all(), f'{name} domain mismatch'
            out[col] = df['pred'].to_numpy()
        order = self.exp.results[self.run_name]['position'].to_numpy().argsort()
        assert (self.dp['label'][order] == out['label'].to_numpy()).all(), 'npz labels misaligned'
        for j, a in enumerate(self.dp['arms']):
            out[str(a)] = self.dp['pred'][order, j]
        out['dino_knn_pred'] = self.dp['dino_knn_pred'][order]
        out['dino_cm_pred'] = self.dp['dino_cm_pred'][order]
        return out

    def sanity_check(self):
        f = self.frame()
        n = len(f)
        for col in ('run', 'ramen'):
            same = int((f[col].to_numpy() == f['cached_ramen'].to_numpy()).sum())
            pct = 100.0 * same / n
            print(f"  [SANITY {self.dataset}] {col} == this server's Ramen: {same:,} of {n:,} ({pct:.4f}%)",
                  flush=True)
            assert same == n, f'Sanity check failed on {self.dataset}: {col} {same}/{n}'
        return True

    def table(self):
        f = self.frame()
        order = self.exp.results[self.run_name]['position'].to_numpy().argsort()
        labels = f['label'].to_numpy()
        domains = f['domain'].to_numpy()
        zs = f['zero_shot'].to_numpy()
        zs_wrong = zs != labels
        zs_right = zs == labels

        ramen_acc = domain_avg(f['cached_ramen'].to_numpy() == labels, domains)
        zs_acc = domain_avg(zs == labels, domains)
        rows = [
            dict(
                Arm='NoAdapt (zero-shot)', Acc=round(zs_acc, 2), vs_Ramen=round(zs_acc - ramen_acc, 2),
                Delta_img=int((zs == labels).sum() - (f['cached_ramen'].to_numpy() == labels).sum()),
                Fixed_vs_ZS=0, Broken_vs_ZS=0,
                cos_u_wrong=np.nan, cos_u_right=np.nan, cos_s_wrong=np.nan,
                true_w_wrong=np.nan, N_eff=np.nan, Verdict='zero-shot',
            ),
        ]
        for j, a_raw in enumerate(self.dp['arms']):
            a = str(a_raw)
            p = f[a].to_numpy()
            acc = domain_avg(p == labels, domains)
            d = acc - ramen_acc
            d_img = int((p == labels).sum() - (f['cached_ramen'].to_numpy() == labels).sum())
            fix = int((zs_wrong & (p == labels)).sum())
            brk = int((zs_right & (p != labels)).sum())
            cu = self.dp['cos_u'][order, j]
            cs = self.dp['cos_s'][order, j]
            tw = self.dp['true_w'][order, j]
            ne = self.dp['neff'][order, j]
            if a == 'ramen':
                verdict = 'baseline'
            elif a.startswith('oracle'):
                verdict = 'ORACLE'
            elif a.startswith('ctrl'):
                verdict = 'control'
            else:
                verdict = 'works' if d > self.floor else ('hurts' if d < -self.floor else 'null')
            rows.append(dict(
                Arm=a,
                Acc=round(acc, 2),
                vs_Ramen=round(d, 2),
                Delta_img=d_img,
                Fixed_vs_ZS=fix,
                Broken_vs_ZS=brk,
                cos_u_wrong=round(float(np.median(cu[zs_wrong])), 4),
                cos_u_right=round(float(np.median(cu[zs_right])), 4),
                cos_s_wrong=round(float(np.median(cs[zs_wrong])), 4),
                true_w_wrong=round(float(100.0 * np.mean(tw[zs_wrong])), 2),
                N_eff=round(float(np.mean(ne)), 1),
                Verdict=verdict,
            ))
        return pd.DataFrame(rows)

    def offline_classifier_table(self):
        """Accuracy of label-free DINOv2-16NN and DINO-class-mean readouts alone (no gradient step)."""
        f = self.frame()
        labels = f['label'].to_numpy()
        domains = f['domain'].to_numpy()
        zs = f['zero_shot'].to_numpy()
        zs_wrong = zs != labels
        rows = []
        for name, col in (('zero_shot', 'zero_shot'), ('dino_16nn_vote', 'dino_knn_pred'),
                          ('dino_cm_top1', 'dino_cm_pred')):
            p = f[col].to_numpy()
            rows.append(dict(
                Classifier=name,
                Acc_dom_avg=round(domain_avg(p == labels, domains), 2),
                Correct=f"{int((p == labels).sum()):,} of {len(f):,}",
                Acc_on_ZS_wrong=round(float(100.0 * (p[zs_wrong] == labels[zs_wrong]).mean()), 2),
            ))
        return pd.DataFrame(rows)


def print_summary(results_dir=RESULTS_DIR):
    for ds in DATASETS:
        e = DinoPushExperiment(ds, seed=0, results_dir=results_dir)
        if not os.path.exists(e._npz_path()):
            continue
        e.run(use_cache=True)
        print(f"\n=== {ds} ({DATASETS[ds]['label']}, floor={e.floor:.2f}) ===")
        e.sanity_check()
        print(e.table().to_string(index=False))
        print('\nOffline classifiers (no gradient step):')
        print(e.offline_classifier_table().to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='?', default='EuroSAT,ImageNetC5K,ImageNetVariants')
    ap.add_argument('seed', nargs='?', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()

    if args.summary:
        print_summary(SMOKE_DIR if args.smoke else RESULTS_DIR)
        return

    n_per = 200 if args.smoke else None
    r_dir = SMOKE_DIR if args.smoke else RESULTS_DIR
    for ds in [d.strip() for d in args.datasets.split(',') if d.strip()]:
        e = DinoPushExperiment(ds, seed=args.seed, n_per_domain=n_per, results_dir=r_dir)
        e.run(use_cache=True)
        e.sanity_check()
        print(f"\n=== {ds} (seed {args.seed}, {'smoke' if args.smoke else 'full'}) ===", flush=True)
        print(e.table().to_string(index=False), flush=True)
        print(e.offline_classifier_table().to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
