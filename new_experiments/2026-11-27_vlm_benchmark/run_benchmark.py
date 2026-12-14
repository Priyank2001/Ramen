"""
Runner for the VLM-TTA benchmark (conda env RAMEN; see README.md).

    python run_benchmark.py --check-data                       # no GPU: test-set sizes, labels, class names, image decoding
    CUDA_VISIBLE_DEVICES=0 python run_benchmark.py --smoke     # 200 images per dataset: runs end to end, bs 1 vs 100, timing
    CUDA_VISIBLE_DEVICES=0 python run_benchmark.py --check-active  # RamenActive 'all' == Ramen on 200-image subsets
    CUDA_VISIBLE_DEVICES=0 python run_benchmark.py DTD 0 Ramen --bs 1     # dataset, seed, run (NoAdapt | Ramen | active_prob_T3)

Long runs: setsid nohup ... > logs/<name>.log 2>&1 < /dev/null &
Results are cached in new_experiments/results/ as VLMB_<dataset>_clip_vitbase16_mixed_nall_bs<bs>_s<seed>_<run>.pkl.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark_experiment import DATA_ROOT, make_benchmark  # noqa: E402
from benchmark_specs import BENCHMARK  # noqa: E402

RUNS = {'NoAdapt': ('NoAdapt', None),
        'Ramen': ('Ramen', None),
        # zero-shot-weighted active set, T = 3 (confirmed on ImageNet-C, DomainNet, ImageNet-R/A/Sketch at batch 100)
        'active_prob_T3': ('RamenActive', {'active_set': 'prob', 'temperature': 3.0, 'log_queue': False}),
        # selector 'all' must reproduce Ramen exactly (check_active_equivalence); not a result
        'active_all': ('RamenActive', {'active_set': 'all', 'log_queue': False})}


def check_data(n_decode=20):
    """Loader checks against the literature's test sets; decodes the first, last and n_decode random images."""
    rows = []
    for name, spec in BENCHMARK.items():
        data = spec.loader(root=DATA_ROOT)
        ds = data.datasets[0]
        labels = np.array(ds.targets)
        rng = np.random.default_rng(0)
        picks = [0, len(ds) - 1, *rng.choice(len(ds), n_decode, replace=False)]
        sizes = []
        for i in picks:
            with Image.open(ds.samples[i][0]) as img:
                sizes.append(img.convert('RGB').size)
        ok = (len(ds) == spec.n_test and data.num_classes == spec.num_classes
              and set(labels.tolist()) == set(range(spec.num_classes)))
        rows.append({'dataset': name, 'test images': len(ds), 'expected': spec.n_test, 'classes': data.num_classes,
                     'images/class min-max': f'{np.bincount(labels).min()}-{np.bincount(labels).max()}',
                     'decoded': len(sizes), 'first names': ', '.join(data.classes[:3]),
                     'prompt': (spec.templates or ('7-template ensemble',))[0], 'OK': ok})
    table = pd.DataFrame(rows).set_index('dataset')
    print(table.to_string())
    if not table.OK.all():
        sys.exit(f'FAILED: {list(table.index[~table.OK])}')


def check_no_drift(name='DTD', n=10):
    """Guard for the max_batch_size == 1 bug: after n one-image Ramen steps the pretrained norm weights are unchanged."""
    import torch
    exp = make_benchmark(name, seed=0, n_per_domain=n, batch_size=1, num_workers=0)
    method = exp.build_method('Ramen')
    norms = [m for m in method.model.model.modules() if hasattr(m, 'weight_by_sample')]
    before = [(m.weight.clone(), m.bias.clone()) for m in norms]
    for i in range(n):
        method(exp.datasets[0][i][0][None].to(exp.device))
    changed = sum(not (torch.equal(w, m.weight) and torch.equal(b, m.bias)) for (w, b), m in zip(before, norms))
    print(f'drift check: {changed} of {len(norms)} norm layers changed their pretrained weights after {n} bs-1 steps')
    assert changed == 0
    del method
    torch.cuda.empty_cache()


def check_active_equivalence(n=200, datasets=('DTD', 'EuroSAT', 'ImageNet')):
    """
    RamenActive with selector 'all' must give 100.00% the same predictions as Ramen, at batch 1 and batch 100, on an
    n-image subset of one dataset per cache-settings regime: DTD (topk 5, beta 5), EuroSAT (topk 50, beta 5),
    ImageNet (topk 1, beta 0). Runs are cached under check_* names and deleted afterwards.
    """
    rows = []
    for name in datasets:
        for bs in (1, 100):
            exp = make_benchmark(name, seed=0, n_per_domain=n, batch_size=bs)
            out = {}
            for run in ('Ramen', 'active_all', 'active_prob_T3'):
                algo, cfg = RUNS[run]
                start = time.time()
                df = exp.run(algo, name=f'check_{run}', cfg=cfg, use_cache=False)
                out[run] = (df.sort_values('sample_idx').pred.values, df.correct.mean() * 100, time.time() - start)
                for suffix in ('', '_stats'):
                    path = exp._cache_path(f'check_{run}').replace('.pkl', f'{suffix}.pkl')
                    if os.path.exists(path):
                        os.remove(path)
            same = int((out['Ramen'][0] == out['active_all'][0]).sum())
            rows.append({'dataset': name, 'bs': bs, 'images': len(out['Ramen'][0]),
                         'all == Ramen': f'{same}/{len(out["Ramen"][0])}',
                         'Ramen acc': round(out['Ramen'][1], 2), 'all acc': round(out['active_all'][1], 2),
                         'T3 acc': round(out['active_prob_T3'][1], 2),
                         'Ramen s/img': round(out['Ramen'][2] / n, 3), 'T3 s/img': round(out['active_prob_T3'][2] / n, 3),
                         'OK': same == len(out['Ramen'][0])})
            print(pd.DataFrame([rows[-1]]).to_string(index=False), flush=True)
    table = pd.DataFrame(rows)
    print('\nACTIVE EQUIVALENCE SUMMARY')
    print(table.to_string(index=False))
    if not table.OK.all():
        sys.exit('FAILED: active_all differs from Ramen')


def smoke(n=200, datasets=None):
    """
    Every dataset on an n-image subset (seed 0): NoAdapt and Ramen at batch 1 and batch 100, cached under
    smoke_* names and deleted afterwards. Checks the runs complete, that zero-shot predictions do not depend on the
    batch size, and times Ramen at batch 1 to project full-run times.
    """
    rows = []
    for name in datasets or BENCHMARK:
        spec, row = BENCHMARK[name], {'dataset': name}
        preds = {}
        for bs in (1, 100):
            exp = make_benchmark(name, seed=0, n_per_domain=n, batch_size=bs)
            for run in ('NoAdapt', 'Ramen'):
                algo, cfg = RUNS[run]
                start = time.time()
                df = exp.run(algo, name=f'smoke_{run}', cfg=cfg, use_cache=False)
                seconds = time.time() - start
                os.remove(exp._cache_path(f'smoke_{run}'))
                preds[run, bs] = df.sort_values('sample_idx').pred.values
                row[f'{run} bs{bs}'] = round(df.correct.mean() * 100, 1)
                if run == 'Ramen' and bs == 1:
                    row['Ramen bs1 s/img'] = round(seconds / len(df), 3)
                    row['projected full bs1 (h)'] = round(seconds / len(df) * spec.n_test / 3600, 2)
        row['zero-shot same pred bs1 vs bs100 (%)'] = round((preds['NoAdapt', 1] == preds['NoAdapt', 100]).mean() * 100, 1)
        row['Ramen cfg'] = {k: v for k, v in exp._load_cfg('Ramen').items() if k in ('max_capacity', 'topk', 'beta')}
        rows.append(row)
        print(pd.DataFrame([row]).set_index('dataset').to_string(), flush=True)
    print('\nSMOKE SUMMARY')
    print(pd.DataFrame(rows).set_index('dataset').to_string())


def run(dataset, seed, name, batch_size):
    exp = make_benchmark(dataset, seed=seed, batch_size=batch_size)
    algo, cfg = RUNS[name]
    df = exp.run(algo, name=name, cfg=cfg, capture_probs=True, capture_features=name == 'NoAdapt')
    print(f'{dataset} seed {seed} bs {batch_size} {name}: accuracy {df.correct.mean() * 100:.2f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check-data', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--check-active', action='store_true', help='RamenActive all == Ramen on subsets, bs 1 and 100')
    p.add_argument('--n', type=int, default=200, help='smoke: images per dataset')
    p.add_argument('--datasets', nargs='*', help='smoke: subset of datasets')
    p.add_argument('dataset', nargs='?', choices=list(BENCHMARK))
    p.add_argument('seed', nargs='?', type=int)
    p.add_argument('run', nargs='?', choices=list(RUNS))
    p.add_argument('--bs', type=int, default=1)
    a = p.parse_args()
    if a.check_data:
        check_data()
    elif a.check_active:
        check_active_equivalence(a.n)
    elif a.smoke:
        check_no_drift()
        smoke(a.n, a.datasets)
    else:
        run(a.dataset, a.seed, a.run, a.bs)
