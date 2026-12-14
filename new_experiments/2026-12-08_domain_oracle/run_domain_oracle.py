"""
True-domain oracle runs on one dataset / seed. Results in ./results (or ./smoke).

Smoke (200 images per corruption): Ramen, dom_off, then every oracle run; checks dom_off == Ramen on 100.00% and that
every retrieved entry of a dom_* run has the query's TRUE corruption.
    PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/tta/bin/python run_domain_oracle.py ImageNetC5K 0 --smoke
Full run, a list of runs in order (Ramen first: its stream order supplies the domains), detached:
    PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=1 setsid nohup ~/anaconda3/envs/tta/bin/python run_domain_oracle.py ImageNetC5K 0 \
        Ramen NoAdapt dom_retrieve rand_retrieve > logs/ImageNetC5K_s0_a.log 2>&1 < /dev/null &
"""
import gc
import sys
import time

import numpy as np
import torch

from do_configs import ORACLE_RUNS
from do_experiment import DomainOracleExperiment


def timed(e, name):
    t = time.time()
    e.run(name)
    gc.collect()
    torch.cuda.empty_cache()
    acc = e.accuracy(name)
    print(f'[{time.strftime("%H:%M:%S")}] {e.dataset} s{e.seed}: {name} {acc:.2f}% (domain-avg) in '
          f'{(time.time() - t) / 60:.1f} min; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)


def smoke_checks(e):
    ok = e.same_predictions('Ramen', 'dom_off')
    order = e.results('Ramen')
    true_dom = order.domain_idx.to_numpy()
    for name in ORACLE_RUNS:
        ids, w = e.support(name)
        q = np.repeat(np.arange(len(ids)), ids.shape[1]).reshape(ids.shape)
        used = (ids >= 0) & (w > 0)
        match = (true_dom[ids[used]] == true_dom[q[used]]).mean()
        log = e.domain_log(name)
        print(f'{name}: retrieved entries with the query\'s true corruption {match:.2%} '
              f'(of {int(used.sum()):,} logged); mean queues used {log.n_used.mean():.1f} of {log.n_nonempty.mean():.1f}; '
              f'nn_same {log.nn_same.mean():.1f}, nn_true_same {log.nn_true_same.mean():.1f}', flush=True)
        if name.startswith('dom_') and match < 1:
            ok = False
    return ok


def main():
    dataset, seed = sys.argv[1], int(sys.argv[2])
    smoke = '--smoke' in sys.argv
    e = DomainOracleExperiment(dataset, seed=seed, smoke=smoke)
    names = ['Ramen', 'dom_off'] + ORACLE_RUNS if smoke else [a for a in sys.argv[3:] if not a.startswith('--')]
    for name in names:
        timed(e, name)
    if smoke and not smoke_checks(e):
        sys.exit('SMOKE CHECK FAILED')
    print('done', flush=True)


if __name__ == '__main__':
    main()
