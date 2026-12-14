"""
Pre-registered seeds 1–4 for Ramen, `beta5` and `dist_keep` on ImageNet-C 5K (README "Verdicts": beta = 5 and
q = 0.3127 frozen from seed 0). Same as run_domain_oracle.py, except `dist_keep` uses the frozen seed-0 q instead of
reading it from that seed's `dom_weight` oracle run (which is not run for seeds 1–4).

    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_seeds.py ImageNetC5K 1 2 > logs/seeds_gpu0.log 2>&1 < /dev/null &
    CUDA_VISIBLE_DEVICES=1 setsid nohup $PY run_seeds.py ImageNetC5K 3 4 > logs/seeds_gpu1.log 2>&1 < /dev/null &
Per seed, in order: Ramen (its stream order supplies the domains), NoAdapt, beta5, dist_keep.
"""
import sys

from do_experiment import DomainOracleExperiment
from run_domain_oracle import timed

FROZEN_Q = 0.31267502179244855      # kept share of dom_weight, ImageNet-C 5K seed 0 (README: q = 0.3127)
SEED_RUNS = ['Ramen', 'NoAdapt', 'beta5', 'dist_keep']


class FrozenQExperiment(DomainOracleExperiment):
    """kept_share is only used to set keep_prob for size_weight / dist_keep; here it returns the frozen seed-0 q."""

    def kept_share(self, name):
        assert name == 'dom_weight', name
        return FROZEN_Q


def main():
    dataset, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    for seed in seeds:
        e = FrozenQExperiment(dataset, seed=seed)
        for name in SEED_RUNS:
            timed(e, name)
        e.same_predictions('Ramen', 'beta5')        # prints the stream check and agreement
    print('done', flush=True)


if __name__ == '__main__':
    main()
