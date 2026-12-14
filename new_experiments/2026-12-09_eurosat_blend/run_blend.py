"""
Run RamenBlendRecorder for one dataset and some seeds, then the sanity checks.

    PY="env HOME=/home/liyana/priyank PYTHONPATH=/home/liyana/priyank/pylibs_ramen /home/liyana/anaconda3/envs/tta/bin/python"
    CUDA_VISIBLE_DEVICES=0 $PY run_blend.py EuroSAT 0 --smoke                  # 200 images per domain, ./smoke
    CUDA_VISIBLE_DEVICES=0 setsid nohup $PY run_blend.py EuroSAT 0 1 2 3 4 > logs/eurosat.log 2>&1 < /dev/null &
--quiet: sanity checks only (no accuracy printed), for runs whose numbers must stay unseen until analysis.
"""
import sys
import time

from eb_experiment import BlendExperiment


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    dataset, seeds = args[0], [int(s) for s in args[1:]]
    smoke, quiet = '--smoke' in sys.argv, '--quiet' in sys.argv
    ok = True
    for seed in seeds:
        t = time.time()
        e = BlendExperiment(dataset, seed=seed, smoke=smoke).run()
        print(f'[{time.strftime("%H:%M:%S")}] {dataset} s{seed} recorded in {(time.time() - t) / 60:.1f} min', flush=True)
        ok &= e.sanity_check()
        if smoke and not quiet:
            print(e.table().to_string(index=False, float_format=lambda v: f'{v:.2f}'), flush=True)
    print('done' if ok else 'SANITY FAILED', flush=True)


if __name__ == '__main__':
    main()
