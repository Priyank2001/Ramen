"""
Leave-one-out gradient probe on one dataset and seed (cached in new_experiments/results/ like every exp.run()).

Smoke (200 images per domain, ./smoke): runs NoAdapt, Ramen, ga_probe_loo_off, ga_probe_loo and checks that
ga_probe_loo_off == Ramen on 100.00% of images and that its zero-shot-queue top-1 is the image itself whenever stored.
    CUDA_VISIBLE_DEVICES=2 python run_loo.py ImageNetC5K 0 --smoke smoke
Full run (ga_probe_loo only; NoAdapt / Ramen / ga_probe are cached), detached:
    CUDA_VISIBLE_DEVICES=2 setsid nohup python run_loo.py ImageNetC5K 0 > logs/ImageNetC5K_s0.log 2>&1 < /dev/null &
"""
import sys
import time

from loo_configs import LOO_RUN, OFF_RUN
from loo_experiment import LOOExperiment


def timed(exp, name):
    t = time.time()
    exp.run(name)
    print(f'[{time.strftime("%H:%M:%S")}] {exp.dataset} s{exp.seed}: {name} done in {(time.time() - t) / 60:.1f} min',
          flush=True)


def main():
    dataset, seed = sys.argv[1], int(sys.argv[2])
    smoke = '--smoke' in sys.argv
    kwargs = dict(n_per_domain=200, results_dir=sys.argv[sys.argv.index('--smoke') + 1]) if smoke else {}
    exp = LOOExperiment(dataset, seed=seed, **kwargs)
    names = ('NoAdapt', 'Ramen', OFF_RUN, LOO_RUN) if smoke else ('NoAdapt', 'Ramen', LOO_RUN)
    for name in names:
        timed(exp, name)
    if smoke:
        ok = exp.same_predictions('Ramen', OFF_RUN)
        off = exp.frame(OFF_RUN)
        st = off['own_stored'] == 1
        self_top = int(off.loc[st, 'nn_is_self'].sum())
        print(f'off: zero-shot-queue top-1 is the image itself on {self_top:,} of {int(st.sum()):,} stored images')
        loo = exp.frame(LOO_RUN)
        print(f'loo: top-1 is the image itself on {int(loo["nn_is_self"].sum())} images (must be 0); '
              f'part_self non-zero on {int((loo["part_self"] != 0).sum())} (must be 0)')
        if not (ok and self_top == int(st.sum()) and loo['nn_is_self'].sum() == 0 and (loo['part_self'] == 0).all()):
            sys.exit('SMOKE CHECK FAILED')
    df = exp.frame(LOO_RUN)
    acc = df.groupby('domain')['ok'].mean().mean() * 100
    print(f'{LOO_RUN}: domain-averaged accuracy {acc:.2f}')
    print(df.groupby('outcome', observed=False)[['cos_update', 'cos_step', 'cos_self', 'cos_update_shuffled']]
          .median().round(4).to_string())


if __name__ == '__main__':
    main()
