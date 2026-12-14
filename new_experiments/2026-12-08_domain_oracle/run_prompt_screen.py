"""
Offline prompt-bank screen (README "Follow-up"). No Ramen run; replays the memory from cached zero-shot features.

    PYTHONPATH=/home/liyana/priyank/pylibs_ramen CUDA_VISIBLE_DEVICES=0 ~/anaconda3/envs/tta/bin/python \
        run_prompt_screen.py ImageNetC5K ImageNetVariants
    --q 0.114   override q (default: kept share of dom_weight from ./results if it exists, else 0.114 from the smoke run)

Writes pb_tables/<ds>_scores.csv, <ds>_per_domain.csv, and pb_tables/verdict_G2.json (ImageNet-C picks the bank).
"""
import json
import os
import sys
import time

from pb_screen import PromptBankScreen

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, 'pb_tables')
SMOKE_Q = 0.114


def default_q():
    try:
        from do_experiment import DomainOracleExperiment
        e = DomainOracleExperiment('ImageNetC5K', seed=0)
        if e.is_cached('dom_weight'):
            return e.kept_share('dom_weight'), 'dom_weight full run'
    except Exception as err:  # noqa: BLE001  (the oracle run may not have finished)
        print('could not read dom_weight:', err)
    return SMOKE_Q, 'smoke run (fallback)'


def g2(t):
    """Pre-registered G2 on the ImageNet-C table."""
    eligible = t[(t.kind == 'js') & t.bank.isin(['paste5', 'generic20'])]
    best = eligible.loc[eligible.precision_at_q.idxmax()]
    img = float(t.loc[t.score == 'image_dist', 'precision_at_q'].iloc[0])
    return {'best_score': best.score, 'best_precision_at_q': float(best.precision_at_q), 'image_dist_precision_at_q': img,
            'base_rate': float(t.loc[t.score == 'random', 'precision_at_q'].iloc[0]),
            'pass': bool(best.precision_at_q >= 0.5 and best.precision_at_q >= img + 0.10),
            'image_dist_alone_ge_0.5': bool(img >= 0.5)}


if __name__ == '__main__':
    os.makedirs(TABLES, exist_ok=True)
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--q' in sys.argv:
        q, src = float(sys.argv[sys.argv.index('--q') + 1]), 'command line'
        args = [a for a in args if a != sys.argv[sys.argv.index('--q') + 1]]
    else:
        q, src = default_q()
    print(f'q = {q:.4f} ({src})', flush=True)
    for ds in args or ['ImageNetC5K', 'ImageNetVariants']:
        t0 = time.time()
        t, per = PromptBankScreen(ds, q=q).run()
        t.to_csv(os.path.join(TABLES, f'{ds}_scores.csv'), index=False)
        per.to_csv(os.path.join(TABLES, f'{ds}_per_domain.csv'), index=False)
        print(f'{ds}: {t.pairs.iloc[0]:,} pairs, same-domain base rate {t.attrs["base_rate"]:.4f}, '
              f'{time.time() - t0:.0f}s', flush=True)
        print(t.drop(columns=['pairs', 'pairs_same_domain', 'q']).round(4).to_string(index=False), flush=True)
        if ds == 'ImageNetC5K':
            v = {'q': q, 'q_source': src, **g2(t)}
            json.dump(v, open(os.path.join(TABLES, 'verdict_G2.json'), 'w'), indent=1)
            print(json.dumps(v, indent=1), flush=True)
