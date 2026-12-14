"""Pure analysis tables and hypothesis verdicts for offline 512-D baselines (no GPU, read-only).

Usage:
    from b512_analysis import load_all, summary_table, verdict_table, per_domain_table
    data = load_all()
    print(summary_table(data, source='NoAdapt'))
"""
import json
import os
import numpy as np
import pandas as pd

from b512_configs import DATASETS, METHOD_ORDER, METHODS, OUT_DIR, SOURCES


def load_all(out_dir=OUT_DIR, tag='nall'):
    """Load saved summary JSONs and prediction bundles for all finished datasets."""
    out = {}
    for ds in DATASETS:
        sp = os.path.join(out_dir, f'{ds}_s0_{tag}_summary.json')
        pp = os.path.join(out_dir, f'{ds}_s0_{tag}_preds.npz')
        if os.path.exists(sp):
            with open(sp) as f:
                s = json.load(f)
            out[ds] = dict(summary=s, preds_path=pp)
    return out


def dataset_overview(loaded):
    """Section 2 table: images, domains, classes, NoAdapt & Ramen correct counts and accuracies."""
    rows = []
    for ds, item in loaded.items():
        s = item['summary']
        z = np.load(item['preds_path'], allow_pickle=True)
        labels = z['label']
        zs = z['zs_pred']
        rm = z['ramen_pred']
        n = len(labels)
        n_dom = len(np.unique(z['domain']))
        zs_ok = int((zs == labels).sum())
        rm_ok = int((rm == labels).sum())
        rows.append({
            'Dataset': DATASETS[ds]['label'],
            'Model': DATASETS[ds]['model'],
            'Images': f'{n:,}',
            'Domains': n_dom,
            'Classes': s['num_classes'],
            'NoAdapt (dom-avg %)': f"{s['NoAdapt_acc']:.2f}",
            'NoAdapt right (pooled)': f"{zs_ok:,} of {n:,} ({zs_ok/n:.1%})",
            'Ramen (dom-avg %)': f"{s['Ramen_acc']:.2f}",
            'Ramen right (pooled)': f"{rm_ok:,} of {n:,} ({rm_ok/n:.1%})",
            'Floor': f"{s['floor']:.2f}",
        })
    return pd.DataFrame(rows)


def summary_table(loaded, source):
    """Domain-averaged accuracy and delta vs Ramen across all datasets for one feature source."""
    rows = []
    for m in METHOD_ORDER:
        row = {'Method': METHODS[m]['label'], 'Key': m}
        wins, losses = 0, 0
        for ds, item in loaded.items():
            s = item['summary']
            floor = s['floor']
            r = s['runs'][f'{source}__{m}']
            d = r['vs_ramen']
            d_img = r['fixed_vs_ramen'] - r['broken_vs_ramen']
            mark = ''
            if d > floor:
                mark = ' *'
                wins += 1
            elif d < -floor:
                mark = ' !'
                losses += 1
            row[f"{DATASETS[ds]['label']} (f={floor:.2f})"] = (
                f"{r['acc']:.2f}% ({d:+.2f}, {d_img:+,d}){mark}"
            )
        row['> +floor'] = f'{wins} of {len(loaded)}'
        row['< -floor'] = f'{losses} of {len(loaded)}'
        rows.append(row)
    return pd.DataFrame(rows)


def detailed_dataset_table(loaded, ds):
    """Detailed per-dataset table across both sources: correct counts, acc, deltas, fixed/broken, agreement."""
    s = loaded[ds]['summary']
    n = s['n']
    floor = s['floor']
    rows = [
        dict(
            Source='Baseline', Method='NoAdapt (zero-shot)',
            Correct=f"{int((np.load(loaded[ds]['preds_path'], allow_pickle=True)['zs_pred'] == np.load(loaded[ds]['preds_path'], allow_pickle=True)['label']).sum()):,} of {n:,}",
            Acc=s['NoAdapt_acc'], vs_Ramen=s['NoAdapt_acc'] - s['Ramen_acc'],
            vs_ZS=0.0, Fixed_vs_ZS='—', Broken_vs_ZS='—',
            Fixed_vs_Ramen='—', Broken_vs_Ramen='—', Same_as_Ramen='—', Verdict='zero-shot',
        ),
        dict(
            Source='Baseline', Method='Ramen',
            Correct=f"{int((np.load(loaded[ds]['preds_path'], allow_pickle=True)['ramen_pred'] == np.load(loaded[ds]['preds_path'], allow_pickle=True)['label']).sum()):,} of {n:,}",
            Acc=s['Ramen_acc'], vs_Ramen=0.0,
            vs_ZS=s['Ramen_acc'] - s['NoAdapt_acc'], Fixed_vs_ZS='—', Broken_vs_ZS='—',
            Fixed_vs_Ramen='—', Broken_vs_Ramen='—', Same_as_Ramen=f'{n:,} (100.0%)', Verdict='baseline',
        ),
    ]
    for src in SOURCES:
        for m in METHOD_ORDER:
            r = s['runs'][f'{src}__{m}']
            d = r['vs_ramen']
            verdict = 'works' if d > floor else ('hurts' if d < -floor else 'null')
            rows.append(dict(
                Source=src,
                Method=METHODS[m]['label'],
                Correct=f"{r['n_correct']:,} of {n:,} ({r['n_correct']/n:.1%})",
                Acc=round(r['acc'], 2),
                vs_Ramen=round(d, 2),
                vs_ZS=round(r['vs_zs'], 2),
                Fixed_vs_ZS=f"{r['fixed_vs_zs']:,}",
                Broken_vs_ZS=f"{r['broken_vs_zs']:,}",
                Fixed_vs_Ramen=f"{r['fixed_vs_ramen']:,}",
                Broken_vs_Ramen=f"{r['broken_vs_ramen']:,}",
                Same_as_Ramen=f"{r['same_as_ramen']:,} ({r['same_as_ramen']/n:.1%})",
                Verdict=verdict,
            ))
    return pd.DataFrame(rows)


def verdict_table(loaded):
    """Pre-registered H1, H2, H3 hypothesis verdicts."""
    rows = []
    # H1 & H2 per method
    for h_id, src, desc in [
        ('H1', 'NoAdapt', 'Standalone 512-D beats Ramen (> +floor on >=2/5, > -floor on all 5)'),
        ('H2', 'Ramen', 'Stacked 512-D adds to Ramen (> +floor on >=2/5, > -floor on all 5)'),
    ]:
        for m in METHOD_ORDER:
            if m == 'transclip_iso':
                continue
            wins, hurts, ds_list = 0, 0, []
            for ds, item in loaded.items():
                s = item['summary']
                d = s['runs'][f'{src}__{m}']['vs_ramen']
                f = s['floor']
                if d > f:
                    wins += 1
                    ds_list.append(f"{ds}({d:+.2f})")
                elif d < -f:
                    hurts += 1
            passed = (wins >= 2) and (hurts == 0)
            rows.append(dict(
                Hypothesis=f'{h_id} ({m})',
                Rule=desc,
                Above_Floor=f'{wins} of {len(loaded)}',
                Below_Neg_Floor=f'{hurts} of {len(loaded)}',
                Datasets_Above=', '.join(ds_list) or 'none',
                Verdict='PASS' if passed else 'FAIL',
            ))

    # H3: diagonal vs isotropic Sigma in Online-TransCLIP
    for src in SOURCES:
        wins, hurts, deltas = 0, 0, []
        for ds, item in loaded.items():
            s = item['summary']
            f = s['floor']
            d = s['runs'][f'{src}__transclip_online']['acc'] - s['runs'][f'{src}__transclip_iso']['acc']
            deltas.append(f"{ds}:{d:+.2f}")
            if d > f:
                wins += 1
            elif d < -f:
                hurts += 1
        rows.append(dict(
            Hypothesis=f'H3 (diag vs iso Σ, {src})',
            Rule='transclip_online - transclip_iso > floor on >=2/5',
            Above_Floor=f'{wins} of {len(loaded)}',
            Below_Neg_Floor=f'{hurts} of {len(loaded)}',
            Datasets_Above=', '.join(deltas),
            Verdict='PASS' if wins >= 2 else 'FAIL',
        ))
    return pd.DataFrame(rows)


def per_domain_deltas(loaded, ds, source):
    """Per-domain accuracy delta (method - Ramen) for one dataset and feature source."""
    z = np.load(loaded[ds]['preds_path'], allow_pickle=True)
    labels = z['label']
    domains = z['domain']
    ramen = z['ramen_pred']
    rows = []
    for d in sorted(np.unique(domains)):
        mask = domains == d
        rm_acc = 100.0 * (ramen[mask] == labels[mask]).mean()
        row = {'Domain': str(d), 'N': int(mask.sum()), 'Ramen': round(rm_acc, 2)}
        for m in METHOD_ORDER:
            p = z[f'{source}__{m}']
            acc = 100.0 * (p[mask] == labels[mask]).mean()
            row[m] = round(acc - rm_acc, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def mechanism_table(loaded):
    """Mechanism diagnostics logged by adapters (cache fills, BCA update rates, TransCLIP var ratios)."""
    rows = []
    for ds, item in loaded.items():
        s = item['summary']
        for src in SOURCES:
            r_tda = s['runs'][f'{src}__tda']['stats']
            r_dmn = s['runs'][f'{src}__dmn_zs']['stats']
            r_tc = s['runs'][f'{src}__transclip_online']['stats']
            r_bca = s['runs'][f'{src}__bca_full']['stats']
            rows.append(dict(
                Dataset=DATASETS[ds]['label'],
                Source=src,
                TDA_pos_fill=f"{r_tda['pos_filled']:,}/{r_tda['pos_capacity']:,}",
                TDA_neg_fill=f"{r_tda['neg_filled']:,}/{r_tda['neg_capacity']:,}",
                DMN_fill=f"{r_dmn['filled']:,}/{r_dmn['capacity']:,}",
                TransCLIP_var_max_min=f"{r_tc['median_var_ratio']:.1f}x",
                BCA_update_rate=f"{r_bca['update_rate']:.1%}",
                BCA_V_diag=f"{r_bca['v_diag_mean']:.3f}",
            ))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    loaded = load_all()
    print('=== OVERVIEW ===')
    print(dataset_overview(loaded).to_string(index=False))
    print('\n=== STANDALONE (NoAdapt features) vs RAMEN ===')
    print(summary_table(loaded, 'NoAdapt').to_string(index=False))
    print('\n=== STACKED (Ramen features) vs RAMEN ===')
    print(summary_table(loaded, 'Ramen').to_string(index=False))
    print('\n=== VERDICTS ===')
    print(verdict_table(loaded).to_string(index=False))
