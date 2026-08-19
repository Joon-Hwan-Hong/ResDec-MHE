import json, pathlib, numpy as np
ROOT = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model')
for fn in ['gradient_trio_transport/gradient_trio_transport.json','attention_family_transport/attention_family_transport.json']:
    d=json.load(open(ROOT/fn)); print('=====',fn)
    print(f"{'method':<10} {'region':<5} {'obs_rho':>8} {'p_bh':>9} {'floor_ga':>9} {'ID_ga':>8} {'floor_mm':>9} {'ID_mm':>8}")
    for m,mv in d['results'].items():
        for reg,rv in mv['rosmap_vs_region'].items():
            o=rv['observed']; f=rv['floor']
            print(f"{m:<10} {reg:<5} {o['spearman']:>+8.4f} {o.get('p_bh',float('nan')):>9.4f} "
                  f"{f['gene_axis']['floor_concordance']['spearman']:>+9.4f} {f['gene_axis']['input_driven_concordance']:>+8.4f} "
                  f"{f['marginal_matched']['floor_concordance']['spearman']:>+9.4f} {f['marginal_matched']['input_driven_concordance']:>+8.4f}")
    ids_ga=[rv['floor']['gene_axis']['input_driven_concordance'] for mv in d['results'].values() for rv in mv['rosmap_vs_region'].values()]
    ids_mm=[rv['floor']['marginal_matched']['input_driven_concordance'] for mv in d['results'].values() for rv in mv['rosmap_vs_region'].values()]
    print(f'  input_driven gene_axis: n={len(ids_ga)} mean {np.mean(ids_ga):+.4f} min {min(ids_ga):+.4f} max {max(ids_ga):+.4f}  n_positive {sum(x>0 for x in ids_ga)}')
    print(f'  input_driven marg_matched: n={len(ids_mm)} mean {np.mean(ids_mm):+.4f} min {min(ids_mm):+.4f} max {max(ids_mm):+.4f}  n_positive {sum(x>0 for x in ids_mm)}')
