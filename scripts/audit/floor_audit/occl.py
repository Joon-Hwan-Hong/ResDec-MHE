import json, pathlib, numpy as np
from scipy.stats import spearmanr
ROOT = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model')
for name in ['structural_floor','structural_floor_loco','structural_floor_residual_per_subject']:
    p=ROOT/name/'structural_floor.json'
    d=json.load(open(p)); cts=d['cell_types']
    print('=====',name)
    for t in ['base','residual','composite']:
        o=np.array(d['observed']['per_ct_importance'][t])
        line=f"  {t:<10} obs_top={cts[int(np.argmax(o))]:<34}"
        for sh in ['gene_axis','marginal_matched']:
            f=np.array(d['structural_floor'][sh]['per_ct_importance'][t])
            line+=f" | {sh} rho={spearmanr(o,f).statistic:+.4f} top={cts[int(np.argmax(f))]:<34}"
        print(line)
    # random model control
    if 'random_model_control' in d:
        for t in ['base','residual','composite']:
            o=np.array(d['observed']['per_ct_importance'][t])
            r=np.array(d['random_model_control']['per_ct_importance'][t])
            print(f"  {t:<10} random-model-control rho={spearmanr(o,r).statistic:+.4f} top={cts[int(np.argmax(r))]}")
    # label perm null significant counts
    if 'label_permutation_null' in d:
        for t,v in d['label_permutation_null']['loco'].items():
            p_=np.array(v['p']); print(f"  LOCO label-perm null [{t}]: n_perm={v['n_perm']}  p<0.05: {int((p_<0.05).sum())}/{len(p_)}  min p={p_.min():.5f}")
