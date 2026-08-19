import json, pathlib, numpy as np
from scipy.stats import spearmanr
R = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model/counterfactuals')
def vec(p):
    d=json.load(open(p)); cts=d['cell_types']
    M=np.array([r['per_ct_abs_delta'] for r in d['results']], dtype=float)
    return cts, M.mean(axis=0), d
cts,o,d0=vec(R/'rosmap/counterfactuals_fold0.json')
print('observed CF per-CT top5:', [cts[i] for i in np.argsort(-o)[:5]], ' n_subjects=', len(d0['results']))
for sh in ['gene_axis','marginal_matched']:
    c2,f,dd=vec(R/f'rosmap_shuffle_{sh}/counterfactuals_fold0.json')
    assert c2==cts
    print(f'  {sh:<17} rho={spearmanr(o,f).statistic:+.4f} floor top5:', [cts[i] for i in np.argsort(-f)[:5]])
