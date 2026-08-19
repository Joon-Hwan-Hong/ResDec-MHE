import json, pathlib
import numpy as np
from scipy.stats import spearmanr
ROOT = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model')
H = json.load(open('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/figures/consensus_heatmap/consensus_heatmap_data.json'))
ranks = H['ranks']
cts_h = list(ranks.keys())
loco_rank = {c: ranks[c]['LOCO'] for c in cts_h}
print('heatmap LOCO rank-1 CT:', [c for c in cts_h if loco_rank[c]==1])
print('heatmap LOCO top5:', sorted(cts_h, key=lambda c: loco_rank[c])[:5])

L = json.load(open(ROOT/'structural_floor_loco/structural_floor.json'))
cts = L['cell_types']
for t in ['residual','base','true_composite']:
    s = np.array(L['label_permutation_null']['loco'][t]['score_obs'])
    order = [cts[i] for i in np.argsort(-s)]
    print(f'loco score_obs {t}: top5 =', order[:5])
for t in ['base','residual','composite']:
    s = np.array(L['observed']['per_ct_importance'][t])
    order = [cts[i] for i in np.argsort(-s)]
    print(f'occlusion observed {t}: top5 =', order[:5])
# wasserstein heatmap check
w_rank = {c: ranks[c]['Wasserstein'] for c in cts_h}
print('heatmap Wasserstein top5:', sorted(cts_h, key=lambda c: w_rank[c])[:5])
cmi_rank = {c: ranks[c]['CMI'] for c in cts_h}
print('heatmap CMI top5:', sorted(cts_h, key=lambda c: cmi_rank[c])[:5])
