import json, pathlib
import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model')
load = lambda p: json.load(open(p))

def m_ranked(p):
    d = load(p)
    return {r['cell_type']: float(r['total_abs_attribution']) for r in d['cell_types_ranked_by_total_attribution']}

def m_attn(p, readout):
    d = load(p)
    return {r['cell_type']: float(r['mean_importance']) for r in d[readout]['rank_by_mean_importance']}

def m_wass(p):
    d = load(p)
    return {r['cell_type']: float(r['wasserstein_per_gene_mean']) for r in d['per_cell_type']}

methods = {}

G = ROOT/'gradient_trio/rosmap'
methods['IG'] = dict(
    obs=m_ranked(G/'captum_ig/composite_attribution_summary.json'),
    gene_axis=m_ranked(G/'captum_ig_shuffle_gene_axis/composite_attribution_summary.json'),
    marginal_matched=m_ranked(G/'captum_ig_shuffle_marginal_matched/composite_attribution_summary.json'),
    src=str(G/'captum_ig*/composite_attribution_summary.json'), key='cell_types_ranked_by_total_attribution')
for name, fn in [('GradientSHAP','gradientshap'), ('SmoothGrad','smoothgrad')]:
    methods[name] = dict(
        obs=m_ranked(G/f'captum_robustness/{fn}_attribution_summary.json'),
        gene_axis=m_ranked(G/f'captum_robustness_shuffle_gene_axis/{fn}_attribution_summary.json'),
        marginal_matched=m_ranked(G/f'captum_robustness_shuffle_marginal_matched/{fn}_attribution_summary.json'),
        src=str(G/f'captum_robustness*/{fn}_attribution_summary.json'), key='cell_types_ranked_by_total_attribution')

A = ROOT/'attention_family/rosmap'
for name, ro in [('AttnLRP','attnlrp'),('GMAR','gmar'),('GAF AF','gaf_af'),('GAF AGF','gaf_agf'),('GAF GF','gaf_gf')]:
    methods[name] = dict(
        obs=m_attn(A/'attention_attribution/attention_attribution_summary.json', ro),
        gene_axis=m_attn(A/'attention_attribution_shuffle_gene_axis/attention_attribution_summary.json', ro),
        marginal_matched=m_attn(A/'attention_attribution_shuffle_marginal_matched/attention_attribution_summary.json', ro),
        src=str(A/'attention_attribution*/attention_attribution_summary.json'), key=f'{ro}.rank_by_mean_importance.mean_importance')

C = ROOT/'consensus_refresh/rosmap'
methods['Wasserstein'] = dict(
    obs=m_wass(C/'distributional_resilience/wasserstein_per_celltype_pseudobulk.json'),
    gene_axis=m_wass(C/'distributional_resilience_shuffle_gene_axis/wasserstein_per_celltype_pseudobulk.json'),
    marginal_matched=m_wass(C/'distributional_resilience_shuffle_marginal_matched/wasserstein_per_celltype_pseudobulk.json'),
    src=str(C/'distributional_resilience*/wasserstein_per_celltype_pseudobulk.json'), key='per_cell_type.wasserstein_per_gene_mean')

# LOCO
L = load(ROOT/'structural_floor_loco/structural_floor.json')
cts = L['cell_types']
loco_obs = {}
for t in ['residual','base','true_composite']:
    loco_obs[t] = dict(zip(cts, L['label_permutation_null']['loco'][t]['score_obs']))
for t in ['residual']:
    methods['LOCO'] = dict(
        obs=loco_obs[t],
        gene_axis=dict(zip(cts, L['floor_loco_per_ct']['gene_axis'][t])),
        marginal_matched=dict(zip(cts, L['floor_loco_per_ct']['marginal_matched'][t])),
        src=str(ROOT/'structural_floor_loco/structural_floor.json'),
        key=f'label_permutation_null.loco.{t}.score_obs vs floor_loco_per_ct.<shuffle>.{t}')

# CMI: check for a floor
cmi_floor_dirs = list(C.glob('*conditional_mi*shuffle*')) + list(ROOT.glob('**/conditional_mi*shuffle*'))
print('CMI floor artifacts found:', cmi_floor_dirs)

rows = []
for name, m in methods.items():
    keys = sorted(set(m['obs']) & set(m['gene_axis']) & set(m['marginal_matched']))
    o = np.array([m['obs'][k] for k in keys])
    top_o = keys[int(np.argmax(o))]
    line = {'method': name, 'n_ct': len(keys), 'top_observed': top_o, 'src': m['src'], 'key': m['key']}
    for sh in ['gene_axis','marginal_matched']:
        f = np.array([m[sh][k] for k in keys])
        rho = spearmanr(o, f).statistic
        line[f'{sh}_top'] = keys[int(np.argmax(f))]
        line[f'{sh}_rho'] = rho
    rows.append(line)

print()
hdr = f"{'method':<13} {'n':>3} {'top_observed':<32} {'gene_axis_top':<32} {'rho_ga':>8} {'marg_matched_top':<32} {'rho_mm':>8}"
print(hdr); print('-'*len(hdr))
for r in rows:
    print(f"{r['method']:<13} {r['n_ct']:>3} {r['top_observed']:<32} {r['gene_axis_top']:<32} {r['gene_axis_rho']:>8.4f} {r['marginal_matched_top']:<32} {r['marginal_matched_rho']:>8.4f}")

print()
for r in rows:
    ga = r['gene_axis_top']==r['top_observed']; mm = r['marginal_matched_top']==r['top_observed']
    print(f"{r['method']:<13} top reproduced: gene_axis={ga}  marginal_matched={mm}  either={ga or mm}")
rhos = [r[f'{s}_rho'] for r in rows for s in ['gene_axis','marginal_matched']]
print(f"\nSpearman range over all {len(rhos)} (method x shuffle): min {min(rhos):.4f} max {max(rhos):.4f}")
json.dump(rows, open('/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/floor_audit/rows.json','w'), indent=1)
