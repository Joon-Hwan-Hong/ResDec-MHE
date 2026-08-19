import json, pathlib
import numpy as np
from scipy.stats import spearmanr
ROOT = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model')
FIG = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/figures/consensus_heatmap/consensus_heatmap_data.json')
load = lambda p: json.load(open(p))
import sys; sys.path.insert(0,'/host/milan/tank/Joon/proj_ml_snrna')
from src.analysis.whole_model.method_registry import score_captum, score_cmi
m_ranked = lambda p: score_captum(load(p))
m_attn = lambda p, ro: {r['cell_type']: float(r['mean_importance']) for r in load(p)[ro]['rank_by_mean_importance']}
m_wass = lambda p: {r['cell_type']: float(r['wasserstein_per_gene_mean']) for r in load(p)['per_cell_type']}

G = ROOT/'gradient_trio/rosmap'; A = ROOT/'attention_family/rosmap'; C = ROOT/'consensus_refresh/rosmap'
L = load(ROOT/'structural_floor_loco/structural_floor.json'); cts_l = L['cell_types']
CMI = load(C/'conditional_mi_per_celltype_raw_max.json')

M = {}
M['IG'] = dict(obs=m_ranked(G/'captum_ig/composite_attribution_summary.json'),
  gene_axis=m_ranked(G/'captum_ig_shuffle_gene_axis/composite_attribution_summary.json'),
  marginal_matched=m_ranked(G/'captum_ig_shuffle_marginal_matched/composite_attribution_summary.json'))
for n,f in [('GradientSHAP','gradientshap'),('SmoothGrad','smoothgrad')]:
    M[n]=dict(obs=m_ranked(G/f'captum_robustness/{f}_attribution_summary.json'),
      gene_axis=m_ranked(G/f'captum_robustness_shuffle_gene_axis/{f}_attribution_summary.json'),
      marginal_matched=m_ranked(G/f'captum_robustness_shuffle_marginal_matched/{f}_attribution_summary.json'))
for n,ro in [('AttnLRP','attnlrp'),('GMAR','gmar'),('GAF AF','gaf_af'),('GAF AGF','gaf_agf'),('GAF GF','gaf_gf')]:
    M[n]=dict(obs=m_attn(A/'attention_attribution/attention_attribution_summary.json',ro),
      gene_axis=m_attn(A/'attention_attribution_shuffle_gene_axis/attention_attribution_summary.json',ro),
      marginal_matched=m_attn(A/'attention_attribution_shuffle_marginal_matched/attention_attribution_summary.json',ro))
M['Wasserstein']=dict(obs=m_wass(C/'distributional_resilience/wasserstein_per_celltype_pseudobulk.json'),
  gene_axis=m_wass(C/'distributional_resilience_shuffle_gene_axis/wasserstein_per_celltype_pseudobulk.json'),
  marginal_matched=m_wass(C/'distributional_resilience_shuffle_marginal_matched/wasserstein_per_celltype_pseudobulk.json'))
M['CMI']=dict(obs=score_cmi(CMI), gene_axis=None, marginal_matched=None)
M['LOCO']=dict(obs=dict(zip(cts_l, L['label_permutation_null']['loco']['residual']['score_obs'])),
  gene_axis=dict(zip(cts_l, L['floor_loco_per_ct']['gene_axis']['residual'])),
  marginal_matched=dict(zip(cts_l, L['floor_loco_per_ct']['marginal_matched']['residual'])))

H = load(FIG); ranks = H['ranks']; roster = H['full_roster_cts']
print('=== CROSS-CHECK: my observed vector vs the published consensus_heatmap_data.json ranks')
for name in ['IG','GradientSHAP','SmoothGrad','AttnLRP','GMAR','GAF AF','GAF AGF','GAF GF','Wasserstein','CMI','LOCO']:
    o = M[name]['obs']
    ks = [c for c in roster if c in o]
    mine = {c: r+1 for r,c in enumerate(sorted(ks, key=lambda c:-o[c]))}
    pub = {c: ranks[c][name] for c in ks}
    agree = sum(mine[c]==pub[c] for c in ks)
    rho = spearmanr([mine[c] for c in ks],[pub[c] for c in ks]).statistic
    print(f'  {name:<13} exact-rank agreement {agree}/{len(ks)}  spearman(mine,published)={rho:.4f}')

print()
print('=== PER-METHOD OBSERVED vs FLOOR (ROSMAP, n_ct=31, 516 donors)')
rows=[]
for name in ['IG','GradientSHAP','SmoothGrad','AttnLRP','GMAR','GAF AF','GAF AGF','GAF GF','Wasserstein','LOCO','CMI']:
    m=M[name]
    if m['gene_axis'] is None:
        rows.append(dict(method=name, floor='NONE ON DISK')); continue
    ks=sorted(set(m['obs'])&set(m['gene_axis'])&set(m['marginal_matched']))
    o=np.array([m['obs'][k] for k in ks]); top=ks[int(np.argmax(o))]
    top5o=set(sorted(ks,key=lambda c:-m['obs'][c])[:5])
    r=dict(method=name,n=len(ks),top_obs=top)
    for sh in ['gene_axis','marginal_matched']:
        f=np.array([m[sh][k] for k in ks])
        r[sh+'_top']=ks[int(np.argmax(f))]
        r[sh+'_rho']=float(spearmanr(o,f).statistic)
        top5f=set(sorted(ks,key=lambda c:-m[sh][c])[:5])
        r[sh+'_top5_overlap']=len(top5o&top5f)
    rows.append(r)
for r in rows:
    if 'n' not in r: print(f"  {r['method']:<13} NO STRUCTURAL FLOOR ARTIFACT ON DISK"); continue
    print(f"  {r['method']:<13} top_obs={r['top_obs']:<33}")
    for sh in ['gene_axis','marginal_matched']:
        ok = 'REPRODUCED' if r[sh+'_top']==r['top_obs'] else 'NOT reproduced'
        print(f"      {sh:<17} rho={r[sh+'_rho']:+.4f}  floor_top={r[sh+'_top']:<33} top1 {ok}  top5 overlap {r[sh+'_top5_overlap']}/5")

print()
ga=[r['gene_axis_rho'] for r in rows if 'n' in r]; mm=[r['marginal_matched_rho'] for r in rows if 'n' in r]
print(f'gene_axis rho over 10 floored methods: min {min(ga):+.4f} max {max(ga):+.4f}')
print(f'marginal_matched rho over 10 floored methods: min {min(mm):+.4f} max {max(mm):+.4f}')
sub=[r for r in rows if r['method'] in ['IG','GradientSHAP','SmoothGrad','AttnLRP','GMAR','GAF AF','GAF AGF','GAF GF']]
print(f"gene_axis rho over the 8 gradient+attention methods only: min {min(r['gene_axis_rho'] for r in sub):+.4f} max {max(r['gene_axis_rho'] for r in sub):+.4f}")

print()
print('=== MEAN-RANK CONSENSUS, observed vs floor')
for pool,label in [(['IG','GradientSHAP','SmoothGrad','AttnLRP','GMAR','GAF AF','GAF AGF','GAF GF'],'8 model-based'),
                   (['IG','GradientSHAP','SmoothGrad','AttnLRP','GMAR','GAF AF','GAF AGF','GAF GF','Wasserstein','LOCO'],'10 floored')]:
    ks=sorted(set.intersection(*[set(M[p]['obs']) for p in pool]))
    def meanrank(which):
        R=np.zeros(len(ks))
        for p in pool:
            v=np.array([M[p][which][k] for k in ks])
            order=np.argsort(np.argsort(-v))+1
            R+=order
        return R/len(pool)
    ro=meanrank('obs')
    print(f'  [{label}] observed consensus top5:', [ks[i] for i in np.argsort(ro)[:5]])
    for sh in ['gene_axis','marginal_matched']:
        rf=meanrank(sh)
        print(f'    {sh:<17} floor consensus top5:', [ks[i] for i in np.argsort(rf)[:5]], f' spearman(obs,floor)={spearmanr(ro,rf).statistic:+.4f}')

print()
print('=== DEPLOYED top5_counts CONSENSUS over the 10 RANK_CONSENSUS methods, observed vs floor')
POOL=['IG','GradientSHAP','SmoothGrad','AttnLRP','GMAR','GAF AF','GAF AGF','GAF GF','Wasserstein','LOCO']
ks=sorted(set.intersection(*[set(M[p]['obs']) for p in POOL]))
def counts(which):
    from collections import Counter
    c=Counter()
    for p in POOL:
        v=M[p][which]
        for ct in sorted(ks,key=lambda k:-v[k])[:5]: c[ct]+=1
    return c
co=counts('obs')
print('  observed top5_counts leaders:', co.most_common(6))
pubc = H.get('top5_counts')
if pubc: print('  published top5_counts leaders:', sorted(pubc.items(), key=lambda kv:-kv[1])[:6])
for sh in ['gene_axis','marginal_matched']:
    cf=counts(sh)
    vo=np.array([co.get(k,0) for k in ks]); vf=np.array([cf.get(k,0) for k in ks])
    top_o=[k for k in ks if co.get(k,0)==max(vo)]; top_f=[k for k in ks if cf.get(k,0)==max(vf)]
    print(f'  {sh:<17} floor leaders {sorted(cf.most_common(6))} | argmax_obs={sorted(top_o)} argmax_floor={sorted(top_f)} same={sorted(top_o)==sorted(top_f)} spearman={spearmanr(vo,vf).statistic:+.4f} top5overlap={len(set(sorted(ks,key=lambda k:-co.get(k,0))[:5])&set(sorted(ks,key=lambda k:-cf.get(k,0))[:5]))}/5')
