import json, pathlib, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0,'/host/milan/tank/Joon/proj_ml_snrna')
from src.analysis.whole_model.method_registry import score_captum, score_attention, score_wasserstein
SF = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/replication/seaad/whole_model/structural_floor')
IN = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/replication/seaad/interpretability')
load=lambda p: json.load(open(p))
REG=['DFC','MTG','MEC','AnG','FI','HIP','ITG','LEC','STG','V1C']
SH=['gene_axis','marginal_matched']
rows=[]
for reg in REG:
    d=load(SF/reg/'structural_floor.json')
    cts=d['cell_types']
    for t in ['base','residual','composite']:
        o=np.array(d['observed']['per_ct_importance'][t])
        r=dict(family='occlusion',method='occlusion',region=reg,target=t,n=len(cts),top_obs=cts[int(np.argmax(o))])
        for sh in SH:
            f=np.array(d['structural_floor'][sh]['per_ct_importance'][t])
            r[sh+'_top']=cts[int(np.argmax(f))]; r[sh+'_rho']=float(spearmanr(o,f).statistic)
        rows.append(r)
    # gradient trio
    for mname,sub,fn in [('IG','captum_ig','composite_attribution_summary.json'),
                         ('GradientSHAP','captum_robustness','gradientshap_attribution_summary.json'),
                         ('SmoothGrad','captum_robustness','smoothgrad_attribution_summary.json')]:
        try:
            obs=score_captum(load(IN/reg/sub/fn))
            fl={sh:score_captum(load(IN/reg/f'{sub}_shuffle_{sh}'/fn)) for sh in SH}
        except FileNotFoundError as e:
            print('MISSING',reg,mname,e); continue
        ks=sorted(set(obs)&set(fl['gene_axis'])&set(fl['marginal_matched']))
        ov=np.array([obs[k] for k in ks])
        r=dict(family='gradient',method=mname,region=reg,target='composite',n=len(ks),top_obs=ks[int(np.argmax(ov))])
        for sh in SH:
            fv=np.array([fl[sh][k] for k in ks]); r[sh+'_top']=ks[int(np.argmax(fv))]; r[sh+'_rho']=float(spearmanr(ov,fv).statistic)
        rows.append(r)
    for mname,ro in [('AttnLRP','attnlrp'),('GMAR','gmar'),('GAF AF','gaf_af'),('GAF AGF','gaf_agf'),('GAF GF','gaf_gf')]:
        obs=score_attention(load(IN/reg/'attention_attribution/attention_attribution_summary.json'),ro)
        fl={sh:score_attention(load(IN/reg/f'attention_attribution_shuffle_{sh}/attention_attribution_summary.json'),ro) for sh in SH}
        ks=sorted(set(obs)&set(fl['gene_axis'])&set(fl['marginal_matched']))
        ov=np.array([obs[k] for k in ks])
        r=dict(family='attention',method=mname,region=reg,target='composite',n=len(ks),top_obs=ks[int(np.argmax(ov))])
        for sh in SH:
            fv=np.array([fl[sh][k] for k in ks]); r[sh+'_top']=ks[int(np.argmax(fv))]; r[sh+'_rho']=float(spearmanr(ov,fv).statistic)
        rows.append(r)

def tally(sel,label):
    s=[r for r in rows if sel(r)]
    mm=sum(r['marginal_matched_top']==r['top_obs'] for r in s)
    ga=sum(r['gene_axis_top']==r['top_obs'] for r in s)
    both=sum((r['marginal_matched_top']==r['top_obs']) and (r['gene_axis_top']==r['top_obs']) for r in s)
    rg=[r['gene_axis_rho'] for r in s]; rm=[r['marginal_matched_rho'] for r in s]
    print(f"{label:<52} n={len(s):>3}  marginal_matched argmax {mm}/{len(s)}  gene_axis argmax {ga}/{len(s)}  both {both}/{len(s)}   rho_ga [{min(rg):+.3f},{max(rg):+.3f}] rho_mm [{min(rm):+.3f},{max(rm):+.3f}]")

tally(lambda r: True, 'ALL SEA-AD (occl 3 targets + grad 3 + attn 5) x 10 reg')
tally(lambda r: not(r['family']=='occlusion' and r['target']=='composite'), 'ALL minus occlusion-composite (base+residual only)')
tally(lambda r: r['family']=='occlusion', 'occlusion only (3 targets x 10 regions)')
tally(lambda r: r['family']=='occlusion' and r['target']=='base', 'occlusion base only')
tally(lambda r: r['family']=='occlusion' and r['target']=='residual', 'occlusion residual only')
tally(lambda r: r['family']=='gradient', 'gradient trio (3 x 10)')
tally(lambda r: r['family']=='attention', 'attention family (5 x 10)')
# The tallies above were printed and thrown away, so a claim about them had no key to cite and
# the rows themselves sat in a gitignored scratchpad. Both are written to outputs/ now.
def _tally(sel):
    s = [r for r in rows if sel(r)]
    return {"n": len(s),
            "marginal_matched_argmax": sum(r['marginal_matched_top'] == r['top_obs'] for r in s),
            "gene_axis_argmax": sum(r['gene_axis_top'] == r['top_obs'] for r in s),
            "both_argmax": sum((r['marginal_matched_top'] == r['top_obs'])
                               and (r['gene_axis_top'] == r['top_obs']) for r in s),
            "gene_axis_rho_min": min(r['gene_axis_rho'] for r in s),
            "gene_axis_rho_max": max(r['gene_axis_rho'] for r in s),
            "marginal_matched_rho_min": min(r['marginal_matched_rho'] for r in s),
            "marginal_matched_rho_max": max(r['marginal_matched_rho'] for r in s)}

OUT = pathlib.Path('/host/milan/tank/Joon/proj_ml_snrna/outputs/replication/seaad/whole_model/'
                   'floor_audit_by_method.json')
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "_what": "argmax recovery and rank correlation of each method's per-cell-type ordering "
             "against its own structural floor, per SEA-AD region",
    "n_regions": len(REG),
    "families": {
        "all": _tally(lambda r: True),
        "attribution": _tally(lambda r: r['family'] in ('gradient', 'attention')),
        "gradient": _tally(lambda r: r['family'] == 'gradient'),
        "attention": _tally(lambda r: r['family'] == 'attention'),
        "occlusion": _tally(lambda r: r['family'] == 'occlusion'),
    },
    "rows": rows,
}, indent=1) + "\n")
print(f"\nwrote {OUT}")
print()
print('NON-reproduced by marginal_matched:')
for r in rows:
    if r['marginal_matched_top']!=r['top_obs']:
        print(f"  {r['region']:<4} {r['method']:<12} {r['target']:<10} obs={r['top_obs']:<34} floor={r['marginal_matched_top']:<34} rho={r['marginal_matched_rho']:+.4f}")
