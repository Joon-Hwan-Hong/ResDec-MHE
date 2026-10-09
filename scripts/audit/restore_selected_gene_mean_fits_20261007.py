"""Restore TWO approved original OLS/HC3 fits, exporting complete coefficients.

Same original four columns/finite filter/design guard. No new gene pair, q-value
family, subgroup, covariate, test or inference method. No canonical writes.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import statsmodels
import statsmodels.api as sm

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.analysis.cohort_inference._design import is_ill_conditioned
from src.analysis.cohort_inference import interaction_term_de as reference

OUT=ROOT/'.scratchpad/figure1_refinement_20261007/portfolio_prototypes/gene_mean_restoration'
BASE=ROOT/'.scratchpad/framework_reframing_20261006/implementation/f23'
PAIRS=[('MGE interneuron','SHISA6'),('CGE interneuron','GRM8')]
QUANTILES=[.25,.50,.75]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    obs=json.loads((BASE/'gene_observations.private.json').read_text())
    original=json.loads((BASE/'display_data.json').read_text())
    protected=[ROOT/'docs/manuscript'/n for n in ['manuscript.docx','supplementary_tables.xlsx','references.ris','figure1_framework_20261006.pptx']]
    before={str(p):sha(p) for p in protected}
    inputs=[BASE/'gene_observations.private.json',BASE/'display_data.json',Path(reference.__file__),
            ROOT/'src/analysis/cohort_inference/_design.py',
            ROOT/'outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference/interaction_term_de/per_ct_gene.csv',
            ROOT/'outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference/interaction_term_de/provenance.json']
    pins={str(p):sha(p) for p in inputs};records=[];checks=[]
    for ct,gene in PAIRS:
        rows=[r for r in obs if (r['cell_type'],r['gene'])==(ct,gene)];assert len(rows)==516
        # Original raw input values and original cohort order; no mask/zero drop.
        cogn=np.array([r['cognition'] for r in rows],float);path=np.array([r['pathology'] for r in rows],float);expr=np.array([r['expression'] for r in rows],float)
        valid=np.isfinite(cogn)&np.isfinite(path)&np.isfinite(expr);n=int(valid.sum());assert n==516 and n>=5
        cy,pa,ex=cogn[valid],path[valid],expr[valid]
        X=np.column_stack([np.ones(n),pa,ex,pa*ex])
        if is_ill_conditioned(X):raise RuntimeError('Original design guard rejected selected pair; no adjustment allowed')
        res=sm.OLS(cy,X).fit(cov_type='HC3')
        old=next(r['original_row'] for r in original['gene_interaction_scaled'] if (r['cell_type'],r['gene'])==(ct,gene))
        ci=np.asarray(res.conf_int(alpha=.05))
        recovered={'beta_interaction':float(res.params[3]),'se_interaction':float(res.bse[3]),
                   'beta_interaction_ci_lo_95':float(ci[3,0]),'beta_interaction_ci_hi_95':float(ci[3,1]),
                   't_stat':float(res.tvalues[3]),'p':float(res.pvalues[3])}
        exact={k:v==float(old[k]) for k,v in recovered.items()}
        checks.append({'cell_type':ct,'gene':gene,'n_used':n,'stored_fields':old,'recovered_fields':recovered,
                       'bit_exact_roundtrip_float_equality':exact,'maximum_absolute_difference':max(abs(v-float(old[k])) for k,v in recovered.items())})
        if not all(exact.values()):
            (OUT/'restoration_refused.json').write_text(json.dumps(checks,indent=2)+'\n')
            raise RuntimeError('Original interaction fields differ; stop before curve creation, report rather than widen tolerance')
        levels=np.quantile(ex,QUANTILES,method='linear')
        pgrid=np.unique(pa)
        curves=[]
        for q,e in zip(QUANTILES,levels):
            newX=np.column_stack([np.ones(len(pgrid)),pgrid,np.full(len(pgrid),e),pgrid*e])
            fitted=res.predict(newX)
            curves.append({'quantile':q,'gene_expression':float(e),'observed_pathology_grid':pgrid.tolist(),
                           'model_estimated_cognition':fitted.tolist(),'clinical_pathology_slope':float(res.params[1]+res.params[3]*e)})
        records.append({'cell_type':ct,'gene':gene,'donor_order':[r['donor'] for r in rows],
                        'n_used':n,'design_columns':['intercept','global_pathology','mean_log_normalized_expression','pathology_times_expression'],
                        'finite_filter':valid.tolist(),'params':res.params.tolist(),'covariance_HC3':res.cov_params().tolist(),
                        'all_standard_errors':res.bse.tolist(),'cov_type':res.cov_type,'use_t':bool(res.use_t),
                        'quantile_method':'numpy.quantile method=linear; all516 original inputs including recordedzeros',
                        'quantile_levels':levels.tolist(),'curves':curves,'new_curve_bands':False,'original_interaction_row':old})
    after={str(p):sha(p) for p in protected};assert before==after
    assert pins=={str(p):sha(p) for p in inputs}
    report={'status':'PASS','execution_approved_by_root':True,'restored_original_fit_count':2,'new_scientific_pairs':0,
            'new_subgroup_fits':0,'new_covariates':0,'new_q_values':0,'new_curve_interval_procedure':False,
            'method':'Exact original rawOLS four-column design and fit(cov_type=HC3), existing finite/design guards unchanged',
            'statsmodels_version':statsmodels.__version__,'predeclared_pairs':PAIRS,'predeclared_expression_quantiles':QUANTILES,
            'interaction_checks':checks,'fits':records,'source_pins':pins,'protected_before':before,'protected_after':after,
            'protected_unchanged':True,'script_sha256':sha(__file__)}
    (OUT/'restored_mean_fits.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'PASS','fits':2,'fields_exact':all(all(c['bit_exact_roundtrip_float_equality'].values()) for c in checks),'max_difference':max(c['maximum_absolute_difference'] for c in checks),'protected_unchanged':True}))


if __name__=='__main__':main()
