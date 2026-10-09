"""Recover original observed 31-population correspondence arrays for plotting.

Invokes the original producer's donor/gene/adjustment/correlation functions.
No permutation, predictive model, PC, new statistical method or canonical write.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(name,'1')

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.connection.monocyte import peripheral_vs_central_myeloid as original

OUT=ROOT/'.scratchpad/figure1_refinement_20261007/portfolio_prototypes/rna_all_populations'
OLD=ROOT/'outputs/canonical/manuscript_figures/six_figure_display/rna_timing'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(2**20),b''):h.update(v)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[Path(original.__file__),original.MANIFEST,original.COVERAGE,original.MATRIX/'sample_qc.csv',
            original.MATRIX/'gene_tpm.parquet',original.MATRIX/'gene_id_to_symbol.csv',original.PSEUDOBULK,
            original.PANEL,original.OUT,ROOT/'data/metadata_ROSMAP/metadata.csv',
            ROOT/'scripts/connection/monocyte/run_resilience_arm.py',
            Path('/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical/ROSMAP_clinical.csv'),
            OLD/'rna_adjusted_observations.npz',OLD/'private_rna_roster.json']
    before={str(p):sha(p) for p in inputs}
    protected=[ROOT/'docs/manuscript'/n for n in ['manuscript.docx','supplementary_tables.xlsx','references.ris','figure1_framework_20261006.pptx']]
    pbefore={str(p):sha(p) for p in protected}
    arm_all,coverage=original.load_donors();arm=arm_all[arm_all['batch']=='B_hiseq_76bp'].copy()
    print('Read original136-donor TPM and pooled brain inputs',flush=True)
    tpm=pd.read_parquet(original.MATRIX/'gene_tpm.parquet')
    with np.load(original.PSEUDOBULK,allow_pickle=True) as z:
        pb=z['pseudobulk'];pos={str(s):i for i,s in enumerate(z['subject_ids'])}
    panel=list(map(str,np.load(original.PANEL,allow_pickle=True)))
    cw=pd.read_csv(original.MATRIX/'gene_id_to_symbol.csv')
    id2sym=dict(zip(cw['gene_id'].astype(str),cw['gene_symbol'].astype(str)))
    ids,raw,mono,mono_cols,brain_cols,expressed,brain=original.build(arm,tpm,pb,pos,panel,id2sym)
    del pb,tpm,raw
    oldroster=json.loads((OLD/'private_rna_roster.json').read_text())
    assert ids==oldroster['donor_ids'] and arm['sample'].tolist()==oldroster['sample_ids']
    assert len(ids)==136 and len(mono_cols)==1714 and int(expressed.sum())==1633
    genes=[panel[j] for j,keep in zip(brain_cols,expressed) if keep]
    assert genes==oldroster['genes_in_source_order']
    md=original.load_metadata(ids).reindex(ids)
    sex=pd.to_numeric(md['msex'],errors='coerce').to_numpy(float)
    age=pd.to_numeric(md['age_death'],errors='coerce').to_numpy(float)
    Z=np.column_stack([sex,age,coverage.loc[ids,'mg_cells'].to_numpy(float),arm['num_processed'].to_numpy(float)])
    assert np.isfinite(Z).all() and np.array_equal(Z,np.asarray(oldroster['nuisance_values']))
    old=np.load(OLD/'rna_adjusted_observations.npz',allow_pickle=True)
    expected=json.loads(original.OUT.read_text())['arm_a_donor_identity']['specificity_gap_per_cell_type']
    shared=mono[:,mono_cols];checks=[];payload={};fidelity={}
    for label,mask in [('microglia_expressed_genes',expressed),('every_shared_gene',np.ones(len(brain_cols),bool))]:
        cols=np.asarray(brain_cols)[mask]
        M=original.residualize(shared[:,mask],Z)
        mats=[];names=[];means=[];same=[];other=[];gaps=[]
        for c in range(brain.shape[1]):
            T=brain[:,c,:][:,cols]
            if T.std()==0:continue
            C,st=original.match_statistics(M,original.residualize(T,Z))
            name=original.CELL_TYPE_ORDER[c]
            own=np.diag(C);off=(C.sum(1)-own)/(len(ids)-1);gap=own-off
            assert np.isfinite(C).all()
            check={'gene_set':label,'population':name,'reference_function_gap':float(st['gap']),
                   'donor_gap_mean':float(gap.mean()),'saved_gap':expected[label]['gap'][name],
                   'reference_round4_matches':round(st['gap'],4)==expected[label]['gap'][name],
                   'donor_mean_round4_matches':round(float(gap.mean()),4)==expected[label]['gap'][name]}
            checks.append(check);mats.append(C);names.append(name);means.append(st['gap']);same.append(own);other.append(off);gaps.append(gap)
            if c==original.MICROGLIA and label=='microglia_expressed_genes':
                fidelity={'matrix_exact_equal':bool(np.array_equal(C,old['monocyte_microglia'])),
                          'matrix_max_abs_difference':float(np.max(np.abs(C-old['monocyte_microglia']))),
                          'gap_vector_exact_equal':bool(np.array_equal(gap,old['monocyte_gap'])),
                          'gap_vector_max_abs_difference':float(np.max(np.abs(gap-old['monocyte_gap'])))}
        assert len(names)==31 and set(names)==set(expected[label]['gap'])
        suffix='1633' if label=='microglia_expressed_genes' else '1714'
        payload.update({f'matrices_{suffix}':np.stack(mats),f'same_{suffix}':np.stack(same,axis=1),
                        f'other_mean_{suffix}':np.stack(other,axis=1),f'gap_{suffix}':np.stack(gaps,axis=1),
                        f'mean_{suffix}':np.asarray(means)})
        assert names==list(original.CELL_TYPE_ORDER)
        print(label,'31 original means recovered',flush=True)
    assert len(checks)==62 and all(c['reference_round4_matches'] and c['donor_mean_round4_matches'] for c in checks)
    after={str(p):sha(p) for p in inputs};pafter={str(p):sha(p) for p in protected}
    assert before==after and pbefore==pafter
    np.savez_compressed(OUT/'rna_population_gaps.npz',donor_ids=np.asarray(ids),cell_types=np.asarray(names),**payload)
    report={'status':'PASS','scope':'Original observed specificity branch only; no null/test/PC/prediction branch',
            'functions_called':['load_donors','build','load_metadata','residualize','match_statistics'],
            'roster_exact_match':True,'gene_selection_exact_match':True,'nuisance_exact_match':True,
            'donor_order':'Original descending processed-read-depth after sample deduplication',
            'source_population_order':names,'n_donors':136,'n_populations':31,'gene_sets':[1633,1714],
            'observed_mean_checks':checks,'primary_microglial_cache_comparison':fidelity,
            'source_inputs':before,'source_inputs_unchanged':before==after,'protected_before':pbefore,
            'protected_after':pafter,'protected_unchanged':pbefore==pafter,
            'output_sha256':sha(OUT/'rna_population_gaps.npz'),'builder_sha256':sha(__file__)}
    (OUT/'source_fidelity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'PASS','means':len(checks),'cache_comparison':fidelity,'protected_unchanged':True}),flush=True)


if __name__=='__main__':main()
