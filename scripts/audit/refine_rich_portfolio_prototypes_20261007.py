"""Finite source-bound refinement after root reviewed the first prototypes."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.audit import build_rich_portfolio_prototypes_20261007 as B


def f2_fitted_association():
    d=B.js(B.F23/'display_data.json');obs=B.js(B.F23/'gene_observations.private.json')
    restoration=B.js(B.OUT/'gene_mean_restoration/restored_mean_fits.json')
    assert restoration['status']=='PASS' and restoration['restored_original_fit_count']==2
    assert all(all(r['bit_exact_roundtrip_float_equality'].values()) for r in restoration['interaction_checks'])
    fig=plt.figure(figsize=(7.25,8.95))
    B.head(fig,'A',.12,.14,'Population expression used in prediction')
    dep=d['population_expression_loss'];a=B.ax(fig,1.91,.64,1.40,2.10)
    names=[B.S.short(n).replace('SST/NPY/NOS1 population','Focal mapped group') for n in dep['cell_order']]
    for i,v in enumerate(dep['values']):
        a.scatter(v,np.full(len(v),i),s=10,c='#999',edgecolors='white',linewidth=.2);a.plot(dep['means'][i],i,'|',ms=7,c=B.S.C['ink'],mew=1.1)
    a.set_yticks(range(16),names);a.set_ylim(15.55,-.55);a.axvline(0,c='#aaa',lw=.6);a.set_xlabel('Accuracy loss (R²)');B.S.grid(a,'x')
    B.head(fig,'B',3.61,.14,'Gene–pathology interactions')
    rows=d['gene_interaction_scaled'];cts=list(dict.fromkeys(r['cell_type'] for r in rows));genes=['SHISA6','HES4','GRM8'];lookup={(r['cell_type'],r['gene']):r for r in rows}
    v=np.array([[lookup[(ct,g)]['scaled_beta'] for g in genes] for ct in cts]);limit=float(np.max(abs(v)))
    b=B.ax(fig,5.11,.64,1.57,2.10);im=b.imshow(v,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto',interpolation='none')
    b.set_yticks(range(7),['MGE','CGE','CT/6b','Deep IT','Upper IT','LAMP5-LHX6/\nChandelier','Deep NP']);b.set_xticks(range(3),genes,rotation=25,ha='right',fontstyle='italic')
    for i,ct in enumerate(cts):
        for j,g in enumerate(genes):
            ink='white' if abs(v[i,j])>.62*limit else B.S.C['ink'];b.text(j,i,'+' if v[i,j]>0 else '−',ha='center',va='center',color=ink,fontsize=9)
            b.plot(j+.28,i-.26,'o',ms=2.7,mfc=ink if lookup[(ct,g)]['q_storey']<.1 else 'none',mec=ink,mew=.6)
    B.text(fig,4.72,.40,'● q<0.10   ○ other q',fontsize=8.2)
    cb=fig.colorbar(im,cax=B.ax(fig,5.11,3.12,1.57,.10),orientation='horizontal');cb.set_ticks([-limit,0,limit]);cb.set_ticklabels([f'−{limit:.2f}','0',f'+{limit:.2f}']);cb.set_label('Slope change per expression SD',fontsize=8.2,labelpad=2)
    B.head(fig,'C',.12,3.83,'SHISA6/MGE fitted association')
    rr=[r for r in obs if (r['cell_type'],r['gene'])==('MGE interneuron','SHISA6')];assert len(rr)==516
    x=np.array([r['pathology'] for r in rr]);y=np.array([r['cognition'] for r in rr]);e=np.array([r['expression'] for r in rr]);present=np.array([r['present'] for r in rr],bool)
    c=B.ax(fig,.74,4.37,2.60,2.30);c.scatter(x,y,c='#aaaaaa',s=10,alpha=.44,linewidth=0)
    fit=next(r for r in restoration['fits'] if r['gene']=='SHISA6')
    curve_keys=[]
    for r,tone,ls in zip(fit['curves'],[.35,.65,.95],[':','--','-']):
        c.plot(r['observed_pathology_grid'],r['model_estimated_cognition'],color=B.seq()(tone),ls=ls,lw=1.5,label=f"{round(r['quantile']*100):d}th percentile")
        curve_keys.append({'quantile':r['quantile'],'linestyle':ls,'colour':list(B.seq()(tone))})
    c.set_xlabel('Global AD pathology');c.set_ylabel('Cognition');B.S.grid(c)
    c.legend(title='Gene expression',loc='upper right',fontsize=8.2,title_fontsize=8.2)
    B.text(fig,.75,7.17,'Points: observed cognition · n=516',fontsize=8.2)
    B.head(fig,'D',3.61,3.83,'Expression-dependent slope change')
    for k,r in enumerate(d['slope_contrasts']['records']):
        dd=B.ax(fig,4.39,4.39+1.82*k,2.40,.88);dd.fill_between(r['curve_expression'],r['pointwise_ci95_lower'],r['pointwise_ci95_upper'],color='#d8d8d8');dd.plot(r['curve_expression'],r['slope_change'],c=B.S.C['ink'],lw=1.2);dd.axhline(0,c='#aaa',lw=.6);dd.axvline(r['reference_median_expression'],c='#999',ls=':',lw=.65)
        dd.set_xlim(min(r['curve_expression'])-.04,max(r['curve_expression'])+.04);dd.set_xticks([0,.5,1,1.5,2,2.5] if k==0 else [0,.2,.4,.6,.8,1]);dd.set_ylabel('Slope change');dd.set_xlabel('Mean gene expression');dd.set_title(r['gene']+' · '+('MGE' if k==0 else 'CGE'),fontstyle='italic',fontsize=8.8,pad=6);B.S.grid(dd)
    B.head(fig,'E',.12,7.96,'HES4 expression–cognition association after pathology adjustment')
    ee=B.ax(fig,.95,8.37,5.90,.25)
    for i,r in enumerate(d['hes4_partial_association']['rows']):
        val=float(r['effect_size'])*float(r['effect_sign']);ee.plot([i,i],[0,val],c='#a85c1e',lw=1.0);ee.plot(i,val,'o',ms=3.7,c='#a85c1e',mfc='#a85c1e' if float(r['q_storey'])<.1 else 'white')
    ee.set_ylim(0,.36);ee.set_yticks([0,.3]);ee.set_ylabel('Score');ee.set_xticks(range(7),['MGE','CGE','CT/6b','Deep IT','Upper IT','LAMP5','Deep NP'])
    caption=('Figure 2 refined candidate | Cellular expression and gene relationships with cognition. A) Accuracy loss after removing pooled and regional population-average expression in sixteen groups; five grey points are technical runs on the same 516 donors, and black marks are means. Other input routes remain available. '
    'B) Original mean-model expression×pathology coefficients multiplied by each gene/population expression SD. Signs indicate direction; filled/open circles identify global Storey q<0.10/other q. '
    'C) Actual cognition/pathology observations for 516 donors, with regression-estimated cognition at the predeclared 25th, 50th and 75th percentiles of SHISA6/MGE expression. Ordered colours and line styles identify expression levels. Lines depict the fitted linear expression–pathology interaction model. Grey points include the one absent population input recorded as zero expression; quantiles retain all original inputs and zeros. '
    'D) SHISA6/MGE and GRM8/CGE slope changes relative to each gene’s fixed observed median expression, calculated as the original interaction coefficient times its expression offset. Shading transforms the original robust 95% coefficient interval pointwise. B/C/D show the same mean-model fits. '
    'E) Original signed mean residual-product association scores for HES4 after separate linear pathology adjustment. Filled/open points use the same q threshold; intervals are unavailable. The focal mapped group is SST/NPY/NOS1-enriched in the DLPFC input component. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; CGE/MGE, caudal/medial ganglionic eminence; OPC, oligodendrocyte precursor; LAMP5, LAMP5-LHX6/Chandelier group.')
    B.finish(fig,'figure2_fitted_association_candidate',caption,{'original_display':d,'SHISA6_MGE_observations':rr,'restored_mean_fits':restoration,'curve_keys':curve_keys,'displayed_full_association':'SHISA6/MGE only; GRM8/CGE original contrast remains displayed'},'One source-restored clinical association view with expression-quartile lines; exact interaction contrasts and distinctHES4 conditional associations remain.')


def f5_population_map():
    z=B.nz(B.OUT/'rna_all_populations/rna_population_gaps.npz');report=B.js(B.OUT/'rna_all_populations/source_fidelity.json')
    assert report['status']=='PASS' and report['output_sha256']==B.sha(B.OUT/'rna_all_populations/rna_population_gaps.npz')
    assert report['primary_microglial_cache_comparison']['matrix_exact_equal'] and report['primary_microglial_cache_comparison']['gap_vector_exact_equal']
    old=B.js(B.F456/'figure5.data.json')['display'];r=B.nz(B.RNA/'rna_adjusted_observations.npz')
    names=list(map(str,z['cell_types']));order=[names.index(n) for n in old['population_order']]
    gaps=z['gap_1633'][:,order];means=np.stack([z['mean_1633'][order],z['mean_1714'][order]])
    limit=float(np.max(abs(gaps)));mlimit=float(np.max(abs(means)))
    fig=plt.figure(figsize=(7.25,8.95));B.head(fig,'A',.12,.15,'Donor-specific correspondence across brain populations')
    a=B.ax(fig,1.10,.67,5.28,2.12);im=a.imshow(gaps,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto',interpolation='none');a.set_xticks([]);a.set_yticks([0,49,99,135],[1,50,100,136]);a.set_ylabel('Donors (n=136)')
    cb=fig.colorbar(im,cax=B.ax(fig,6.56,.67,.10,2.12));cb.set_ticks([-limit,0,limit]);cb.set_ticklabels([f'−{limit:.2f}','0',f'+{limit:.2f}']);cb.set_label('Same − other r',fontsize=8.2,labelpad=2)
    mm=B.ax(fig,1.10,3.16,5.28,.34);im2=mm.imshow(means,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=-mlimit,vcenter=0,vmax=mlimit),aspect='auto',interpolation='none');mm.set_yticks([0,1],['1,633 genes','1,714 genes']);labels=[B.S.short(names[i]).replace('SST/NPY/NOS1 population','Focal mapped group') for i in order];mm.set_xticks(range(31),labels,rotation=90,ha='center')
    for i in range(2):
        for j in range(31):
            ink='white' if abs(means[i,j])>.62*mlimit else B.S.C['ink']
            mm.text(j,i,'+' if means[i,j]>0 else '−' if means[i,j]<0 else '0',fontsize=8.2,color=ink,ha='center',va='center')
    cb=fig.colorbar(im2,cax=B.ax(fig,6.56,3.16,.10,.34));cb.set_ticks([0,mlimit]);cb.set_ticklabels(['0',f'{mlimit:.3f}']);cb.set_label('Mean',fontsize=8.2,labelpad=2)
    B.head(fig,'B',.12,5.96,'Donor-specific RNA')
    b=B.ax(fig,.72,6.48,1.67,1.66);B.ecdf(b,r['monocyte_gap'],color=B.S.C['assay'],lw=1.2);B.ecdf(b,r['brain_gap'],color=B.S.C['glia'],ls='--',lw=1.2);b.axvline(0,c='#999',lw=.6);b.set_ylim(0,1.03);b.set_xlabel('Same−other similarity');b.set_ylabel('Donor fraction');b.set_xticks([0,.2,.4]);B.S.grid(b)
    b.legend(handles=[Line2D([],[],c=B.S.C['assay'],lw=1.1,label='Blood–microglia'),Line2D([],[],c=B.S.C['glia'],ls='--',lw=1.1,label='Brain–microglia')],loc='upper center',bbox_to_anchor=(.5,-.20),fontsize=8.2)
    B.head(fig,'C',2.65,5.96,'Brain protein relationships')
    proteins=old['proteins'];c=B.ax(fig,3.24,6.48,1.60,1.66)
    for hit in [False,True]:
        vv=[v for v in proteins if v['is_exp171_hit']==hit];c.scatter([v['readability_r'] for v in vv],[v['relevance_r'] for v in vv],s=21,facecolor=B.S.C['model'] if hit else 'white',edgecolor=B.S.C['model'] if hit else '#999',lw=.7)
    c.axvline(0,c='#999',lw=.6);c.axhline(0,c='#999',lw=.6);c.set_xlim(-.14,.35);c.set_ylim(-.28,.37);c.set_xticks([0,.2]);c.set_xlabel('Serum→brain prediction (r)');c.set_ylabel('Adjusted cognition (r)');B.S.grid(c)
    for name,dx,dy in [('VGF',-.01,.028),('SYT12',-.034,.034),('IGFBP5',.01,-.012)]:
        q=next(v for v in proteins if v['protein']==name);c.annotate(name,(q['readability_r'],q['relevance_r']),xytext=(q['readability_r']+dx,q['relevance_r']+dy),fontsize=8.2,ha='center' if name!='IGFBP5' else 'left',arrowprops={'arrowstyle':'-','lw':.45,'color':'#999'})
    c.legend(handles=[Line2D([],[],marker='o',lw=0,c=B.S.C['model'],label='Serum q<0.05'),Line2D([],[],marker='o',lw=0,mfc='white',c='#999',label='Other proteins')],loc='upper center',bbox_to_anchor=(.5,-.20),fontsize=8.2)
    B.head(fig,'D',5.11,5.96,'VGF and cognition')
    vv=old['VGF_observations'];dd=B.ax(fig,5.58,6.48,1.20,1.66);pts=dd.scatter([v['vgf'] for v in vv],[v['pathology_adjusted_cognition'] for v in vv],c=[v['pathology'] for v in vv],cmap=B.seq(),s=8,edgecolors='#777',linewidth=.1,alpha=.80);dd.set_xlabel('Brain VGF (log₂)');dd.set_ylabel('Adjusted cognition');dd.set_xticks([-2,0,1]);dd.text(.05,.95,'n=487',transform=dd.transAxes,fontsize=8.2,va='top');B.S.grid(dd)
    cb=fig.colorbar(pts,cax=B.ax(fig,6.88,6.48,.08,1.66));cb.set_ticks([0,3]);cb.ax.set_title('Pathology',fontsize=8.2,pad=8)
    caption=('Figure 5 refined candidate | Donor-level molecular correspondence between blood and brain. A) Each row is one of 136 matched donors and each column a mapped brain population. Colour shows the fully adjusted same-donor profile correlation minus that donor’s mean correlation with the other 135 brain donors, over 1,633 shared genes expressed in microglia. Rows retain library-depth order; columns follow population-mean ordering. Below, means use 1,633 or all 1,714 shared genes; signs give direction. Donor and mean colour keys have separate labelled ranges, both centred at zero. '
    'B) Empirical distributions for monocyte–microglia and the oligodendrocyte–microglia brain-input reference, each with 136 donors. Both RNA sides retain adjustment for sex, age, microglial nucleus count and monocyte sequencing depth, followed by across-donor gene standardization. Original recorded-zero population profiles remain included. '
    'C) All 67 measured proteins: sex-adjusted serum-metabolome prediction in scoring donors outside the tissue sample against association with cross-fitted co-pathology-adjusted cognition within it. Axes use disjoint donors; protein-specific fitting/scoring/cognitive n=240–250/162–195/467–487. Blue filled points identify ten serum-prediction Benjamini–Hochberg q<0.05 results; other proteins are open. '
    'D) All 487 measured brain VGF observations and original fold-specific cognitive targets, coloured by global pathology. VGF is log₂ relative abundance. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence; the focal mapped group uses the reference Splatter label.')
    B.finish(fig,'figure5_population_candidate',caption,{'population_names':names,'display_column_order':old['population_order'],'donor_order':z['donor_ids'].tolist(),'donor_gap_1633':gaps.tolist(),'means_1633_1714':means.tolist(),'donor_colour_range':[-limit,limit],'mean_colour_range':[-mlimit,mlimit],'original_function_recovery':report,'ECDF_monocyte_gap':r['monocyte_gap'].tolist(),'ECDF_brain_gap':r['brain_gap'].tolist(),'proteins':proteins,'VGF_observations':vv},'Expose donor heterogeneity across all31 mapped populations, retain specificity and protein/VGF relationships.')


def main():
    B.OUT.mkdir(parents=True,exist_ok=True);B.start()
    B.PINS={};B.RECORDS=[];B.track(__file__);B.track(Path(B.__file__))
    before={str(p):B.sha(p) for p in B.PROTECTED}
    B.f3();B.annotation_scope();f5_population_map();f2_fitted_association()
    after={str(p):B.sha(p) for p in B.PROTECTED};assert before==after
    B.dump(B.OUT/'refinement_manifest.json',{'records':B.RECORDS,'source_pins':B.PINS,'protected_before':before,'protected_after':after,'protected_unchanged':True,'scientific_procedure':'Original descriptive correspondence recovery separately authorized; no null/test/prediction branch','code_sha256':B.sha(__file__)})
    print(json.dumps({'refined_records':[(r['stem'],r['caption_words'],len(r['rendered_text_outside_plate']),len(r['text_overlap_probe'])) for r in B.RECORDS]}))


if __name__=='__main__':main()
