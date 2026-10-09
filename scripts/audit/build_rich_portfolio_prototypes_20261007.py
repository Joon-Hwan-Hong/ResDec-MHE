"""Staged richer figure candidates from existing observations; no scientific fit.

Frozen fold0 is declared before reading regional predictions. No ensemble score,
clustering, KDE, null, hypothesis test, model evaluation or canonical write.
"""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/manuscript/figures'))
import style as S
import cvd_check as CVD

OUT = ROOT/'.scratchpad/figure1_refinement_20261007/portfolio_prototypes'
F23 = ROOT/'.scratchpad/framework_reframing_20261006/implementation/f23'
F456 = ROOT/'.scratchpad/framework_reframing_20261006/implementation/f456'
RNA = ROOT/'outputs/canonical/manuscript_figures/six_figure_display/rna_timing'
FROZEN_REGIONAL_FOLD = 0
PINS = {}
RECORDS = []
SRC = ['dlpfc_only','multiregion_only','both']
SRC_NAMES = ['DLPFC only','Multiregion only','Both sources']
PROTECTED = [ROOT/'docs/manuscript'/n for n in ['manuscript.docx','supplementary_tables.xlsx','references.ris','figure1_framework_20261006.pptx']]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def track(p):
    p = Path(p)
    if not p.is_absolute(): p = ROOT/p
    PINS[str(p)] = sha(p)
    return p


def js(p):
    return json.loads(track(p).read_text())


def nz(p):
    return np.load(track(p), allow_pickle=True)


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def start():
    S.start()
    plt.rcParams.update({'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,
                         'xtick.labelsize':8.2,'ytick.labelsize':8.2,'legend.fontsize':8.2})


def ax(fig, x, y, w, h):
    return S.place(fig,x,y,w,h)


def text(fig,x,y,s,**kw):
    return fig.text(x/7.25,1-y/fig.get_figheight(),s,va='top',**kw)


def head(fig,l,x,y,s):
    text(fig,x,y,l,fontsize=11,fontweight='bold')
    text(fig,x+.25,y+.015,s,fontsize=9.3)


def ecdf(a,v,**kw):
    v=np.sort(np.asarray(v,float));a.step(v,np.arange(1,len(v)+1)/len(v),where='post',**kw)


def pct_rank(a):
    """Average ties, then (rank-1)/(n-1), descriptive display only."""
    a=np.asarray(a,float)
    u,inv,c=np.unique(a,return_inverse=True,return_counts=True)
    ranks=(np.cumsum(c)-c+1+np.cumsum(c))/2
    return (ranks[inv]-1)/(len(a)-1)


def seq():
    track('outputs/canonical/manuscript_figures/framework_display/figure1_assets/palettes/lajolla.txt')
    return S.sequential_palette('lajolla')


def finish(fig,stem,caption,data,purpose):
    assert len(caption.split())<=260
    assert fig.get_figwidth()<=7.25 and fig.get_figheight()<=9
    fig.canvas.draw()
    texts=[t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    minfont=min(t.get_fontsize() for t in texts)*6.5/fig.get_figwidth()
    assert minfont>=7,(stem,minfont)
    renderer=fig.canvas.get_renderer();inv=fig.dpi_scale_trans.inverted();outside=[]
    for t in texts:
        b=t.get_window_extent(renderer).transformed(inv)
        if b.x0<-.015 or b.y0<-.015 or b.x1>7.265 or b.y1>fig.get_figheight()+.015:
            outside.append({'text':t.get_text(),'bounds_inches':list(b.bounds)})
    overlaps=S.no_text_overlaps(fig)
    png=OUT/(stem+'.png');svg=OUT/(stem+'.svg')
    fig.savefig(png,dpi=450);fig.savefig(svg)
    (OUT/(stem+'.caption.txt')).write_text(caption+'\n')
    dump(OUT/(stem+'.data.json'),data)
    im=Image.open(png).convert('RGB');im=im.resize((975,round(im.height*975/im.width)),Image.Resampling.LANCZOS)
    proofs=OUT/'proofs';proofs.mkdir(exist_ok=True)
    im.save(proofs/(stem+'.normal.word-width.png'));im.convert('L').save(proofs/(stem+'.grayscale.word-width.png'))
    rgb=np.asarray(im,dtype=float)/255;lin=CVD.linear(rgb)
    for kind,m in CVD.SIM.items():
        v=CVD.gamma(lin@(CVD.LMS2RGB@m@CVD.RGB2LMS).T)
        Image.fromarray(np.rint(v*255).astype('uint8')).save(proofs/(stem+'.'+kind+'.word-width.png'))
    record={'stem':stem,'purpose':purpose,'caption':caption,'caption_words':len(caption.split()),
            'plate_inches':list(map(float,fig.get_size_inches())),'word_width_inches':6.5,
            'minimum_word_font_pt':minfont,'rendered_text_outside_plate':outside,
            'text_overlap_probe':overlaps,'png_sha256':sha(png),'svg_sha256':sha(svg),
            'data_sha256':sha(OUT/(stem+'.data.json')),'source_pins':PINS.copy(),
            'scientific_fits':0,'evaluation_runs':0,'new_clusters':0,'KDE':False,
            'proofs':['normal','grayscale',*CVD.SIM]}
    dump(OUT/(stem+'.contract.json'),record);RECORDS.append(record);plt.close(fig)


def f2():
    d=js(F23/'display_data.json');obs=js(F23/'gene_observations.private.json')
    fig=plt.figure(figsize=(7.25,8.95))
    head(fig,'A',.12,.14,'Population expression used in prediction')
    dep=d['population_expression_loss'];a=ax(fig,1.91,.61,1.40,1.94)
    names=[S.short(n).replace('SST/NPY/NOS1 population','Focal mapped group') for n in dep['cell_order']]
    for i,v in enumerate(dep['values']):
        a.scatter(v,np.full(len(v),i),s=10,c='#999999',edgecolors='white',linewidth=.2)
        a.plot(dep['means'][i],i,'|',ms=7,c=S.C['ink'],mew=1.1)
    a.set_yticks(range(len(names)),names);a.set_ylim(len(names)-.45,-.55)
    a.axvline(0,c='#aaaaaa',lw=.6);a.set_xlabel('Accuracy loss (R²)');S.grid(a,'x')
    head(fig,'B',3.61,.14,'Gene–pathology interactions')
    rows=d['gene_interaction_scaled'];cts=list(dict.fromkeys(r['cell_type'] for r in rows));genes=['SHISA6','HES4','GRM8']
    lookup={(r['cell_type'],r['gene']):r for r in rows}
    v=np.array([[lookup[(ct,g)]['scaled_beta'] for g in genes] for ct in cts]);limit=float(np.max(abs(v)))
    b=ax(fig,5.11,.61,1.57,1.94);im=b.imshow(v,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto',interpolation='none')
    ctshort=['MGE','CGE','CT/6b','Deep IT','Upper IT','LAMP5-LHX6/\nChandelier','Deep NP']
    b.set_yticks(range(7),ctshort);b.set_xticks(range(3),genes,rotation=25,ha='right',fontstyle='italic')
    for i,ct in enumerate(cts):
        for j,g in enumerate(genes):
            col='white' if abs(v[i,j])>.62*limit else S.C['ink'];b.text(j,i,'+' if v[i,j]>0 else '−',ha='center',va='center',color=col,fontsize=9)
            b.plot(j+.28,i-.26,'o',ms=2.7,mfc=col if lookup[(ct,g)]['q_storey']<.1 else 'none',mec=col,mew=.6)
    cb=fig.colorbar(im,cax=ax(fig,5.11,2.98,1.57,.10),orientation='horizontal');cb.set_ticks([-limit,0,limit]);cb.set_ticklabels([f'−{limit:.2f}','0',f'+{limit:.2f}']);cb.set_label('Slope change per expression SD',fontsize=8.2,labelpad=2)
    text(fig,4.72,.40,'● q<0.10   ○ other q',fontsize=8.2)
    head(fig,'C',.12,3.55,'Observed gene expression, pathology and cognition')
    cmap=seq();joints=[]
    for k,(ct,g) in enumerate([('MGE interneuron','SHISA6'),('CGE interneuron','GRM8')]):
        rr=[r for r in obs if (r['cell_type'],r['gene'])==(ct,g)];assert len(rr)==516
        x=np.array([r['pathology'] for r in rr]);y=np.array([r['cognition'] for r in rr]);e=np.array([r['expression'] for r in rr]);present=np.array([r['present'] for r in rr],bool)
        c=ax(fig,.68+3.63*k,4.04,2.55,1.43)
        pts=c.scatter(x[present],y[present],c=e[present],cmap=cmap,vmin=float(e.min()),vmax=float(e.max()),s=10,alpha=.83,edgecolors='#777777',linewidth=.12)
        c.scatter(x[~present],y[~present],c=S.C['ink'],s=26,marker='x',linewidth=1.1)
        c.set_title(g+' · '+('MGE' if k==0 else 'CGE'),fontstyle='italic',pad=6);c.set_xlabel('Global AD pathology');c.set_ylabel('Cognition');S.grid(c)
        cb=fig.colorbar(pts,cax=ax(fig,.68+3.63*k,5.98,2.55,.10),orientation='horizontal');cb.set_label(g+' mean log-normalized expression',fontsize=8.2,labelpad=2)
        joints.append({'cell_type':ct,'gene':g,'records':rr,'n_present':int(present.sum()),'n_missing':int((~present).sum()),'expression_range':[float(e.min()),float(e.max())]})
    head(fig,'D',.12,6.69,'Expression-dependent change in the cognition–pathology slope')
    for k,r in enumerate(d['slope_contrasts']['records']):
        c=ax(fig,.69+3.63*k,7.14,2.55,.68)
        c.fill_between(r['curve_expression'],r['pointwise_ci95_lower'],r['pointwise_ci95_upper'],color='#d8d8d8')
        c.plot(r['curve_expression'],r['slope_change'],c=S.C['ink'],lw=1.1);c.axhline(0,c='#aaa',lw=.6);c.axvline(r['reference_median_expression'],c='#999',ls=':',lw=.65)
        c.set_xlim(min(r['curve_expression'])-.04,max(r['curve_expression'])+.04)
        c.set_xticks([0,.5,1,1.5,2,2.5] if k==0 else [0,.2,.4,.6,.8,1])
        c.set_xlabel('Mean gene expression');c.set_ylabel('Slope change');S.grid(c)
    head(fig,'E',.12,8.20,'HES4 expression–cognition association after pathology adjustment')
    e=ax(fig,.95,8.50,5.90,.18)
    vals=[float(r['effect_size'])*float(r['effect_sign']) for r in d['hes4_partial_association']['rows']]
    for i,(v,r) in enumerate(zip(vals,d['hes4_partial_association']['rows'])):
        e.plot([i,i],[0,v],c='#a85c1e',lw=1);e.plot(i,v,'o',ms=3.7,c='#a85c1e',mfc='#a85c1e' if float(r['q_storey'])<.1 else 'white')
    e.set_ylim(0,.36);e.set_yticks([0,.3]);e.set_ylabel('Score');e.set_xticks(range(7),['MGE','CGE','CT/6b','Deep IT','Upper IT','LAMP5','Deep NP']);e.tick_params(axis='x',pad=1)
    caption=('Figure 2 candidate | Cellular expression and gene relationships with cognition. A) Accuracy loss after removing pooled and regional population-average expression; five grey points are technical runs on the same 516 donors, and black marks are means. Other input routes remain available. '
    'B) Original mean-model expression×pathology coefficients multiplied by each gene/population expression SD. Signs indicate direction; filled/open small circles identify global Storey q<0.10/other q. '
    'C) All 516 actual donor observations for SHISA6/MGE and GRM8/CGE: pathology, cognition and colour-coded population-average gene expression. Circles indicate present population inputs; crosses mark the one absent input in each pair, recorded as zero expression. Present-input expression zeros remain included. Colour ranges are gene-specific. '
    'D) Original interaction coefficient times expression minus its fixed observed median. Lines express slope change relative to median expression; shading transforms the original robust 95% coefficient interval pointwise. B/D use the same fits; C shows their observations. '
    'E) Original signed mean residual-product association scores for HES4 after separate linear pathology adjustment. Filled/open points use the same q threshold; intervals are unavailable. The focal mapped group is SST/NPY/NOS1-enriched in its DLPFC input component. IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; CGE/MGE, caudal/medial ganglionic eminence; OPC, oligodendrocyte precursor; LAMP5, LAMP5-LHX6/Chandelier group.')
    finish(fig,'figure2_candidate',caption,{'source_display':d,'joint_observations':joints},'Retain cellular dependence and signed gene evidence while exposing actual donor gene/pathology/cognition observations.')


def f3():
    d=js(F23/'display_data.json');marker=nz('outputs/canonical/interpretability/splatter_marker_identity_deployed_by_component_per_donor.npz')
    assign=js('outputs/canonical/interpretability/loco_donor_component_map.json')['assign'];where=js('outputs/canonical/interpretability/where_did_splatter_go.json')['per_donor']
    regions=d['all_ten_regional_prediction']['records'];truth={};vectors=[]
    for r in regions:
        row=next(q for q in r['original_rows'] if int(q['frozen_ROSMAP_model_fold'])==FROZEN_REGIONAL_FOLD)
        p=track(row['prediction_path']);assert sha(p)==row['prediction_sha256'];z=nz(p)
        ids=list(map(str,z['subject_ids']));y=np.asarray(z['y_true'],float);pred=np.asarray(z['y_pred'],float);keep=np.isfinite(y)&np.isfinite(pred)
        assert int(keep.sum())==r['scored_donors']
        for sid,t in zip(np.asarray(ids)[keep],y[keep]):
            if sid in truth:assert truth[sid]==float(t)
            truth[sid]=float(t)
        vectors.append({'region':r['region'],'donor':np.asarray(ids)[keep].tolist(),'truth':y[keep].tolist(),'prediction':pred[keep].tolist(),'rank':pct_rank(pred[keep]).tolist()})
    order=sorted(truth,key=lambda s:(-truth[s],s));assert len(order)==81
    mat=np.full((len(order),10),np.nan);idx={s:i for i,s in enumerate(order)}
    for j,r in enumerate(vectors):
        for s,v in zip(r['donor'],r['rank']):mat[idx[s],j]=v
    fig=plt.figure(figsize=(7.25,8.90));head(fig,'A',.12,.15,'Independent prediction across sampled regions')
    a=ax(fig,.78,.67,3.09,2.38);cmap=seq();cmap.set_bad('#ececec');im=a.imshow(mat,cmap=cmap,vmin=0,vmax=1,aspect='auto',interpolation='none')
    a.set_xticks(range(10),[r['region'] for r in regions],rotation=45,ha='right');a.set_yticks([0,80],['Higher','Lower']);a.set_ylabel('Observed cognition order · n=81')
    fig.add_artist(Rectangle((.81/7.25,1-.49/8.9),.12/7.25,.09/8.9,transform=fig.transFigure,facecolor='#ececec',edgecolor='#b4b4b4',linewidth=.4))
    text(fig,1.00,.40,'Region unavailable',fontsize=8.2)
    cb=fig.colorbar(im,cax=ax(fig,.78,3.52,3.09,.10),orientation='horizontal');cb.set_ticks([0,.5,1]);cb.set_label('Within-region predicted rank',fontsize=8.2,labelpad=2)
    head(fig,'B',4.20,.15,'Regional rank agreement')
    b=ax(fig,5.07,.67,1.82,2.38)
    for i,r in enumerate(regions):
        b.scatter(r['spearman'],np.full(5,i),s=10,c='#999');b.plot(r['descriptive_five_model_mean'],i,'|',c=S.C['ink'],ms=7,mew=1.15)
    b.set_yticks(range(10),[f"{r['region']} · n={r['scored_donors']}" for r in regions]);b.set_ylim(9.6,-.6);b.set_xlabel('Prediction–cognition ρ');S.grid(b,'x')
    head(fig,'C',.12,4.11,'Nuclei contributing to the mapped expression group')
    c=ax(fig,.79,4.57,3.05,1.54);counts={};linestyles=['-','--',':']
    for s,n,ls in zip(SRC,SRC_NAMES,linestyles):
        vv=np.asarray([where[donor]['deployed_splatter_count'] for donor in assign if assign[donor]==s]);counts[s]=vv.tolist()
        ecdf(c,np.log1p(vv),color=S.C['ink'],ls=ls,lw=1.2,label=f'{n}; n={len(vv)}')
    c.set_xlabel('Assigned nuclei per donor');c.set_ylabel('Donor fraction');c.set_xticks(np.log1p([0,1,10,100,1000]),['0','1','10','100','1000']);c.set_ylim(0,1.03);S.grid(c)
    c.legend(loc='upper left',bbox_to_anchor=(1.06,1.00),fontsize=8.2)
    m=js('.scratchpad/figure1_refinement_20261007/rarity_reader_audit.json')
    text(fig,4.13,5.50,'437 / 516 carrying donors',fontsize=8.5)
    head(fig,'D',.12,6.64,'Source-specific marker profiles in carrying donors')
    maxxy=float(max(marker['value_SST'].max(),marker['value_NOS1'].max()));maxc=float(marker['value_NPY'].max());source={}
    for k,(s,name) in enumerate(zip(SRC,SRC_NAMES)):
        v=marker['component']==s;axis=ax(fig,.67+2.09*k,7.12,1.59,1.15)
        pts=axis.scatter(marker['value_SST'][v],marker['value_NOS1'][v],c=marker['value_NPY'][v],cmap=cmap,vmin=0,vmax=maxc,s=10,alpha=.85,edgecolors='#777',linewidth=.15)
        axis.set_xlim(-.08,maxxy+.08);axis.set_ylim(-.08,maxxy+.08);axis.set_xticks([0,2,4]);axis.set_yticks([0,2,4]);axis.set_title(f'{name} · n={int(v.sum())}',fontsize=8.4,pad=6);axis.set_xlabel('SST expression',fontstyle='italic');axis.set_ylabel('NOS1 expression' if k==0 else '',fontstyle='italic');S.grid(axis)
        source[s]={'n':int(v.sum()),'SST':marker['value_SST'][v].tolist(),'NOS1':marker['value_NOS1'][v].tolist(),'NPY':marker['value_NPY'][v].tolist()}
    cb=fig.colorbar(pts,cax=ax(fig,6.65,7.12,.10,1.15));cb.set_ticks([0,maxc]);cb.ax.set_title('NPY',fontsize=8.3,fontstyle='italic',pad=6)
    caption=('Figure 3 candidate | Independent anatomical application and source-resolved molecular profiles. A) Predicted ranks from predeclared frozen ROSMAP fold 0, with all 81 SEA-AD donors having a scored tissue ordered by observed last-visit harmonized cognition. Columns are regions; pale blanks are unavailable scored tissues. Ranks are scaled within each region; no ensemble prediction or recalibration is made. '
    'B) Original correlations for all five frozen ROSMAP fold models; grey points reuse each region’s donors, and black marks are arithmetic means. These are separate from A. Original absolute-scale R² values are negative and retained in Table S4. '
    'C) Empirical distributions of assigned focal-group nuclei in the actual merged 516-donor ROSMAP sample, including zero rows. The x-axis uses log1p spacing with nucleus-count ticks. DLPFC-only, multiregion-only and both-source groups contain 405, 71 and 40 donors. Inputs are the Green DLPFC and Xiong 111-donor multiregion resources. The complete DLPFC resource contains 912 focal nuclei; its modelling-donor contribution is 880. '
    'D) All 437 carrying donors: actual population-average SST/NOS1 expression coloured by NPY on common scales. The focal group uses the reference Splatter label. Source grouping is unchanged; marker profiles describe group averages, rather than single-nucleus coexpression. DFC, dorsolateral prefrontal; MTG/ITG/STG, middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; AnG, angular gyrus; FI, frontoinsular; HIP, hippocampus; V1C, primary visual cortex.')
    finish(fig,'figure3_candidate',caption,{'regional_fold_predeclared':0,'regional_vectors':vectors,'donor_order':order,'rank_matrix':[[None if np.isnan(v) else float(v) for v in row] for row in mat],'regional_original_summaries':regions,'count_distributions':counts,'source_marker_observations':source,'sample_scope':m['source_censuses']},'Expose shared-donor regional ranking and sparse source-resolved measurements; no independent-cohort designation for ROSMAP subsources.')


def f5():
    d=js(F456/'figure5.data.json')['display'];z=nz(RNA/'rna_adjusted_observations.npz');meta=js(RNA/'rna_reconstruction.json');roster=js(RNA/'private_rna_roster.json')
    assert sha(RNA/'rna_adjusted_observations.npz')==meta['matrix_sha256'];assert len(roster['donor_ids'])==136
    mat=z['monocyte_microglia'];assert mat.shape==(136,136);assert np.array_equal(np.diag(mat),z['monocyte_same'])
    fig=plt.figure(figsize=(7.25,8.85));head(fig,'A',.12,.15,'Matched blood and brain RNA profiles')
    a=ax(fig,.79,.68,2.56,2.56);lo=float(mat.min());hi=float(mat.max());im=a.imshow(mat,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi),interpolation='none',aspect='equal')
    a.set_xticks([0,49,99,135],[1,50,100,136]);a.set_yticks([0,49,99,135],[1,50,100,136]);a.set_xlabel('Microglial donor');a.set_ylabel('Monocyte donor')
    cb=fig.colorbar(im,cax=ax(fig,.79,3.75,2.56,.10),orientation='horizontal');cb.set_ticks([lo,0,hi]);cb.set_ticklabels([f'{lo:.2f}','0',f'{hi:.2f}']);cb.set_label('Cross-gene profile correlation (r)',fontsize=8.2,labelpad=2)
    head(fig,'B',3.63,.15,'Same-person molecular correspondence')
    b=ax(fig,4.20,.68,2.44,1.37)
    jitter=np.linspace(-.085,.085,136)
    for i,(own,other) in enumerate(zip(z['monocyte_same'],z['monocyte_unmatched_mean'])):
        b.plot([1+jitter[i],2+jitter[i]],[own,other],color='#b4b4b4',lw=.35,alpha=.5)
    b.scatter(1+jitter,z['monocyte_same'],s=9,c=S.C['assay'],alpha=.7);b.scatter(2+jitter,z['monocyte_unmatched_mean'],s=9,c='#999',alpha=.6)
    b.set_xticks([1,2],['Same donor','Other-donor mean']);b.set_xlim(.7,2.3);b.set_ylabel('Profile correlation (r)');S.grid(b,'y')
    c=ax(fig,4.20,2.85,2.44,1.10)
    ecdf(c,z['monocyte_gap'],color=S.C['assay'],lw=1.1,label='Monocyte–microglia')
    ecdf(c,z['brain_gap'],color=S.C['glia'],ls='--',lw=1.1,label='Brain-input reference')
    c.axvline(0,c='#999',lw=.65);c.set_xlabel('Same−other similarity');c.set_ylabel('Donor fraction');c.set_ylim(0,1.02);S.grid(c)
    c.legend(loc='lower right',fontsize=8.2)
    head(fig,'C',.12,4.84,'Serum-predicted brain proteins and cognition')
    proteins=d['proteins'];c=ax(fig,.76,5.41,2.58,2.46)
    for hit in [False,True]:
        vv=[r for r in proteins if r['is_exp171_hit']==hit];c.scatter([r['readability_r'] for r in vv],[r['relevance_r'] for r in vv],s=28,facecolor=S.C['model'] if hit else 'white',edgecolor=S.C['model'] if hit else '#999',lw=.8)
    c.axhline(0,c='#999',lw=.65);c.axvline(0,c='#999',lw=.65);c.set_xlabel('Serum→brain protein prediction (r)');c.set_ylabel('Adjusted cognition association (r)');c.set_xlim(-.14,.35);c.set_ylim(-.28,.37);S.grid(c)
    for name,delta in [('VGF',(.016,.025)),('SYT12',(.013,.0)),('SYN1',(.014,-.026)),('STX1A',(-.09,.016)),('IGFBP5',(.013,-.01))]:
        r=next(r for r in proteins if r['protein']==name);c.annotate(name,(r['readability_r'],r['relevance_r']),xytext=(r['readability_r']+delta[0],r['relevance_r']+delta[1]),fontsize=8.2,arrowprops={'arrowstyle':'-','lw':.45,'color':'#999'})
    c.legend(handles=[Line2D([],[],marker='o',lw=0,color=S.C['model'],label='Serum-prediction q<0.05'),Line2D([],[],marker='o',lw=0,mfc='white',color='#999',label='Other measured proteins')],loc='upper center',bbox_to_anchor=(.5,-.23),fontsize=8.2)
    head(fig,'D',3.66,4.84,'Measured brain VGF and cognition')
    vv=d['VGF_observations'];axis=ax(fig,4.27,5.41,2.20,2.46);pts=axis.scatter([r['vgf'] for r in vv],[r['pathology_adjusted_cognition'] for r in vv],c=[r['pathology'] for r in vv],cmap=seq(),s=12,edgecolors='#777',linewidth=.15,alpha=.83)
    axis.set_xlabel('VGF (log₂ relative abundance)');axis.set_ylabel('Pathology-adjusted cognition');S.grid(axis);axis.text(.04,.96,'n=487',ha='left',va='top',transform=axis.transAxes,fontsize=8.5)
    cb=fig.colorbar(pts,cax=ax(fig,6.62,5.41,.10,2.46));cb.set_label('Global AD pathology',fontsize=8.2,labelpad=2)
    caption=('Figure 5 candidate | Measured molecular correspondence between blood and brain. A) All 136×136 monocyte–microglia profile correlations over 1,633 shared genes. Row and column donors retain the identical original order; matching donors lie on the diagonal. The zero-centred scale spans the complete observed range. RNA was adjusted for sex, age, microglial nucleus count and monocyte sequencing depth, then standardized across donors. '
    'B) Each connected pair compares a donor’s same-person correlation with its mean correlation to the other 135 donors. Points and deterministic horizontal offsets preserve all 136 pairs. Below, empirical distributions show same-minus-other similarity for monocyte–microglia and the original oligodendrocyte–microglia brain-input reference. '
    'C) All 67 measured brain proteins: sex-adjusted serum-metabolome prediction correlation in scoring donors outside the tissue sample against association with cross-fitted co-pathology-adjusted cognition within it. Axes use disjoint donor sets; protein-specific training/scoring/cognitive counts are 240–250/162–195/467–487. Filled blue points identify ten serum-prediction Benjamini–Hochberg q<0.05 results; other proteins are open grey. '
    'D) All 487 actual VGF observations and original fold-specific cognitive targets, coloured by global pathology. These are donor observations, with no new fitted trend. Microglia was selected by the original specificity comparison across 31 populations and two gene sets.')
    finish(fig,'figure5_candidate',caption,{'matrix':mat.tolist(),'range':[lo,hi],'same':z['monocyte_same'].tolist(),'other_mean':z['monocyte_unmatched_mean'].tolist(),'monocyte_gap':z['monocyte_gap'].tolist(),'brain_gap':z['brain_gap'].tolist(),'paired_donor_order':roster['donor_ids'],'proteins':proteins,'VGF_observations':vv,'population_specificity_retained':d['gene_set_gaps']},'Make actual paired molecular observations central while retaining protein accessibility and measuredVGF cognitive relation.')


def annotation_scope():
    scope=js('.scratchpad/figure1_refinement_20261007/rarity_reader_audit.json')
    p=Path(scope['source_censuses']['DLPFC']['path']);stats=p.stat();roster=set(js('outputs/canonical/interpretability/loco_donor_component_map.json')['assign'])
    def read_cat(o,k):
        g=o[k];cats=np.asarray([v.decode() if isinstance(v,bytes) else str(v) for v in g['categories'][:]],object);return cats,g['codes'][:]
    with h5py.File(p,'r') as f:
        o=f['obs'];sc,sk=read_cat(o,'supercluster_name');dc,dk=read_cat(o,'individualID');keep=np.asarray([str(v) in roster for v in dc])[dk];probs=o['supercluster_bootstrapping_probability'][:]
        cohorts={}
        for name in ['Splatter','MGE interneuron','LAMP5-LHX6 and Chandelier']:
            mask=keep&(sk==list(sc).index(name));cohorts[name]=probs[mask].tolist()
    assert len(cohorts['Splatter'])==880 and (p.stat().st_size,p.stat().st_mtime_ns)==(stats.st_size,stats.st_mtime_ns)
    fig=plt.figure(figsize=(7.25,4.2));head(fig,'A',.16,.15,'Retained assignment stability in DLPFC modelling inputs')
    a=ax(fig,.85,.79,5.67,2.12)
    for name,ls in zip(cohorts,['-','--',':']):
        display='Focal mapped group' if name=='Splatter' else S.short(name);ecdf(a,cohorts[name],color=S.C['ink'],lw=1.4,ls=ls,label=f'{display}; n={len(cohorts[name])}')
    a.set_xlim(0,1.025);a.set_xticks([0,.2,.4,.6,.8,1]);a.set_ylim(0,1.03);a.set_xlabel('Supercluster bootstrap vote fraction');a.set_ylabel('Nucleus fraction');S.grid(a);a.legend(loc='upper left',fontsize=8.5)
    text(fig,.85,3.62,'Multiregion per-nucleus confidence was not retained',fontsize=9)
    caption=('Annotation scope candidate | Assignment stability from the DLPFC contribution to the actual merged 516-donor ROSMAP modelling sample. The source contributes 445 modelling donors; curves contain all retained supercluster bootstrap vote fractions for the indicated assigned nuclei. n counts nuclei, not independent donors. The focal group contains 880 modelling-input nuclei; 912 is its full 451-donor source census. Vote fractions describe marker-subsampling assignment stability, not posterior probabilities of biological correctness. The multiregion 111-donor input lacks retained per-nucleus confidence, so no confidence comparison is fabricated. No new confidence filter, cell-type reassignment or nucleus threshold was applied.')
    finish(fig,'annotation_scope_candidate',caption,{'scope':scope['source_censuses'],'confidence_vectors':cohorts,'source_field_sha256':hashlib.sha256(probs.tobytes()).hexdigest(),'default_sample':'merged516 donor roster;DLPFC445-source-contribution subset','COMPASS_used':False},'Curated source-decoding proof; not proposed as another main or supplementary figure.')


def main():
    OUT.mkdir(parents=True,exist_ok=True);start();before={str(p):sha(p) for p in PROTECTED}
    f2();f3();f5();annotation_scope()
    after={str(p):sha(p) for p in PROTECTED};assert before==after
    track(__file__);dump(OUT/'manifest.json',{'records':RECORDS,'protected_before':before,'protected_after':after,'protected_unchanged':True,'script_sha256':sha(__file__),'source_pins':PINS,'regional_model_selection':'frozenfold0 predeclared before reading allregion arrays','fits_or_new_evaluations':0,'canonical_writes':0})
    print(json.dumps({'out':str(OUT),'records':[(r['stem'],r['caption_words'],r['minimum_word_font_pt'],len(r['rendered_text_outside_plate']),len(r['text_overlap_probe'])) for r in RECORDS],'protected_unchanged':True}))


if __name__=='__main__':main()
