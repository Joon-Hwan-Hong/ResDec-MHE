"""Staged S2 feasibility: preserve original A/B/C and add stored marker panel D.

Reads only saved fractions, coordinates and unpooled gene estimates. The native
draw helper receives its existing cached records; no proportions are reestimated.
No scientific fit, test, null, interval or canonical/Word/table write.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scripts.manuscript.figures import style as S
from scripts.manuscript.figures import empirical_views as E
from scripts.manuscript.figures import cvd_check as CVD

DEFAULT_DATA=ROOT/'.scratchpad/framework_reframing_20261006/implementation/f23/display_data.json'
DEFAULT_OUT=ROOT/'.scratchpad/figure1_refinement_20261007/supplement2'
PINS={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def track(p):
    p=Path(p);PINS[str(p.resolve())]=sha(p);return p


def dump(p,value):Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def start():
    S.start();plt.rcParams.update({'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,
                                  'xtick.labelsize':8.2,'ytick.labelsize':8.2,'legend.fontsize':8.3})


def text(fig,x,y,s,**kw):return fig.text(x/7.25,1-y/9,s,va='top',**kw)


def header(fig,letter,x,y,label):
    text(fig,x,y,letter,fontsize=11,fontweight='bold')


def native(fig,data):
    header(fig,'A',.15,.14,"")
    header(fig,'B',3.83,.14,"")
    a=S.place(fig,.25,.63,3.10,3.20);b=S.place(fig,5.37,.63,1.60,3.20)
    # Draw the unchanged original geometry/values, without invoking its loader's
    # fraction aggregation. Restore module state afterwards.
    loader=E.native_data
    E.native_data=lambda:data['records']
    try:E.draw_native(a,b)
    finally:E.native_data=loader
    b.set_yticklabels(['Focal mapped group' if t.get_text() == 'SST/NPY/NOS1 population' else t.get_text()
                       for t in b.get_yticklabels()],fontsize=8.2)
    for t in [*a.texts,*b.get_yticklabels()]:
        t.set_fontsize(8.2);t.set_color(S.C['ink'])
        if t.get_text() in ['SST/NPY/NOS1','SST/NPY/NOS1 population']:t.set_text('Focal mapped group')
    E.key(fig,.52,4.12,6.20,.18,[E.handle('DLPFC resource',S.C['ink'],'o',open_marker=True),
                               E.handle('Multiregion resource',S.C['ink'],'s')],ncol=2,fontsize=8.6)
    E.key(fig,.52,4.43,6.20,.18,[E.handle(l,S.C[c],band=True) for c,l in [('lead','Focal mapped group'),
                                                                             ('neuron','Other neurons'),('glia','Glia'),('other','Other groups')]],ncol=4,fontsize=8.3)


def genes(fig,data):
    header(fig,'C',.15,4.96,"")
    a=S.place(fig,1.24,5.45,2.27,2.17)
    keys=[('MGE interneuron','SHISA6'),('Deep-layer corticothalamic and 6b','HES4'),('CGE interneuron','GRM8')]
    styles=[('ROSMAP','#222222','o'),('DFC',S.C['model'],'s'),('MTG','#E69F00','^'),('MEC','#7B3294','D')]
    rows=data['records'];assert len(rows)==12
    for i,key in enumerate(keys):
        for j,(cohort,colour,marker) in enumerate(styles):
            row=next(r for r in rows if (r['cell_type'],r['gene'],r['cohort'])==(*key,cohort))
            beta,se=row['beta'],row['standard_error'];y=i+(j-1.5)*.14
            a.plot([beta-se,beta+se],[y,y],c=colour,lw=1);a.plot(beta,y,marker,c=colour,ms=4.8)
    a.axvline(0,c='#aaa',lw=.7);a.set_yticks(range(3),['SHISA6 / MGE','HES4 / CT–6b','GRM8 / CGE'])
    a.set_ylim(2.5,-.5);a.set_xticks([-.2,0,.2,.4]);a.set_xlabel('Standardized interaction coefficient');S.grid(a,'x')
    E.key(fig,.65,8.27,2.99,.37,[Line2D([],[],color=c,marker=m,lw=1,label=name) for name,c,m in styles],ncol=2,fontsize=8.3)


def markers(fig,data,palette):
    header(fig,'D',3.92,4.96,"")
    h=S.place(fig,4.91,5.45,1.66,2.17)
    matrix=np.asarray(data['values']);assert matrix.shape==(10,5)
    im=h.imshow(matrix,cmap=palette,vmin=0,vmax=1,aspect='auto',interpolation='none')
    h.set_yticks(range(10),[f'{region} · n={n}' for region,n in zip(data['regions'],data['n_focal_population_input'])])
    h.set_xticks(range(5),data['markers'],rotation=35,ha='right',fontstyle='italic')
    cb=fig.colorbar(im,cax=S.place(fig,6.77,5.45,.10,2.17));cb.set_ticks([0,.5,1]);cb.ax.set_title('Donor\nfraction',fontsize=8.2,pad=6)


CAPTION=(
    'Supplementary Figure 2 | Source annotations and regional molecular profiles. '
    'A–B) Native nuclear-class shares for sixteen mapped populations in the DLPFC and multiregion ROSMAP resources, grouped as neuronal, glial/immune and vascular. '
    'Ternary coordinates show the three shares; B gives neuronal fractions. Open circles and filled squares identify resources; connectors pair the same population. '
    'All assigned source nuclei enter without renormalization. '
    'C) Original unpooled expression×pathology interaction estimates for SHISA6/MGE, HES4/CT–6b and GRM8/CGE in ROSMAP and three SEA-AD regions. Local colour and shape identify cohorts; bars span ±1 robust standard error. '
    'Expression, pathology and cognition were standardized separately within each cohort. ROSMAP used raw global cognition/pathology; SEA-AD used co-pathology-adjusted harmonized cognition and its global-pathology mirror. '
    'Fits used 516 ROSMAP and 77/81/78 DFC/MTG/MEC donors; regional samples overlap. '
    'D) Fraction of carrying donors in which the focal mapped population has the highest SST, NPY, NOS1, GAD1 or PLP1 expression among present populations, across ten SEA-AD regions. '
    'Local n counts focal-population input donors, separately from cognitive-scoring counts. Colour shows fractions on a shared 0–1 scale; tied maxima share rank one. '
    'IT/NP/CT, intratelencephalic/near-projecting/corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence; DFC, dorsolateral prefrontal; MTG/ITG/STG, middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; AnG, angular; FI, frontoinsular; HIP, hippocampal; V1C, primary visual cortex.'
)


def proof(png,out):
    im=Image.open(png).convert('RGB');im=im.resize((975,round(im.height*975/im.width)),Image.Resampling.LANCZOS)
    im.save(out/'figure_s2.normal.word-width.png');im.convert('L').save(out/'figure_s2.grayscale.word-width.png')
    lin=CVD.linear(np.asarray(im,dtype=float)/255)
    for kind,m in CVD.SIM.items():
        v=CVD.gamma(lin@(CVD.LMS2RGB@m@CVD.RGB2LMS).T)
        Image.fromarray(np.rint(v*255).astype('uint8')).save(out/f'figure_s2.{kind}.word-width.png')


def verify_primary_sources(selected):
    """Compare saved values to pinned primary exports; do not recompute statistics."""
    native_source=json.loads((ROOT/'outputs/canonical/interpretability/native_class_crosswalk.json').read_text())['per_cell_type']
    native=selected['native_all_population_mixtures']
    assert {r['cell_type'] for r in native['records']}==set(native_source)
    for row in native['records']:
        raw=native_source[row['cell_type']][row['component']]
        assert row['native_shares']==raw['shares'] and row['n_cells']==raw['n_cells']
        assert len(row['grouped_fractions'])==3
        assert row['grouped_fractions'][0]==raw['neuronal_share']
    forest=json.loads((ROOT/'outputs/replication/seaad_copath/forest_data.json').read_text())
    pools={r:json.loads((ROOT/f'outputs/replication/seaad_copath/pooling_{r}.json').read_text())
           for r in ['DFC','MTG','MEC']}
    for row in selected['three_region_gene_estimates']['records']:
        key=(row['cell_type'],row['gene']);cohort=row['cohort']
        f=next(r for r in forest['pairs'] if (r['cell_type'],r['gene'])==key)
        if cohort=='ROSMAP':
            assert row['beta']==f['rosmap_beta'] and row['standard_error']==f['rosmap_se'] and row['n']==516
        else:
            p=pools[cohort]
            assert p['rosmap_outcome']=='cogn_global' and p['seaad_outcome']=='harmonized_composite_copath'
            raw=next(r for r in p['pairs'] if (r['cell_type'],r['gene'])==key)
            assert row['beta']==raw['seaad_beta']==f['regions'][cohort]['seaad_beta']
            assert row['standard_error']==raw['seaad_se']==f['regions'][cohort]['seaad_se']
            assert row['n']==raw['seaad_n_used']
    marker_source=json.loads((ROOT/'outputs/canonical/interpretability/marker_identity_across_cohorts.json').read_text())['seaad_by_region']
    markers=selected['all_ten_regional_markers'];assert len(set(markers['regions']))==10
    assert markers['markers']==['SST','NPY','NOS1','GAD1','PLP1']
    for i,region in enumerate(markers['regions']):
        source=marker_source[region]
        assert markers['n_focal_population_input'][i]==source['n_donors_scored']
        for j,gene in enumerate(markers['markers']):
            block=source['target_markers'] if gene in source['target_markers'] else source['context_markers']
            assert markers['values'][i][j]==block[gene]['share_rank_1']
            assert markers['n_focal_population_input'][i]==block[gene]['n']
    return {'native_population_records':len(native['records']),
            'gene_estimates':len(selected['three_region_gene_estimates']['records']),
            'marker_fraction_cells':50,'marker_denominators':10,
            'equality':'exact saved-float equality to primary source exports',
            'new_proportions':0,'new_fits':0,'new_tests':0}


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-file',type=Path,default=DEFAULT_DATA);p.add_argument('--output-dir',type=Path,default=DEFAULT_OUT);a=p.parse_args()
    out=a.output_dir.resolve()
    if out==ROOT or (ROOT/'outputs/canonical') in out.parents:raise ValueError('Staged output only')
    out.mkdir(parents=True,exist_ok=True);start()
    protected=[ROOT/'docs/manuscript'/n for n in ['manuscript.docx','supplementary_tables.xlsx','references.ris','figure1_framework_20261006.pptx']]
    protected += [ROOT/'outputs/canonical/manuscript_figures/supplementary'/f'figure_S2.{ext}' for ext in ['png','svg']]
    before={str(q):sha(q) for q in protected}
    d=json.loads(track(a.data_file).read_text());selected={k:d[k] for k in ['native_all_population_mixtures','three_region_gene_estimates','all_ten_regional_markers']}
    assert selected['native_all_population_mixtures']['population_count']==16
    for q in [Path(__file__),Path(S.__file__),Path(E.__file__),Path(CVD.__file__),
              ROOT/'outputs/canonical/interpretability/native_class_crosswalk.json',
              ROOT/'outputs/canonical/interpretability/marker_identity_across_cohorts.json',
              ROOT/'outputs/replication/seaad_copath/forest_data.json',
              ROOT/'scripts/audit/marker_identity_across_cohorts.py',
              ROOT/'scripts/resdec_mhe/resilience_ops/run_seaad_pooling.py',
              *[ROOT/f'outputs/replication/seaad_copath/pooling_{r}.json' for r in ['DFC','MTG','MEC']]]:track(q)
    # Primary source readbacks certify the cached display values, not new fits.
    source_verification=verify_primary_sources(selected)
    palette_path=track(ROOT/'outputs/canonical/manuscript_figures/framework_display/figure1_assets/palettes/lajolla.txt')
    fig=plt.figure(figsize=(7.25,9.0));native(fig,selected['native_all_population_mixtures']);genes(fig,selected['three_region_gene_estimates']);markers(fig,selected['all_ten_regional_markers'],ListedColormap(np.loadtxt(palette_path),name='lajolla'))
    fig.canvas.draw();renderer=fig.canvas.get_renderer();inv=fig.dpi_scale_trans.inverted()
    texts=[t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    minimum=min(t.get_fontsize() for t in texts)*6.5/7.25;assert minimum>=7
    outside=[]
    for t in texts:
        b=t.get_window_extent(renderer).transformed(inv)
        if b.x0<-.015 or b.y0<-.015 or b.x1>7.265 or b.y1>9.015:outside.append({'text':t.get_text(),'bounds_inches':list(b.bounds)})
    overlaps=S.no_text_overlaps(fig);assert len(CAPTION.split())<=260
    png=out/'figure_s2.png';svg=out/'figure_s2.svg';fig.savefig(png,dpi=450);fig.savefig(svg);proof(png,out)
    dump(out/'display_data.json',selected);(out/'caption.txt').write_text(CAPTION+'\n')
    after={str(q):sha(q) for q in protected};assert before==after
    contract={'scope':'Existing supplementaryfamily2 expanded toA–D; stagedfeasibility only',
              'source_pins':PINS,'protected_before':before,'protected_after':after,'protected_unchanged':True,
              'primary_source_verification':source_verification,
              'panels':{'A/B':'all16 originalnative mixtures','C':'12original unpooled standardizedgene estimates±1robustSE','D':'50storedfocalmarker fractions;originalcarrier denominators'},
              'caption':CAPTION,'caption_words':len(CAPTION.split()),'plate_inches':[7.25,9],'word_width_inches':6.5,'minimum_actual_word_font_pt':minimum,
              'outside_text':outside,'overlap_probe':overlaps,'scientific_fits':0,'tests':0,'null_draws':0,'new_proportions':0,
              'data_sha256':sha(out/'display_data.json'),'png_sha256':sha(png),'svg_sha256':sha(svg),
              'source_scope':'Complete assignedsource nucleus mixtures; originalthree-region gene scopes;10region focalpopulationcarriers forD',
              'CSF1R':'Microglia positivecontrol withseparate denominator; TableS4 only'}
    dump(out/'contract.json',contract);print(json.dumps({'out':str(out),'caption_words':len(CAPTION.split()),'min_font':minimum,'outside':outside,'overlap':overlaps,'protected_unchanged':True}))


if __name__=='__main__':main()
