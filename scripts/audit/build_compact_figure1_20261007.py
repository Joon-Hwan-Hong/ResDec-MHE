"""Stage the author's compact 2×2 input illustration in HTML and native PowerPoint.

Existing coordinates, matrices and atlas parcels are reused. Only camera, palette,
label position and diagram arrangement change. Canonical/author files stay intact.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "scripts/manuscript/figures"
WORK = ROOT / ".scratchpad/figure1_refinement_20261007"
ASSETS = WORK / "assets"
OLD = ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets"
OUT = WORK / "compact"
sys.path.insert(0, str(FIGURES))
from export_figure1_pptx import export_geometry
from figure1_design import svg

NODE = "/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node"
WIDTH, HEIGHT = 1120, 1320
INK, MUTED, RULE = "20313D", "53616B", "D1D9DE"
CAPTION = (
    "Figure 1 | Inputs, model and scientific readouts. A) ROSMAP combines DLPFC snRNA-seq "
    "with the 111-donor multiregion resource. Its seven sampled sites map to six model "
    "region slots; DLPFC and frontal pole remain distinct in the atlas drawing. "
    "PsychAD supplies DLPFC and SEA-AD ten regional inputs. Brain drawings are lateral atlas "
    "proxies; A/P indicate anterior/posterior. Brain hues identify frontal, other cortical, "
    "entorhinal, hippocampal and thalamic sites. UMAPs reuse provider coordinates; their "
    "colours identify eight broad cell classes. ROSMAP's displayed embedding covers the multiregion source; "
    "PsychAD uses the 762-donor input roster. Brain matrices show actual population-average "
    "and individual-nucleus normalized log expression, with a shared dark-to-light lajolla_r scale. "
    "Blood matrices show encoded assay features for sixteen complete-assay ROSMAP donors, "
    "standardized independently by feature for display. The three offset serum matrices represent "
    "lipids, oxylipins and metabolites; plasma proteins and monocyte RNA remain separate. "
    "B) The framework combines population profiles, expression-derived cell–cell communication "
    "and within-population nucleus information; blood variants encode assay profiles. Applications "
    "retain their specified autopsy-pathology and donor inputs. Foundation prediction is integrated "
    "where used; neural-only variants retain their own design. Brain and blood variants predict "
    "cognitive level; resilience denotes pathology-adjusted cognition. Brain variants also predict "
    "historical decline. C) Schematic cellular/gene, "
    "brain–blood and cognitive-change readouts. OPC, oligodendrocyte precursor."
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometry():
    nodes, sources, arrows = [], {}, []

    def add(kind, name, **kw):
        nodes.append(dict(kind=kind, id=name, **kw))

    def rect(name, x, y, w, h, fill=None, stroke=None, r=0, sw=1.2):
        add('rect', name, x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, r=r, sw=sw)

    def text(name, value, x, y, w, size=20, bold=False, align='left', color=INK, rotation=0):
        add('text', name, text=value, x=x, y=y, w=w, h=size*1.15*len(value.split('\n'))+3,
            size=size, align=align, bold=bold, italic=False, color=color, rotation=rotation)

    def image(name, path, x, y, w, h, role):
        path=Path(path).resolve();sources[str(path)]=sha(path)
        add('image', name, path=str(path), sha256=sha(path), x=x, y=y, w=w, h=h, role=role, crop_bottom=0)

    def line(name, pts, color=RULE, sw=1.5, arrow=False):
        add('path', name, points=pts, stroke=color, sw=sw)
        if arrow:
            x,y=pts[-1];px,py=pts[-2];a=math.atan2(y-py,x-px)
            add('polygon',name+'-head',points=[[x,y],[x-10*math.cos(a)+4.5*math.sin(a),y-10*math.sin(a)-4.5*math.cos(a)],
                [x-10*math.cos(a)-4.5*math.sin(a),y-10*math.sin(a)+4.5*math.cos(a)]],fill=color,stroke=None,sw=0)
            arrows.append({'id':name,'panel':'B','points':pts})

    def ellipse(name,x,y,w,h,fill,stroke=None,sw=1.4):
        add('ellipse',name,x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,sw=sw)

    def brain(key,x,y,w=220,h=130):
        image('A-'+key+'-brain',ASSETS/(key+'_anatomy_lateral.png'),x,y,w,h,'Original atlas parcels in an explicit lateral camera')

    def umap(key,x,y,w=185,h=145):
        image('A-'+key+'-umap',OLD/(key+'_existing_umap.png'),x,y,w,h,'Unchanged existing provider cell embedding')

    def palette(name,colors,x,y,w):
        for k,c in enumerate(colors):
            rect(name+f'-{k}',x+k*w/len(colors),y,w/len(colors)+.15,10,c)
        text(name+'-low','Low',x-47,y-5,42,17.8,align='right',color=MUTED)
        text(name+'-high','High',x+w+8,y-5,47,17.8,color=MUTED)

    rect('background',0,0,WIDTH,HEIGHT,'FFFFFF')
    text('A-letter','A',30,16,35,31,True)
    text('A-title','Inputs',77,16,650,30,True)
    # A shared ROSMAP upper row: RNA and blood are parallel inputs of one cohort.
    rect('A-rosmap-card',28,67,1064,431,'FFFFFF',RULE,8)
    text('A-rosmap-name','ROSMAP',55,78,380,25,True)
    line('A-rosmap-split',[[558,117],[558,478]],sw=.9)
    brain('rosmap',64,122,224,134);umap('rosmap',318,116,194,148)
    text('A-rosmap-regions','7 sites',124,266,125,19,align='center',color=MUTED)
    image('A-brain-population',ASSETS/'brain_population_lajolla_r.png',92,307,173,101,'Exact normalized log-expression population×gene matrix')
    image('A-brain-nucleus',ASSETS/'brain_nuclei_lajolla_r.png',335,292,166,122,'Exact normalized log-expression nucleus×gene matrix')
    text('A-population-side','Populations',18,343,100,18.2,align='center',rotation=-90)
    text('A-nucleus-side','Nuclei',273,342,84,18.2,align='center',rotation=-90)
    text('A-population-genes','Genes',92,419,173,18.2,align='center')
    text('A-nucleus-genes','Genes',335,419,166,18.2,align='center')
    palette_data=[''.join(f'{round(float(v)*255):02X}' for v in row[:3]) for row in np.loadtxt(OLD/'palettes/lajolla.txt')]
    palette('A-brain-scale',[c.lstrip('#') for c in palette_data[::-1]],92,466,369)
    text('A-blood-title','Ante-mortem blood',595,119,440,22.5,True)
    text('A-serum-title','Serum',644,157,166,20.5,True,align='center')
    for k,(name,platform) in enumerate([('Lipids','baker'),('Oxylipins','leiden'),('Metabolites','metabolon')]):
        x,y=618+k*30,197+k*28
        rect('A-serum-'+platform+'-card',x,y,117,196,'FFFFFF',RULE,2,1.6)
        text('A-serum-'+platform+'-name',name,x+3,y+6,111,18.2,align='center')
        image('A-serum-'+platform,OLD/('blood_'+platform+'_features.png'),x+7,y+32,103,156,'Original encoded '+name.lower()+' feature display; offset serum sheet')
    text('A-plasma-title','Plasma\nproteins',847,173,100,19.2,align='center')
    image('A-plasma',OLD/'blood_somascan_features.png',855,259,83,149,'Original encoded plasma-protein feature display')
    text('A-monocyte-title','Monocyte\nRNA',972,173,103,19.2,align='center')
    image('A-monocyte',OLD/'blood_monocyte_features.png',982,259,83,149,'Original encoded monocyte-RNA feature display')
    text('A-blood-donors','Donors',553,305,90,18.2,align='center',rotation=-90)
    text('A-blood-features','Features',648,444,403,18.2,align='center')
    # Two independent brain resources below the shared ROSMAP row.
    for key,name,x in [('psychad','PsychAD',28),('seaad','SEA-AD',579)]:
        rect('A-'+key+'-card',x,524,513,216,'FFFFFF',RULE,8)
        image('A-'+key+'-logo',OLD/(key+'_logo.png'),x+24,536,34,34,'Existing official cohort logo')
        text('A-'+key+'-name',name,x+70,537,385,25,True)
        brain(key,x+28,577,220,123);umap(key,x+274,572,194,134)
        text('A-'+key+'-regions','DLPFC' if key=='psychad' else '10 regions',x+65,709,170,19,align='center',color=MUTED)
    classes=json.loads((OLD/'source_manifests/umap_manifest.json').read_text())['broad_class_display_mapping']
    labels=['Excitatory','Inhibitory','Astrocytes','Oligodendrocytes','OPCs','Microglia / immune','Vascular','Other glia']
    for k,(label,color) in enumerate(zip(labels,classes['colours'])):
        x=50+(k%4)*264;y=766+(k//4)*31
        ellipse(f'A-key-dot-{k}',x,y+5,12,12,color.lstrip('#'))
        text(f'A-key-name-{k}',label,x+21,y,239,17.8)
    # Model: named operations replace the marketing subtitle; modules remain fused.
    line('B-separator',[[28,836],[1092,836]],sw=1.2)
    text('B-letter','B',30,854,35,31,True)
    text('B-title','Model',77,854,650,30,True)
    rect('B-frame',37,907,844,244,'F1F7F5','287D72',12,1.8)
    points=[(116,987),(215,966),(290,1014),(249,1073),(142,1076)]
    for k in range(5):line(f'B-cell-edge-{k}',[list(points[k]),list(points[(k+1)%5])],'0072B2',1.7)
    for k,(x,y) in enumerate(points):
        ellipse(f'B-cell-{k}',x-14,y-14,28,28,'FFFFFF','0072B2',1.6)
        for j,hh in enumerate([8,13,10]):rect(f'B-profile-{k}-{j}',x-8+j*5,y+7-hh,3.5,hh,'0072B2')
    text('B-population-label','Population profiles',65,1110,278,19.2,align='center')
    text('B-ccc-label','Cell–cell communication',58,919,294,19.2,align='center')
    line('B-nucleus-axis',[[389,1058],[603,1058]],MUTED,1.2)
    for k in range(20):
        x=390+k*11;y=1054-62*math.exp(-((k-8)/4.9)**2)
        ellipse(f'B-nucleus-{k}',x-3,y-3,6,6,'83B1A7','287D72',.7)
    line('B-nucleus-profile',[[390+k*5.5,1054-65*math.exp(-((k/2-8)/4.9)**2)] for k in range(40)],'287D72',2)
    text('B-nuclei-label','Within-population\nnuclei',366,1080,254,19.2,align='center')
    center=[746,1007]
    for k in range(5):
        a=2*math.pi*k/5;v=[center[0]+63*math.cos(a),center[1]+63*math.sin(a)]
        line(f'B-assay-edge-{k}',[center,v],'B65E00',1.8)
        ellipse(f'B-assay-{k}',v[0]-8,v[1]-8,16,16,'FFFFFF','B65E00')
    ellipse('B-assay-hub',center[0]-15,center[1]-15,30,30,'FFF3E1','B65E00')
    text('B-assays-label','Assay profiles',632,1110,231,19.2,align='center')
    line('B-output',[[897,1018],[927,1018]],'287D72',2.2,True)
    text('B-outcomes','Cognition\nResilience\nDecline',940,978,149,21,True,align='center')
    text('B-conditioning','Pathology + donor information',219,1163,660,19,align='center',color=MUTED)
    # Untitled outputs; each semantic label appears once.
    line('C-separator',[[28,1213],[1092,1213]],sw=1.2)
    text('C-letter','C',30,1230,35,31,True)
    for j,label in enumerate(['Cell / gene contributions','Brain–blood links','Cognitive change']):
        x=93+j*343
        text(f'C-label-{j}',label,x,1230,315,20,align='center')
    # Tiny schematic charts, not empirical outputs.
    for k,v in enumerate([91,56,113,44]):rect(f'C-bar-{k}',125,1267+k*10,v,6,'6B9E92')
    line('C-bars-axis',[[124,1266],[124,1310],[309,1310]],MUTED,1.1)
    line('C-bridge-axis',[[467,1266],[467,1310],[652,1310]],MUTED,1.1)
    for k,(dx,dy) in enumerate([(14,28),(37,15),(61,23),(88,7),(112,15),(142,27),(161,10)]):ellipse(f'C-bridge-dot-{k}',470+dx,1268+dy,6,6,'CD8B4B')
    line('C-time-axis',[[811,1266],[811,1310],[996,1310]],MUTED,1.1)
    for k,col in enumerate(['7A9D91','6C8EAB','CD8B4B']):
        xy=[[823+i*34,1275+((i*7+k*11)%26)] for i in range(5)]
        line(f'C-history-{k}',xy,col,1.6)
        for j,(x,y) in enumerate(xy):ellipse(f'C-history-{k}-{j}',x-2.5,y-2.5,5,5,col)
    return {'width':WIDTH,'height':HEIGHT,'width_inches':7.25,'height_inches':7.25*HEIGHT/WIDTH,
            'panels':['A','B','C'],'nodes':nodes,'local_arrows':arrows,'asset_provenance':{'source_sha256':sources},
            'aria_label':'Merged ROSMAP brain and blood inputs, independent brain cohorts, model and readouts'}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[ROOT/'docs/manuscript/manuscript.docx',ROOT/'docs/manuscript/figure1_editable.pptx',ROOT/'docs/manuscript/figure1_framework_20261006.pptx']
    before={str(p):sha(p) for p in protected}
    spec=geometry();(OUT/'figure1.geometry.json').write_text(json.dumps(spec,indent=2)+'\n')
    template=(FIGURES/'figure1_framework.html').read_text()
    (OUT/'figure1.html').write_text(template.replace('{{svg}}',svg(spec)).replace('{{width_px}}',str(7.25*96)))
    subprocess.run([NODE,str(FIGURES/'render_figure1_html.mjs'),str(OUT/'figure1.html'),str(OUT),'7.25',str(spec['height_inches']),'9'],check=True)
    browser=json.loads((OUT/'figure1.browser.json').read_text())
    if browser['out_of_bounds'] or browser['text_overlaps']:raise ValueError({'bounds':browser['out_of_bounds'],'overlaps':browser['text_overlaps']})
    (OUT/'caption.txt').write_text(CAPTION+'\n');assert len(CAPTION.split())<=260
    pptx=OUT/'figure1_compact_20261007.pptx'
    export_geometry(spec,pptx,overwrite=True)
    after={str(p):sha(p) for p in protected};assert before==after
    (OUT/'prototype_readback.json').write_text(json.dumps({'protected':after,'source_images':spec['asset_provenance'],
        'caption_words':len(CAPTION.split()),'png_sha256':sha(OUT/'figure1.png'),'pptx_sha256':sha(pptx),'new_scientific_fits':0},indent=2)+'\n')
    print(json.dumps({'html':str(OUT/'figure1.html'),'pptx':str(pptx),'panels':spec['panels'],'protected_exact':True}))


if __name__=='__main__':main()
