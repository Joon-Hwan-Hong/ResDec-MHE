"""Stage distinct SEA-AD MEC and LEC labels sharing the existing atlas proxy."""
from __future__ import annotations
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'scripts/manuscript/figures'
WORK=ROOT/'.scratchpad/figure1_distinct_entorhinal_20261007'
NODE='/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node'
sys.path.insert(0,str(HERE))
from figure1_design import svg,validate_assets,required_assets,resolve_asset_directory
from export_figure1_pptx import export_geometry


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def refine_entorhinal_geometry(current):
    """Replace this label family with two separate site labels, idempotently."""
    spec=copy.deepcopy(current);lookup={n['id']:n for n in spec['nodes']}
    leader=next((lookup.get(f'A-seaad-region-{name}-leader') for name in ('EC','MEC','MEC-LEC')
                 if lookup.get(f'A-seaad-region-{name}-leader') is not None),None)
    if leader is None:raise ValueError('No existing SEA-AD entorhinal proxy leader')
    endpoint=copy.deepcopy(leader['points'][-1])
    family=('A-seaad-region-EC','A-seaad-region-MEC','A-seaad-region-LEC')
    spec['nodes']=[n for n in spec['nodes']if not any(n['id']==k or n['id'].startswith(k+'-')for k in family)]
    x=lookup['A-seaad-card']['x']+10
    for name,y in [('MEC',677),('LEC',702)]:
        ident=f'A-seaad-region-{name}';sx=x+43;sy=y+10
        spec['nodes'].append(dict(kind='path',id=ident+'-leader',
          points=[[sx,sy],[sx+10,sy],[sx+10,675],endpoint],fill=None,stroke='53616B',sw=1.1))
        spec['nodes'].append(dict(kind='ellipse',id=ident+'-endpoint',
          x=endpoint[0]-1.6,y=endpoint[1]-1.6,w=3.2,h=3.2,fill='AA3377',stroke='475159',sw=.5))
        spec['nodes'].append(dict(kind='text',id=ident,x=x,y=y,w=40,h=20.7,
          text=name,size=18,family='Arial',color='475159',bold=False,italic=False,align='right'))
    if len(spec['nodes'])!=len({n['id']for n in spec['nodes']}):raise ValueError('Duplicate anatomical label IDs')
    return spec


def refine_entorhinal_caption(original):
    old='SEA-AD EC includes medial and lateral entorhinal sites.'
    new='SEA-AD MEC and LEC denote distinct sampled regions sharing one entorhinal atlas proxy.'
    caption=original.replace(old,new)
    if new not in caption:caption=caption.replace('A/P indicate anterior/posterior.','A/P indicate anterior/posterior. '+new)
    definitions='MEC (medial entorhinal cortex), LEC (lateral entorhinal cortex),'
    if definitions not in caption:caption=caption.replace('EC (entorhinal cortex),','EC (entorhinal cortex), '+definitions)
    if caption.count(new)!=1 or caption.count(definitions)!=1:raise ValueError('Distinct site clarification must appear exactly once')
    if len(caption.split())>260:raise ValueError('Caption cap exceeded')
    return caption


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    geometry_path=HERE/'figure1_geometry.json';original=json.loads(geometry_path.read_text())
    spec=refine_entorhinal_geometry(original)
    assert refine_entorhinal_geometry(spec)==spec
    changed=('A-seaad-region-EC','A-seaad-region-MEC','A-seaad-region-LEC')
    before=[n for n in original['nodes']if not any(n['id']==k or n['id'].startswith(k+'-')for k in changed)]
    after=[n for n in spec['nodes']if not any(n['id']==k or n['id'].startswith(k+'-')for k in changed)]
    assert before==after
    asset_dir=resolve_asset_directory(spec=original);validate_assets(asset_dir,required_assets(spec))
    protected={str(ROOT/'docs/manuscript/manuscript.docx'):sha(ROOT/'docs/manuscript/manuscript.docx'),str(geometry_path):sha(geometry_path)}
    protected.update({str(p):sha(p)for p in (ROOT/'docs/manuscript').glob('figure1*.pptx')})
    protected.update({str(p):sha(p)for p in asset_dir.rglob('*')if p.is_file()})
    write_json(WORK/'figure1.geometry.json',spec)
    template=(HERE/'figure1_framework.html').read_text()
    (WORK/'figure1.html').write_text(template.replace('{{svg}}',svg(spec)).replace('{{width_px}}',str(spec['width_inches']*96)))
    subprocess.run([NODE,str(HERE/'render_figure1_html.mjs'),str(WORK/'figure1.html'),str(WORK),str(spec['width_inches']),str(spec['height_inches']),'9'],check=True)
    export_geometry(spec,WORK/'figure1_distinct_entorhinal_20261007.pptx',overwrite=True)
    for p,d in protected.items():assert sha(p)==d,p
    pub=json.loads((HERE/'publication_contract.json').read_text());oldcap=next(r['caption']for r in pub['figures']if r['key']=='figure1')
    caption=refine_entorhinal_caption(oldcap);assert refine_entorhinal_caption(caption)==caption
    write_json(WORK/'proposed_caption.json',dict(original_caption=oldcap,caption=caption,words=len(caption.split())))
    audit=dict(status='STAGED',scope='Distinct MEC and LEC label texts and leaders on one unchanged atlas proxy',
       producer=str(Path(__file__)),producer_sha256=sha(Path(__file__)),incoming_geometry_sha256=protected[str(geometry_path)],
       incoming_master_sha256=protected[str(ROOT/'docs/manuscript/manuscript.docx')],
       staged_png_sha256=sha(WORK/'figure1.png'),staged_geometry_sha256=sha(WORK/'figure1.geometry.json'),
       staged_pptx_sha256=sha(WORK/'figure1_distinct_entorhinal_20261007.pptx'),
       all_other_geometry_nodes_exact=True,all_source_pixels_meshes_camera_mapping_exact=True,
       SEAAD_sampled_regions=10,SEAAD_atlas_proxy_groups=9,shared_entorhinal_endpoint=endpoint_from(spec),
       geometry_and_caption_transforms_idempotent=True,caption_words=len(caption.split()),
       distinct_labels=['MEC','LEC'],total_nodes=len(spec['nodes']),scientific_runs=0)
    write_json(WORK/'stage_audit.json',audit);print(json.dumps(audit))


def endpoint_from(spec):
    return next(n['points'][-1]for n in spec['nodes']if n['id']=='A-seaad-region-MEC-leader')


if __name__=='__main__':main()
