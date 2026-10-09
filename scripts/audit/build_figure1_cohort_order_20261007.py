"""Stage SEA-AD left/PsychAD right with distinct MEC and LEC site labels.

Display translation only; no image pixels, meshes, scientific values or atlas
mappings change. Current card positions determine displacement, making the
transformation idempotent on already-refined geometry.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'scripts/manuscript/figures'
WORK=ROOT/'.scratchpad/figure1_cohort_swap_20261007'
NODE='/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node'
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT/'scripts/audit'))
from figure1_design import svg,validate_assets,required_assets,resolve_asset_directory
from export_figure1_pptx import export_geometry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def refine_geometry(current):
    """Translate complete cohort groups and normalize the shared EC label."""
    spec=copy.deepcopy(current)
    lookup={n['id']:n for n in spec['nodes']}
    cards={cohort:lookup[f'A-{cohort}-card'] for cohort in ('seaad','psychad')}
    left,right=sorted(n['x'] for n in cards.values())
    if left==right:raise ValueError('Independent cohort cards must have distinct positions')
    displacement={'seaad':left-cards['seaad']['x'],'psychad':right-cards['psychad']['x']}
    for node in spec['nodes']:
        for cohort,dx in displacement.items():
            if not node['id'].startswith(f'A-{cohort}-'):continue
            if 'x' in node:node['x']+=dx
            if 'points' in node:node['points']=[[x+dx,y] for x,y in node['points']]
            break
        old='A-seaad-region-MEC-LEC'
        if node['id']==old or node['id'].startswith(old+'-'):
            node['id']=node['id'].replace(old,'A-seaad-region-EC',1)
        if node['id']=='A-seaad-region-EC':
            right_edge=node['x']+node['w']
            node.update(text='EC',w=27,x=right_edge-27)
        if node['id']=='A-seaad-region-EC-leader':
            # A short horizontal stub distinguishes the leader from a slash
            # beside "EC". The bend continues to clear the A orientation mark.
            sx,sy=node['points'][0]
            endpoint=node['points'][-1]
            node['points']=[[sx,sy],[sx+10,sy],[sx+10,sy-27],endpoint]
    from build_figure1_distinct_entorhinal_20261007 import refine_entorhinal_geometry
    spec=refine_entorhinal_geometry(spec)
    if len({n['id'] for n in spec['nodes']})!=len(spec['nodes']):
        raise ValueError('Duplicate cohort geometry IDs')
    return spec,displacement


def refine_caption(original):
    """Keep the cohort order and EC clarification stable on repeated builds."""
    caption=original.replace('PsychAD supplies DLPFC and SEA-AD ten regional inputs.',
                            'SEA-AD supplies ten regional inputs and PsychAD supplies DLPFC.')
    caption=caption.replace('FI (frontoinsula), MEC/LEC (medial/lateral entorhinal cortex),','FI (frontoinsula),')
    from build_figure1_distinct_entorhinal_20261007 import refine_entorhinal_caption
    return refine_entorhinal_caption(caption)


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    source_path=HERE/'figure1_geometry.json';source=json.loads(source_path.read_text())
    spec,displacement=refine_geometry(source)
    repeated,second=refine_geometry(spec)
    if repeated!=spec or any(second.values()):raise ValueError('Cohort ordering transform is not idempotent')
    before={n['id']:n for n in source['nodes']}
    for node in spec['nodes']:
        if not node['id'].startswith(('A-seaad-','A-psychad-')):
            assert before[node['id']]==node
    source_assets=resolve_asset_directory(spec=source)
    validate_assets(source_assets,required_assets(spec))
    master=ROOT/'docs/manuscript/manuscript.docx'
    protected={str(master):sha(master),str(source_path):sha(source_path)}
    protected.update({str(p):sha(p) for p in (ROOT/'docs/manuscript').glob('figure1*.pptx')})
    protected.update({str(p):sha(p) for p in source_assets.rglob('*') if p.is_file()})
    write_json(WORK/'figure1.geometry.json',spec)
    template=(HERE/'figure1_framework.html').read_text()
    (WORK/'figure1.html').write_text(template.replace('{{svg}}',svg(spec)).replace('{{width_px}}',str(spec['width_inches']*96)))
    subprocess.run([NODE,str(HERE/'render_figure1_html.mjs'),str(WORK/'figure1.html'),str(WORK),
                    str(spec['width_inches']),str(spec['height_inches']),'9'],check=True)
    export_geometry(spec,WORK/'figure1_cohort_order_20261007.pptx',overwrite=True)
    for path,digest in protected.items():
        if sha(path)!=digest:raise ValueError(f'Protected source changed: {path}')
    publication=json.loads((HERE/'publication_contract.json').read_text())
    original=next(r['caption'] for r in publication['figures'] if r['key']=='figure1')
    caption=refine_caption(original)
    if refine_caption(caption)!=caption:raise ValueError('Caption transformation is not idempotent')
    write_json(WORK/'proposed_caption.json',dict(original_caption=original,caption=caption,
        words=len(caption.split()),scope='Cohort order and distinct entorhinal site decoding only'))
    audit=dict(status='STAGED',scope='Independent cohort order and short shared EC label only',
       producer=str(Path(__file__)),producer_sha256=sha(Path(__file__)),
       source_geometry=str(source_path),source_geometry_sha256=protected[str(source_path)],
       source_asset_directory=str(source_assets),source_asset_manifest_sha256=sha(source_assets/'asset_sources.json'),
       displacement=displacement,idempotence=dict(second_displacement=second,geometry_exact=True,
             total_nodes=len(spec['nodes']),unique_ids=len({n['id']for n in spec['nodes']})),
       preserved_noncohort_nodes_exact=True,caption_transform_idempotent=True,
       all_source_files_and_original_PPTX_exact=True,
       master_sha256=protected[str(master)],staged_geometry_sha256=sha(WORK/'figure1.geometry.json'),
       staged_png_sha256=sha(WORK/'figure1.png'),staged_pptx_sha256=sha(WORK/'figure1_cohort_order_20261007.pptx'),
       actual_SEAAD_sites=10,SEAAD_atlas_proxy_groups=9,
       entorhinal_definition='Distinct medial and lateral entorhinal sites share their existing atlas proxy and retain separate labels.',
       scientific_runs=0,mesh_image_pixels_coordinates_faces_camera_opacity_exact=True,
       visual_rules=['VIS-01','VIS-04','VIS-05','VIS-06','VIS-10'])
    write_json(WORK/'stage_audit.json',audit)
    print(json.dumps(audit))


if __name__=='__main__':main()
