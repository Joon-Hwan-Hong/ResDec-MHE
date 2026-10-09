"""Stage coloured medial anatomy and editable short region labels only.

No canonical or manuscript writes. No atlas remapping, meshes, or science runs.
The current saved scene mesh coordinates/camera and union crop remain exact.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import plotly.graph_objects as go
from PIL import Image

ROOT = Path('/host/milan/tank/Joon/proj_ml_snrna')
WORK = ROOT / '.scratchpad/word_repair_20261007/figure1'
ANATOMY = WORK / 'anatomy'
ASSETS = WORK / 'assets'
OLD = ROOT / 'outputs/canonical/manuscript_figures/framework_display/figure1_assets_medial_20261007'
HERE = ROOT / 'scripts/manuscript/figures'
NODE = '/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node'
sys.path.insert(0, str(HERE))
from figure1_design import svg, required_assets, validate_assets
from export_figure1_pptx import export_geometry

# Tol categorical colours, with a dark neutral category for thalamus. Leaders
# and abbreviations retain the region identity without colour discrimination.
PALETTE = {'PFC': '#4477AA', 'AG': '#228833', 'MTG': '#66CCEE',
           'EC': '#AA3377', 'HIP': '#EE7733', 'TH': '#475159',
           'FI': '#CCBB44', 'ITG': '#EE99AA', 'STG': '#332288',
           'V1C': '#44AA99'}
LABEL_GROUP = {41:'PFC', 64:'PFC', 65:'PFC', 45:'AG', 68:'AG',
               52:'MTG', 43:'EC', 75:'HIP', 78:'TH', 70:'FI',
               46:'ITG', 67:'STG', 58:'V1C'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def load_module(path):
    s=importlib.util.spec_from_file_location('old_medial_builder', path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def stage_scenes():
    ANATOMY.mkdir(parents=True, exist_ok=True)
    builder=load_module(ROOT/'scripts/audit/build_medial_anatomy_assets_20261007.py')
    manifest=json.loads((OLD/'source_manifests/medial_anatomy_manifest.json').read_text())
    catalogue={r['voxel_label']:r for r in json.loads((OLD/'source_manifests/atlas_catalogue.json').read_text())}
    unchanged=[]
    for view in manifest['views']:
        slug=view['cohort'].lower().replace('-','')
        old_path=OLD/f'{slug}_anatomy_medial.plotly.json'
        old=json.loads(old_path.read_text())
        spec=copy.deepcopy(old)
        # Orientation letters move below the labelled anatomical coverage;
        # no camera, mesh, or projected parcel outline changes.
        for annotation in spec['layout']['scene']['annotations']:
            annotation['z']=-58
            annotation['y']=65 if annotation['text']=='A' else -104
        roi_colours={view['cohort']+': '+catalogue[label]['name']:PALETTE[LABEL_GROUP[label]]
                     for region in view['regions'] for label in region['labels']}
        # The saved trace name starts with the original specimen site, not cohort.
        for trace in spec['data']:
            if trace['type']!='mesh3d' or trace['name']=='Right-hemisphere context':
                continue
            atlas_name=trace['name'].split(': ',1)[1]
            label=next(k for k,r in catalogue.items() if r['name']==atlas_name)
            trace['color']=PALETTE[LABEL_GROUP[label]]
        for a,b in zip(old['data'],spec['data']):
            assert {k:v for k,v in a.items() if k!='color'}=={k:v for k,v in b.items() if k!='color'}
        comparable=copy.deepcopy(spec['layout'])
        comparable['scene']['annotations']=old['layout']['scene']['annotations']
        assert old['layout']==comparable
        fig=go.Figure(spec)
        stem=ANATOMY/f'{slug}_anatomy_medial'
        fig.write_json(stem.with_suffix('.plotly.json'))
        stem.with_suffix('.html').write_text(builder.viewer_html(fig))
        unchanged.append(dict(cohort=view['cohort'],old_scene_sha256=sha(old_path),
                              new_scene_sha256=sha(stem.with_suffix('.plotly.json')),
                              mesh_coordinates_faces_camera_opacity_boundary_exact=True))
    shutil.copyfile(OLD/'viewers/plotly.min.js',ANATOMY/'plotly.min.js')
    write_json(ANATOMY/'scene_audit.json',dict(scope='Only ROI category colour changed',palette=PALETTE,
         preserved=unchanged, geometry_source=str(OLD/'source_manifests/medial_anatomy_manifest.json')))


def finalize():
    manifest=json.loads((OLD/'source_manifests/medial_anatomy_manifest.json').read_text())
    exports={e['cohort']:e for e in manifest['exports']}
    ASSETS.mkdir(parents=True,exist_ok=True)
    source=copy.deepcopy(json.loads((OLD/'asset_sources.json').read_text()))
    for entry in source['assets']:
        shutil.copyfile(OLD/entry['filename'], ASSETS/entry['filename'])
    spec=copy.deepcopy(json.loads((HERE/'figure1_geometry.json').read_text()))
    # The current canonical geometry may already contain this refinement.
    # Replace this producer's annotation family before adding its 48 nodes.
    # Other labels, paths and author geometry remain untouched.
    spec['nodes']=[n for n in spec['nodes']
                   if not any(n['id'].startswith(f'A-{cohort}-region-')
                              for cohort in ('rosmap','seaad','psychad'))]
    lookup={n['id']:n for n in spec['nodes']}
    for key in ('rosmap','seaad','psychad'):
        full=Image.open(ANATOMY/f'{key}_anatomy_medial_full.png').convert('RGBA')
        full.crop(exports[key]['crop_box_exact']).save(ASSETS/f'{key}_anatomy_medial.png',dpi=(600,600))
        n=lookup[f'A-{key}-brain']
        n.update(path=str(ASSETS/Path(n['path']).name),sha256=sha(ASSETS/Path(n['path']).name),
                 role='Coloured original right-hemisphere atlas proxies in medial cutaway projection')
        n.pop('viewer_path',None);n.pop('viewer',None)
        entry=next(a for a in source['assets'] if a['id']==n['id'])
        entry.update(sha256=n['sha256'],role=n['role'],original_path=n['path'])
    # Other images remain byte-exact, with their staged path explicit.
    for n in spec['nodes']:
        if n['kind']=='image':n['path']=str(ASSETS/Path(n['path']).name)
    # Fixed orthographic source projection obtained from the vector A/P export:
    # canvas X = 414.0 - 1.992*y; canvas Y = 291.6 - 1.992*z.
    # Existing crop is at 2x canvas resolution. Source centroids supply targets.
    catalogue={r['voxel_label']:r for r in json.loads((OLD/'source_manifests/atlas_catalogue.json').read_text())}
    labels={
      'rosmap':[("PFC",[41,64,65],-1,137,36,'left'),
                ("TH",[78],3,173,30,'left'),
                ("HC",[75],3,204,31,'left'),
                ("EC",[43],3,235,30,'left'),
                ("AG",[45,68],242,133,38,'right'),
                ("MTC",[52],242,209,44,'right')],
      'seaad':[("DFC",[65],8,596,43,'left'),
               ("FI",[70],27,631,23,'left'),
               ("HIP",[75],10,654,40,'left'),
               ("MEC",[43],10,677,40,'left'),
               ("LEC",[43],10,702,40,'left'),
               ("AnG",[45],228,601,40,'right'),
               ("V1C",[58],228,628,40,'right'),
               ("STG",[67],228,653,40,'right'),
               ("MTG",[52],228,676,40,'right'),
               ("ITG",[46],228,700,40,'right')],
      'psychad':[("DLPFC",[41,64,65],-4,612,70,'left')],
    }
    lookup['A-psychad-regions'].update(text='')
    label_records=[]
    for cohort,rows in labels.items():
        n=lookup[f'A-{cohort}-brain']
        crop=exports[cohort]['crop_box_exact']
        scale=n['w']/(crop[2]-crop[0])
        for abbreviation,ids,x,y,w,side in rows:
            # Labels follow their cohort's current card, including reordered
            # cards. The table stores local x offsets, never old global slots.
            x+=lookup[f'A-{cohort}-card']['x']
            centers=[catalogue[k]['centroid_world_mm'] for k in ids]
            yy=sum(c[1] for c in centers)/len(centers)
            zz=sum(c[2] for c in centers)/len(centers)
            tx=n['x']+(2*(414.0-1.992*yy)-crop[0])*scale
            ty=n['y']+(2*(291.6-1.992*zz)-crop[1])*scale
            start_x=x+w+3 if side=='left' else x-3
            start_y=y+10
            ident=f'A-{cohort}-region-{abbreviation.replace("/","-")}'
            leader_points=[[start_x,start_y],[tx,ty]]
            if cohort=='seaad' and abbreviation in ('MEC','LEC'):
                # Route around the nearby anterior orientation letter.
                leader_points=[[start_x,start_y],[start_x+10,start_y],
                               [start_x+10,675],[tx,ty]]
            # A simple leader has no arrowhead, bus, additional result or title.
            spec['nodes'].append(dict(kind='path',id=ident+'-leader',
              points=leader_points,fill=None,stroke='53616B',sw=1.1))
            spec['nodes'].append(dict(kind='ellipse',id=ident+'-endpoint',
              x=tx-1.6,y=ty-1.6,w=3.2,h=3.2,fill=PALETTE[LABEL_GROUP[ids[0]]].lstrip('#'),stroke='475159',sw=.5))
            spec['nodes'].append(dict(kind='text',id=ident,x=x,y=y,w=w,h=20.7,
              text=abbreviation,size=18,family='Arial',color='475159',bold=False,italic=False,
              align='right' if side=='left' else 'left'))
            label_records.append(dict(cohort=cohort,abbreviation=abbreviation,
              atlas_labels=ids,atlas_names=[catalogue[k]['name'] for k in ids],
              label_bbox=[x,y,w,20.7],leader_endpoint=[tx,ty],leader_points=leader_points,
              source_centroids=centers))
    source['anatomy_colour_scope']='Categorical region colours identify broad sampled anatomical proxies. Cell classes retain their separately labelled UMAP key.'
    source['staged_visual_revision']='Restore categorical anatomy colours and add editable region abbreviations/leaders; source geometry and camera exact.'
    source['region_palette']=PALETTE
    source['curated_sources']=[dict(curated_path=str(p),sha256=sha(p))
        for p in sorted(ASSETS.iterdir()) if p.is_file() and p.name!='asset_sources.json']
    write_json(ASSETS/'asset_sources.json',source)
    spec['asset_directory']=str(ASSETS.relative_to(ROOT))
    spec['asset_provenance']=validate_assets(ASSETS,required_assets(spec))
    write_json(WORK/'figure1.geometry.json',spec)
    template=(HERE/'figure1_framework.html').read_text()
    (WORK/'figure1.html').write_text(template.replace('{{svg}}',svg(spec)).replace('{{width_px}}',str(spec['width_inches']*96)))
    subprocess.run([NODE,str(HERE/'render_figure1_html.mjs'),str(WORK/'figure1.html'),str(WORK),str(spec['width_inches']),str(spec['height_inches']),'9'],check=True)
    export_geometry(spec,WORK/'figure1_colour_labels_editable.pptx',overwrite=True)
    write_json(WORK/'region_label_audit.json',dict(scope='Staged display-only candidate; master/canonical untouched',
       palette=PALETTE,labels=label_records,source_manifest=str(OLD/'source_manifests/medial_anatomy_manifest.json'),
       source_manifest_sha256=sha(OLD/'source_manifests/medial_anatomy_manifest.json'),
       atlas_catalogue_sha256=sha(OLD/'source_manifests/atlas_catalogue.json'),
       rules=['VIS-04','VIS-05','VIS-06','VIS-10'],
       label_basis='Existing original sampled-site names; PFC groups source BA9/BA10; MEC/LEC remain separate sites sharing EC proxy. CaH not present in sources.',
       hemisphere='Medial hemisphere cutaway/projection, not a literal midsagittal MRI slice',
       png_sha256=sha(WORK/'figure1.png'),pptx_sha256=sha(WORK/'figure1_colour_labels_editable.pptx'),
       geometry_sha256=sha(WORK/'figure1.geometry.json'),source_meshes_cameras_opacities_exact=True,science_runs=0))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--finalize':finalize()
    else:stage_scenes()
