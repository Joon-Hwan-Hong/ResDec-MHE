"""Publish the reviewed coloured/labelled Figure 1 without native Word edits.

The current geometry remains the normal render entrypoint. Old anatomy bundles,
author PowerPoints, empirical figures/data/contracts and scientific inputs are
preserved. This one-time publisher archives all prior reporting files first.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'scripts/manuscript/figures'
DEST = ROOT / 'outputs/canonical/manuscript_figures'
WORK = ROOT / '.scratchpad/word_repair_20261007/figure1'
OLD = DEST / 'framework_display/figure1_assets_medial_20261007'
NEW = DEST / 'framework_display/figure1_assets_region_labels_20261007'
ARCHIVE = DEST / 'archive_20261007_before_figure1_region_labels'
MASTER = ROOT / 'docs/manuscript/manuscript.docx'
MASTER_SHA = '7cddb96bfa1d7ab4a17ee7ab4ef74f11332e389b8925845c8734f924ed7e0368'
STAGE_PNG_SHA = 'bb1549bd32a6a32d9a23a90fb97cabcc46e4da82c053593c0bd519af2a301a35'
GEOMETRY_SHA = '2eaf80f335e30f201147c5f229838748b46974e597185d3ffcde116d752f7428'
DELIVERY = ROOT / 'docs/manuscript/figure1_region_labels_20261007.pptx'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts/audit'))
from figure1_design import validate_assets, required_assets
from figure1_html import render_framework
from export_figure1_pptx import export_geometry
from publish_reader_story_revision_20261007 import atomic, encoded


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rootpath(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def exact(pins):
    for path, expected in pins.items():
        if sha(path) != expected:
            raise ValueError(f'Protected input changed: {path}')


def refresh_producer_and_caption():
    """Refresh reviewed idempotence code and caption punctuation, preserving pixels."""
    original_journal=read(WORK/'publication_journal.json')
    if original_journal['status']!='complete':
        raise ValueError('Initial Figure1 publication did not complete')
    check=read(WORK/'producer_idempotence_validation.json')
    if check.get('status')!='PASS':
        raise ValueError('Repeated persistent-producer finalize has not passed')
    approved=read(WORK/'reviewed_caption.json')['caption']
    if len(approved.split())>260:raise ValueError('Caption cap exceeded')
    publication_path=HERE/'publication_contract.json';publication=read(publication_path)
    prior_publication=copy.deepcopy(publication)
    row=next(r for r in publication['figures'] if r['key']=='figure1')
    source_path=rootpath(row['panel_source_contracts']['A']['source_contract']);source=read(source_path)
    display_path=rootpath(source['display_data_file']);selector_path=HERE/'reader_revision_selection_20261007.json'
    registry_path=DEST/'panel_caption_source_map.json';prior_registry=read(registry_path)
    refinement_path=NEW/'source_manifests/region_colour_label_refinement_20261007.json'
    medial_path=NEW/'source_manifests/medial_anatomy_manifest.json'
    bundle_manifest=NEW/'asset_sources.json'
    corrective_archive=DEST/'archive_20261007_figure1_region_label_producer_correction'
    if corrective_archive.exists():raise FileExistsError('Producer correction archive exists; inspect journal')
    protected={str(MASTER):sha(MASTER),str(DEST/'figure1.png'):STAGE_PNG_SHA}
    for p in (ROOT/'docs/manuscript').glob('figure1*.pptx'):protected[str(p)]=sha(p)
    protected.update({str(p):sha(p) for p in OLD.rglob('*') if p.is_file()})
    for domain in ('main','supplementary'):
        for r in prior_registry[domain]:
            if r['key']=='figure1':continue
            for k in ('path','svg_path'):protected[str(rootpath(r[k]))]=sha(rootpath(r[k]))
            for panel in r['panel_source_contracts'].values():
                p=rootpath(panel['source_contract']);protected[str(p)]=sha(p)
                data=rootpath(read(p)['display_data_file']);protected[str(data)]=sha(data)
    targets=[HERE/'figure1_geometry.json',publication_path,source_path,display_path,selector_path,registry_path,
       refinement_path,medial_path,bundle_manifest,
       NEW/'source_scripts/build_figure1_region_labels_20261007.py',
       NEW/'source_scripts/publish_figure1_region_labels_20261007.py',
       *[DEST/name for name in ('figure1.html','figure1.svg','figure1.word-width.png','figure1.browser.json',
                               'figure1.html_provenance.json','figure1.geometry.json')]]
    incoming={str(p):sha(p) for p in targets}
    corrective_archive.mkdir()
    for p in targets:
        dest=corrective_archive/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest)
        if sha(dest)!=incoming[str(p)]:raise ValueError('Correction archive integrity failed')
    correction=dict(status='archived',archive=str(corrective_archive),protected_sha256=protected,
       before_sha256=incoming,previous_caption=row['caption'],caption=approved)
    correction_path=WORK/'producer_caption_correction_journal.json'
    atomic(correction_path,encoded(correction));exact(protected);exact(incoming)
    for filename in ('build_figure1_region_labels_20261007.py','publish_figure1_region_labels_20261007.py'):
        shutil.copyfile(ROOT/'scripts/audit'/filename,NEW/'source_scripts'/filename)
    shutil.copyfile(WORK/'producer_idempotence_validation.json',NEW/'source_manifests/producer_idempotence_validation.json')
    refinement=read(refinement_path)
    refinement.update(producer_sha256=sha(Path(__file__)),
       colour_asset_producer_sha256=sha(ROOT/'scripts/audit/build_figure1_region_labels_20261007.py'),
       producer_idempotence_check='source_manifests/producer_idempotence_validation.json',
       producer_idempotence_check_sha256=sha(NEW/'source_manifests/producer_idempotence_validation.json'))
    atomic(refinement_path,encoded(refinement))
    medial=read(medial_path);medial.update(producer_sha256=sha(Path(__file__)),current_display_refinement_sha256=sha(refinement_path))
    atomic(medial_path,encoded(medial))
    bundle=read(bundle_manifest);bundle['current_anatomy_display_record_sha256']=sha(refinement_path)
    bundle['curated_sources']=[dict(curated_path=str(p),sha256=sha(p)) for p in sorted(NEW.rglob('*'))
                              if p.is_file() and p.name!='asset_sources.json']
    atomic(bundle_manifest,encoded(bundle))
    geometry=read(HERE/'figure1_geometry.json');geometry['asset_provenance']=validate_assets(NEW,required_assets(geometry))
    atomic(HERE/'figure1_geometry.json',encoded(geometry))
    render_framework(DEST)
    exact(protected)
    provenance=read(DEST/'figure1.html_provenance.json');browser=read(DEST/'figure1.browser.json')
    exact(provenance['source_sha256']);atomic(display_path,encoded(read(DEST/'figure1.geometry.json')))
    previous_raw=copy.deepcopy(source['raw_producer_record'])
    source.update(caption=approved,published_caption=approved,source_caption=approved,caption_words=len(approved.split()),
       display_data_sha256=sha(display_path),source_inputs=provenance['source_sha256'],svg_sha256=sha(DEST/'figure1.svg'),
       raw_producer_record=dict(html_provenance=provenance,browser_report=browser),
       normalized_render_record=dict(caption=approved,source_inputs=provenance['source_sha256'],
           PNG_sha256=STAGE_PNG_SHA,SVG_sha256=sha(DEST/'figure1.svg'),size_inches=provenance['size_inches'],scientific_fits=0),
       producer_idempotence_and_caption_correction=dict(previous_raw_producer_record=previous_raw,
           previous_source_contract_sha256=incoming[str(source_path)],previous_caption=correction['previous_caption'],
           previous_reporting_archive=str(corrective_archive.relative_to(ROOT)),
           idempotence_check_sha256=sha(NEW/'source_manifests/producer_idempotence_validation.json'),
           PNG_and_all_existing_PPTX_exact=True))
    source['region_colour_label_refinement']['record_sha256']=sha(refinement_path)
    atomic(source_path,encoded(source))
    row['caption']=approved;row['sources']=sorted({*provenance['source_sha256'],str(display_path.relative_to(ROOT)),str(source_path.relative_to(ROOT))})
    for panel in row['panel_source_contracts'].values():
        panel['sources']=row['sources'];panel['figure_estimand_and_decoding']=approved
    digest=hashlib.sha256(approved.encode()).hexdigest()
    row['caption_editorial_override'].update(source_text=approved,source_text_sha256=digest,published_text=approved,published_text_sha256=digest)
    selector=read(selector_path);selector['source_files']['figure1_curated_assets']['sha256']=sha(bundle_manifest)
    atomic(selector_path,encoded(selector));publication['render_selection_contract']['sha256']=sha(selector_path)
    atomic(publication_path,encoded(publication))
    subprocess.run([sys.executable,str(HERE/'build_portfolio.py'),'--map-only'],check=True,cwd=ROOT)
    exact(protected)
    assert [r for r in read(publication_path)['figures'] if r['key']!='figure1']==[r for r in prior_publication['figures'] if r['key']!='figure1']
    final_registry=read(registry_path)
    for domain in ('main','supplementary'):
        for a,b in zip(prior_registry[domain],final_registry[domain],strict=True):
            if a['key']!='figure1' and a!=b:raise ValueError('Empirical registry row changed during producer correction')
    correction.update(status='complete',after_sha256={str(p):sha(p) for p in targets},
       normal_png_sha256=sha(DEST/'figure1.png'),source_contract_sha256=sha(source_path),
       display_data_sha256=sha(display_path),caption_words=len(approved.split()),
       source_input_count=len(provenance['source_sha256']),other_eleven_exact=True,scientific_fits=0)
    atomic(correction_path,encoded(correction))
    original_journal.update(caption=approved,caption_words=len(approved.split()),
       source_contract_sha256=sha(source_path),display_data_sha256=sha(display_path),
       latest_producer_caption_correction=str(correction_path.relative_to(ROOT)),
       after_reporting_sha256={str(p):sha(p) for p in targets})
    atomic(WORK/'publication_journal.json',encoded(original_journal))
    print(json.dumps({k:correction[k] for k in ('status','normal_png_sha256','source_contract_sha256','display_data_sha256','caption_words','other_eleven_exact')}))


def main():
    if sha(MASTER) != MASTER_SHA or sha(WORK/'figure1.png') != STAGE_PNG_SHA or sha(WORK/'figure1.geometry.json') != GEOMETRY_SHA:
        raise ValueError('Master or independently reviewed Figure1 candidate changed')
    if NEW.exists() or ARCHIVE.exists() or DELIVERY.exists():
        raise FileExistsError('One-time publication destination/archive/delivery exists; inspect journal before recovery')
    approved=read(WORK/'reviewed_caption.json')['caption']
    if len(approved.split()) > 260:
        raise ValueError('Approved Figure1 caption exceeds author cap')
    publication_path=HERE/'publication_contract.json'
    publication=read(publication_path)
    prior_publication=copy.deepcopy(publication)
    row=next(r for r in publication['figures'] if r['key']=='figure1')
    old_caption=row['caption']
    source_path=rootpath(row['panel_source_contracts']['A']['source_contract'])
    prior_source=read(source_path)
    display_path=rootpath(prior_source['display_data_file'])
    selector_path=HERE/'reader_revision_selection_20261007.json'
    prior_selector=read(selector_path)
    current_map_path=DEST/'panel_caption_source_map.json'
    prior_map=read(current_map_path)
    targets=[HERE/'figure1_geometry.json',publication_path,source_path,display_path,selector_path,current_map_path,
             *[DEST/name for name in ('figure1.html','figure1.svg','figure1.png','figure1.word-width.png',
                                     'figure1.browser.json','figure1.html_provenance.json','figure1.geometry.json')]]
    protected={str(MASTER):MASTER_SHA}
    for p in [ROOT/'docs/manuscript/supplementary_tables.xlsx',ROOT/'docs/manuscript/references.ris',
              *sorted((ROOT/'docs/manuscript').glob('figure1*.pptx'))]:
        if p.exists():protected[str(p)]=sha(p)
    for p in OLD.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    for domain in ('main','supplementary'):
        for other in prior_map[domain]:
            if other['key']=='figure1':continue
            for key in ('path','svg_path'):
                protected[str(rootpath(other[key]))]=sha(rootpath(other[key]))
            for panel in other['panel_source_contracts'].values():
                p=rootpath(panel['source_contract']);protected[str(p)]=sha(p)
                data=rootpath(read(p)['display_data_file']);protected[str(data)]=sha(data)
    incoming={str(p):sha(p) for p in targets}
    ARCHIVE.mkdir()
    for p in targets:
        backup=ARCHIVE/p.relative_to(ROOT);backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,backup)
        if sha(backup)!=incoming[str(p)]:raise ValueError('Figure1 archive bytes changed')
    journal=dict(status='archived',master_sha256=MASTER_SHA,archive=str(ARCHIVE),
                 prior_reporting_sha256=incoming,protected_sha256=protected,steps=[])
    journal_path=WORK/'publication_journal.json'
    atomic(journal_path,encoded(journal))
    exact(incoming);exact(protected)

    # Retain all upstream curated files, including original meshes and earlier
    # source audits. Current displays and their current record are explicit.
    shutil.copytree(OLD,NEW)
    medial_path=NEW/'source_manifests/medial_anatomy_manifest.json'
    shutil.copyfile(medial_path,NEW/'source_manifests/historical_neutral_medial_anatomy_manifest_20261007.json')
    medial=read(medial_path)
    palette=read(WORK/'region_label_audit.json')['palette']
    group={41:'PFC',64:'PFC',65:'PFC',45:'AG',68:'AG',52:'MTG',43:'EC',75:'HIP',78:'TH',70:'FI',46:'ITG',67:'STG',58:'V1C'}
    for slug in ('rosmap','seaad','psychad'):
        for suffix in ('png','plotly.json'):
            src=(WORK/'assets' if suffix=='png' else WORK/'anatomy')/f'{slug}_anatomy_medial.{suffix}'
            shutil.copyfile(src,NEW/src.name)
        shutil.copyfile(WORK/'anatomy'/f'{slug}_anatomy_medial.html',NEW/'viewers'/f'{slug}_anatomy_medial.html')
        record=next(e for e in medial['exports'] if e['cohort']==slug)
        tree=ET.parse(WORK/'anatomy'/f'{slug}_anatomy_medial_full.svg')
        x,y,x2,y2=record['crop_box_exact'];root=tree.getroot()
        root.set('viewBox',' '.join(str(v/2) for v in (x,y,x2-x,y2-y)))
        root.set('width',str((x2-x)/2));root.set('height',str((y2-y)/2))
        tree.write(NEW/f'{slug}_anatomy_medial.svg',encoding='utf-8',xml_declaration=True)
        record.update(png=str(NEW/f'{slug}_anatomy_medial.png'),png_sha256=sha(NEW/f'{slug}_anatomy_medial.png'),
                      svg=str(NEW/f'{slug}_anatomy_medial.svg'),svg_sha256=sha(NEW/f'{slug}_anatomy_medial.svg'))
    for view in medial['views']:
        slug=view['cohort'].lower().replace('-','');view['stem']=str(NEW/f'{slug}_anatomy_medial')
        for region in view['regions']:
            region['colour']=palette[group[region['labels'][0]]]
        for region in view['display_groups']:
            region['colour']=palette[group[region['labels'][0]]]
        view.update(html_sha256=sha(NEW/'viewers'/f'{slug}_anatomy_medial.html'),
                    plotly_json_sha256=sha(NEW/f'{slug}_anatomy_medial.plotly.json'))
    (NEW/'source_scripts').mkdir(exist_ok=True)
    for src in (ROOT/'scripts/audit/build_figure1_region_labels_20261007.py',ROOT/'scripts/audit/render_medial_anatomy_assets_20261007.mjs',Path(__file__)):
        shutil.copyfile(src,NEW/'source_scripts'/src.name)
    for name in ('scene_audit.json','medial_anatomy_browser.json'):
        shutil.copyfile(WORK/'anatomy'/name,NEW/'source_manifests'/('region_labels_'+name))
    for name in ('region_label_audit.json','colour_vision_audit.json'):
        shutil.copyfile(WORK/name,NEW/'source_manifests'/('reviewed_stage_'+name))
    labels=read(WORK/'region_label_audit.json')['labels']
    spec=copy.deepcopy(read(WORK/'figure1.geometry.json'))
    geometry_fragment=[n for n in spec['nodes'] if '-region-' in n['id']]
    refinement=dict(scope='Current categorical region colours and native short labels; medial cutaway projection',
       historical_neutral_manifest='source_manifests/historical_neutral_medial_anatomy_manifest_20261007.json',
       palette=palette,labels=labels,current_native_region_geometry=geometry_fragment,
       preserved_source_geometry='All original mesh vertices/faces, hemisphere selection, camera, opacity, projected contours and crop remain exact.',
       orientation_annotation_only='A/P moved into the lower margin to clear regional leaders',
       source_anatomy_dictionary='Source-defined sampling labels; MEC/LEC share their original entorhinal atlas proxy.',
       colour_accessibility='Short labels, leaders and parcel boundaries redundantly identify every category; recorded CVD simulations expose convergent pairs.',
       current_asset_sha256={str(NEW/f'{slug}_anatomy_medial.{suffix}'):sha(NEW/f'{slug}_anatomy_medial.{suffix}')
           for slug in ('rosmap','seaad','psychad') for suffix in ('png','svg','plotly.json')},
       producer=str(Path(__file__)),producer_sha256=sha(Path(__file__)),scientific_fits=0)
    refinement['colour_asset_producer']=str(ROOT/'scripts/audit/build_figure1_region_labels_20261007.py')
    refinement['colour_asset_producer_sha256']=sha(ROOT/'scripts/audit/build_figure1_region_labels_20261007.py')
    if refinement['colour_asset_producer_sha256']!=sha(WORK/'stage_region_colour_labels.py'):
        raise ValueError('Persistent colour producer differs from reviewed stage code')
    refinement_path=NEW/'source_manifests/region_colour_label_refinement_20261007.json'
    atomic(refinement_path,encoded(refinement))
    medial['palette']=dict(region_categories=palette,context='#D7DDE1',boundaries='#475159',
       meaning='Categorical colours identify sampled anatomical proxy groups. Labels/leader lines independently identify regions; no effect or result is encoded.',
       context_opacity=.16,cortical_opacity=.48,deep_opacity=.86,outer_outline_canvas_px=6.5,parcel_outline_canvas_px=2.8)
    medial['current_display_refinement']=str(refinement_path)
    medial['current_display_refinement_sha256']=sha(refinement_path)
    medial['producer']=str(Path(__file__));medial['producer_sha256']=sha(Path(__file__))
    atomic(medial_path,encoded(medial))
    source=read(NEW/'asset_sources.json')
    source.update(schema='region-colour-label-medial-three-panel-20261007',
       anatomy_colour_scope='Categorical region colours identify broad sampled anatomical proxies. Native abbreviations and leaders decode each group; cell classes have their separate UMAP key.',
       current_anatomy_display_record=str(refinement_path),current_anatomy_display_record_sha256=sha(refinement_path),
       historical_upstream_bundle=str(OLD),region_palette=palette)
    for entry in source['assets']:
        filename=entry['filename'];entry['upstream_original_path']=entry['original_path'];entry['original_path']=str(NEW/filename)
        entry['sha256']=sha(NEW/filename)
        if entry['id'].endswith('-brain'):
            entry['role']='Coloured original right-hemisphere atlas proxies in medial cutaway projection; native labels/leader lines in Figure1 geometry'
    source['curated_sources']=[dict(curated_path=str(p),sha256=sha(p))
        for p in sorted(NEW.rglob('*')) if p.is_file() and p.name!='asset_sources.json']
    atomic(NEW/'asset_sources.json',encoded(source))
    for n in spec['nodes']:
        if n['kind']=='image':
            filename=Path(n['path']).name;n['path']=str(NEW/filename);n['sha256']=sha(NEW/filename)
            if n['id'].endswith('-brain'):
                slug=n['id'].split('-')[1];n['viewer']=f'viewers/{slug}_anatomy_medial.html';n['viewer_path']=str(NEW/n['viewer'])
    spec['asset_directory']=str(NEW.relative_to(ROOT));spec['asset_provenance']=validate_assets(NEW,required_assets(spec))
    atomic(HERE/'figure1_geometry.json',encoded(spec))
    journal['status']='source_geometry_published';atomic(journal_path,encoded(journal))
    exact(protected)
    render_framework(DEST)
    if sha(DEST/'figure1.png')!=STAGE_PNG_SHA:
        raise ValueError('Normal published render pixels/PNG metadata differ from reviewed candidate')
    export_geometry(read(HERE/'figure1_geometry.json'),DELIVERY,overwrite=False)
    provenance=read(DEST/'figure1.html_provenance.json');browser=read(DEST/'figure1.browser.json')
    exact(provenance['source_sha256']);exact(protected)
    atomic(display_path,encoded(read(DEST/'figure1.geometry.json')))
    revised=copy.deepcopy(prior_source)
    historical={k:revised.pop(k) for k in ('raw_producer_record','normalized_render_record','metadata_only_correction') if k in revised}
    revised.update(caption=approved,published_caption=approved,caption_words=len(approved.split()),
       source_caption=approved,source_inputs=provenance['source_sha256'],display_data_sha256=sha(display_path),
       png_sha256=sha(DEST/'figure1.png'),svg_sha256=sha(DEST/'figure1.svg'),
       raw_producer_record=dict(html_provenance=provenance,browser_report=browser),
       normalized_render_record=dict(caption=approved,source_inputs=provenance['source_sha256'],
           PNG_sha256=sha(DEST/'figure1.png'),SVG_sha256=sha(DEST/'figure1.svg'),
           size_inches=provenance['size_inches'],scientific_fits=0),
       region_colour_label_refinement=dict(record=str(refinement_path.relative_to(ROOT)),record_sha256=sha(refinement_path),
           previous_source_contract_sha256=incoming[str(source_path)],previous_caption=old_caption,
           previous_reporting_archive=str(ARCHIVE.relative_to(ROOT))),
       historical_reporting_records=historical)
    atomic(source_path,encoded(revised))
    row['caption']=approved
    row['sources']=sorted({*provenance['source_sha256'],str(display_path.relative_to(ROOT)),str(source_path.relative_to(ROOT))})
    for panel in row['panel_source_contracts'].values():
        panel['sources']=row['sources']
        if 'figure_estimand_and_decoding' in panel:
            panel['figure_estimand_and_decoding']=approved
    row['caption_editorial_override']=dict(source_text=approved,source_text_sha256=hashlib.sha256(approved.encode()).hexdigest(),
       published_text=approved,published_text_sha256=hashlib.sha256(approved.encode()).hexdigest(),
       reason='Current source-native caption decodes reviewed region colours and labels; original caption is preserved in archive and source refinement record.')
    selection=copy.deepcopy(prior_selector)
    selection['source_files']['figure1_curated_assets']=dict(path=str((NEW/'asset_sources.json').relative_to(ROOT)),sha256=sha(NEW/'asset_sources.json'))
    atomic(selector_path,encoded(selection))
    publication['render_selection_contract']['sha256']=sha(selector_path)
    atomic(publication_path,encoded(publication))
    journal['status']='current_figure_contract_published';atomic(journal_path,encoded(journal))
    subprocess.run([sys.executable,str(HERE/'build_portfolio.py'),'--map-only'],check=True,cwd=ROOT)
    exact(protected)
    final_publication=read(publication_path)
    assert [r for r in final_publication['figures'] if r['key']!='figure1']==[r for r in prior_publication['figures'] if r['key']!='figure1']
    final_map=read(current_map_path)
    for domain in ('main','supplementary'):
        for oldrow,newrow in zip(prior_map[domain],final_map[domain],strict=True):
            if oldrow['key']!='figure1' and oldrow!=newrow:
                raise ValueError(f'Unchanged empirical registry row changed: {oldrow["key"]}')
    assert read(source_path)['display_data_sha256']==sha(display_path)
    journal.update(status='complete',new_bundle=str(NEW),new_powerpoint=str(DELIVERY),
       after_reporting_sha256={str(p):sha(p) for p in targets},
       figure1_sha256=sha(DEST/'figure1.png'),powerpoint_sha256=sha(DELIVERY),
       source_contract_sha256=sha(source_path),display_data_sha256=sha(display_path),
       caption=approved,caption_words=len(approved.split()),other_eleven_figures_data_contracts_captions_exact=True,
       manuscript_word_untouched=True,scientific_fits=0)
    atomic(journal_path,encoded(journal))
    print(json.dumps({k:journal[k] for k in ('status','figure1_sha256','powerpoint_sha256','source_contract_sha256',
                                            'display_data_sha256','caption_words','other_eleven_figures_data_contracts_captions_exact')}))


if __name__=='__main__':
    if sys.argv[1:]==['--refresh-producer-and-caption']:
        refresh_producer_and_caption()
    elif sys.argv[1:]:
        raise ValueError('Unknown publisher arguments')
    else:
        main()
