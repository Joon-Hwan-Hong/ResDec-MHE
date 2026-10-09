"""Publish the reviewed Figure1 cohort order and shared EC display label only."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'scripts/manuscript/figures'
DEST=ROOT/'outputs/canonical/manuscript_figures'
WORK=ROOT/'.scratchpad/figure1_cohort_swap_20261007'
OLD=DEST/'framework_display/figure1_assets_region_labels_20261007'
NEW=DEST/'framework_display/figure1_assets_cohort_order_20261007'
ARCHIVE=DEST/'archive_20261007_before_figure1_cohort_order'
MASTER=ROOT/'docs/manuscript/manuscript.docx'
MASTER_SHA='844ac234aac7ba8da0f39bd386e808ffa20a61945b5b78b640abcc74b40fc11f'
PNG_SHA='a11b39dfd9beb5dd010cd6d6aa0270f0022d28c863b55f27b5e9e15065e5031d'
GEOMETRY_SHA='94a1351c7c27981faa19b7c79f06f45f7664be4c86f33c5826cf803e2dd8d794'
DELIVERY=ROOT/'docs/manuscript/figure1_cohort_order_20261007.pptx'
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'scripts/audit'))
from figure1_design import validate_assets,required_assets
from figure1_html import render_framework
from export_figure1_pptx import export_geometry
from publish_reader_story_revision_20261007 import atomic,encoded
from build_figure1_cohort_order_20261007 import refine_geometry


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def full(path):
    p=Path(path);return p if p.is_absolute() else ROOT/p
def exact(pins):
    for p,d in pins.items():
        if sha(p)!=d:raise ValueError(f'Protected file changed: {p}')


def refresh_builder_sourcepins():
    """Publish the reviewed caption-idempotence code without changing display pixels."""
    from build_figure1_cohort_order_20261007 import refine_caption
    approved=read(WORK/'reviewed_caption.json')['caption']
    assert refine_caption(approved)==refine_caption(refine_caption(approved))==approved
    assert len(approved.split())==240
    publication_path=HERE/'publication_contract.json';publication=read(publication_path)
    row=next(r for r in publication['figures']if r['key']=='figure1')
    source_path=full(row['panel_source_contracts']['A']['source_contract']);source=read(source_path)
    display_path=full(source['display_data_file']);selector_path=HERE/'reader_revision_selection_20261007.json'
    registry_path=DEST/'panel_caption_source_map.json';candidate_path=DEST/'biological_story_candidate_contract.json'
    record_path=NEW/'source_manifests/cohort_order_refinement_20261007.json';manifest_path=NEW/'asset_sources.json'
    archive=DEST/'archive_20261007_figure1_cohort_caption_builder'
    if archive.exists():raise FileExistsError('Caption-builder archive exists; inspect journal')
    protected={str(MASTER):sha(MASTER),str(DEST/'figure1.png'):PNG_SHA}
    protected.update({str(p):sha(p)for p in (ROOT/'docs/manuscript').glob('figure1*.pptx')})
    initial=read(WORK/'publication_journal.json')
    protected.update({p:d for p,d in initial['protected_sha256'].items()if p!=str(MASTER)})
    targets=[HERE/'figure1_geometry.json',publication_path,source_path,display_path,selector_path,registry_path,candidate_path,
       record_path,manifest_path,NEW/'source_scripts/build_figure1_cohort_order_20261007.py',
       NEW/'source_scripts/publish_figure1_cohort_order_20261007.py',
       *[DEST/n for n in ('figure1.html','figure1.svg','figure1.word-width.png','figure1.browser.json',
                         'figure1.html_provenance.json','figure1.geometry.json')]]
    incoming={str(p):sha(p)for p in targets};archive.mkdir()
    for p in targets:
        b=archive/p.relative_to(ROOT);b.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,b)
        assert sha(b)==incoming[str(p)]
    exact(protected);exact(incoming)
    for name in ('build_figure1_cohort_order_20261007.py','publish_figure1_cohort_order_20261007.py'):
        shutil.copyfile(ROOT/'scripts/audit'/name,NEW/'source_scripts'/name)
    record=read(record_path);record.update(producer_sha256=sha(ROOT/'scripts/audit/build_figure1_cohort_order_20261007.py'),
       caption_idempotence=dict(exact_two_applications=True,caption_sha256=hashlib.sha256(approved.encode()).hexdigest(),words=240))
    atomic(record_path,encoded(record))
    manifest=read(manifest_path);manifest['current_anatomy_display_record_sha256']=sha(record_path)
    manifest['curated_sources']=[dict(curated_path=str(p),sha256=sha(p))for p in sorted(NEW.rglob('*'))if p.is_file()and p.name!='asset_sources.json']
    atomic(manifest_path,encoded(manifest))
    spec=read(HERE/'figure1_geometry.json');spec['asset_provenance']=validate_assets(NEW,required_assets(spec));atomic(HERE/'figure1_geometry.json',encoded(spec))
    render_framework(DEST);exact(protected)
    provenance=read(DEST/'figure1.html_provenance.json');browser=read(DEST/'figure1.browser.json');exact(provenance['source_sha256'])
    atomic(display_path,encoded(read(DEST/'figure1.geometry.json')))
    source['cohort_caption_builder_idempotence']=dict(previous_raw_producer_record=source['raw_producer_record'],
       previous_normalized_render_record=source['normalized_render_record'],previous_source_contract_sha256=incoming[str(source_path)],
       archived_reporting=str(archive.relative_to(ROOT)),caption_content_and_PNG_PPTX_exact=True)
    source.update(source_inputs=provenance['source_sha256'],display_data_sha256=sha(display_path),svg_sha256=sha(DEST/'figure1.svg'),
       raw_producer_record=dict(html_provenance=provenance,browser_report=browser),
       normalized_render_record=dict(caption=approved,source_inputs=provenance['source_sha256'],PNG_sha256=PNG_SHA,
           SVG_sha256=sha(DEST/'figure1.svg'),size_inches=provenance['size_inches'],scientific_fits=0))
    source['cohort_order_and_EC_refinement']['record_sha256']=sha(record_path);atomic(source_path,encoded(source))
    row['sources']=sorted({*provenance['source_sha256'],str(display_path.relative_to(ROOT)),str(source_path.relative_to(ROOT))})
    for panel in row['panel_source_contracts'].values():panel['sources']=row['sources']
    selector=read(selector_path);selector['source_files']['figure1_curated_assets']['sha256']=sha(manifest_path)
    atomic(selector_path,encoded(selector));publication['render_selection_contract']['sha256']=sha(selector_path);atomic(publication_path,encoded(publication))
    candidate=read(candidate_path);candidate['historical_figure1_render_provenance'].append(copy.deepcopy(candidate['render_provenance']['figure1']))
    candidate['render_provenance']['figure1'].update(source_inputs=provenance['source_sha256'],svg_sha256=sha(DEST/'figure1.svg'))
    atomic(candidate_path,encoded(candidate));subprocess.run([sys.executable,str(HERE/'build_portfolio.py'),'--map-only'],check=True,cwd=ROOT)
    exact(protected)
    correction=dict(status='complete',archive=str(archive),before_sha256=incoming,after_sha256={str(p):sha(p)for p in targets},
       caption_content_exact=True,caption_words=240,normal_png_sha256=PNG_SHA,all_PPTX_exact=True,
       source_contract_sha256=sha(source_path),display_data_sha256=sha(display_path),scientific_runs=0)
    atomic(WORK/'builder_idempotence_publication.json',encoded(correction))
    initial.update(source_contract_sha256=sha(source_path),display_data_sha256=sha(display_path),
       after_sha256={str(p):sha(p)for p in targets},builder_idempotence_publication=str((WORK/'builder_idempotence_publication.json').relative_to(ROOT)))
    atomic(WORK/'publication_journal.json',encoded(initial));print(json.dumps(correction))


def main():
    if sha(MASTER)!=MASTER_SHA or sha(WORK/'figure1.png')!=PNG_SHA or sha(WORK/'figure1.geometry.json')!=GEOMETRY_SHA:
        raise ValueError('Protected author Word or reviewed Figure1 candidate changed')
    if NEW.exists() or ARCHIVE.exists() or DELIVERY.exists():
        raise FileExistsError('One-time publication destination exists; inspect journal')
    approved=read(WORK/'reviewed_caption.json')['caption']
    if len(approved.split())>260:raise ValueError('Caption cap exceeded')
    publication_path=HERE/'publication_contract.json';publication=read(publication_path);prior_publication=copy.deepcopy(publication)
    row=next(r for r in publication['figures'] if r['key']=='figure1')
    source_path=full(row['panel_source_contracts']['A']['source_contract']);old_source=read(source_path)
    display_path=full(old_source['display_data_file']);registry_path=DEST/'panel_caption_source_map.json'
    selector_path=HERE/'reader_revision_selection_20261007.json';candidate_path=DEST/'biological_story_candidate_contract.json'
    prior_registry=read(registry_path);candidate=read(candidate_path);prior_candidate=copy.deepcopy(candidate)
    protected={str(MASTER):MASTER_SHA}
    for p in [ROOT/'docs/manuscript/supplementary_tables.xlsx',*(ROOT/'docs/manuscript').glob('figure1*.pptx')]:protected[str(p)]=sha(p)
    protected.update({str(p):sha(p) for p in OLD.rglob('*') if p.is_file()})
    for domain in ('main','supplementary'):
        for other in prior_registry[domain]:
            if other['key']=='figure1':continue
            for k in ('path','svg_path'):protected[str(full(other[k]))]=sha(full(other[k]))
            for panel in other['panel_source_contracts'].values():
                p=full(panel['source_contract']);protected[str(p)]=sha(p)
                data=full(read(p)['display_data_file']);protected[str(data)]=sha(data)
    targets=[HERE/'figure1_geometry.json',publication_path,source_path,display_path,registry_path,selector_path,candidate_path,
             *[DEST/n for n in ('figure1.png','figure1.svg','figure1.html','figure1.word-width.png',
                               'figure1.browser.json','figure1.html_provenance.json','figure1.geometry.json')]]
    incoming={str(p):sha(p)for p in targets};ARCHIVE.mkdir()
    for p in targets:
        b=ARCHIVE/p.relative_to(ROOT);b.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,b)
        if sha(b)!=incoming[str(p)]:raise ValueError('Archive integrity failed')
    journal=dict(status='archived',protected_sha256=protected,before_sha256=incoming,archive=str(ARCHIVE),caption=approved)
    journal_path=WORK/'publication_journal.json';atomic(journal_path,encoded(journal));exact(incoming);exact(protected)

    shutil.copytree(OLD,NEW)
    for filename in ('build_figure1_cohort_order_20261007.py','publish_figure1_cohort_order_20261007.py',
                     'build_figure1_region_labels_20261007.py'):
        shutil.copyfile(ROOT/'scripts/audit'/filename,NEW/'source_scripts'/filename)
    spec=read(WORK/'figure1.geometry.json')
    nodes={n['id']:n for n in spec['nodes']}
    labels=copy.deepcopy(read(OLD/'source_manifests/region_colour_label_refinement_20261007.json')['labels'])
    for label in labels:
        cohort=label['cohort'];abbreviation=label['abbreviation']
        if cohort=='seaad' and abbreviation=='MEC/LEC':abbreviation='EC';label['abbreviation']='EC'
        ident=f'A-{cohort}-region-{abbreviation}'
        n=nodes[ident];line=nodes[ident+'-leader']
        label.update(label_bbox=[n[k]for k in ('x','y','w','h')],leader_points=line['points'],leader_endpoint=line['points'][-1])
    record=dict(scope='Current cohort ordering and EC umbrella label; all original anatomical source data exact',
       producer=str(ROOT/'scripts/audit/build_figure1_cohort_order_20261007.py'),
       producer_sha256=sha(ROOT/'scripts/audit/build_figure1_cohort_order_20261007.py'),
       region_label_rebuild_producer=str(ROOT/'scripts/audit/build_figure1_region_labels_20261007.py'),
       region_label_rebuild_producer_sha256=sha(ROOT/'scripts/audit/build_figure1_region_labels_20261007.py'),
       historical_upstream_bundle=str(OLD),historical_anatomy_record=str(OLD/'source_manifests/region_colour_label_refinement_20261007.json'),
       labels=labels,current_native_region_geometry=[n for n in spec['nodes']if '-region-'in n['id']],
       cohort_card_order=['SEA-AD','PsychAD'],EC_definition='Entorhinal cortex umbrella; SEA-AD medial and lateral sites retain one shared atlas proxy.',
       actual_SEAAD_sites=10,SEAAD_atlas_proxy_groups=9,
       source_pixels_meshes_mapping_camera_opacity_exact=True,ROSMAP_B_C_UMAP_class_key_exact=True,scientific_runs=0)
    record_path=NEW/'source_manifests/cohort_order_refinement_20261007.json';atomic(record_path,encoded(record))
    shutil.copyfile(WORK/'stage_audit.json',NEW/'source_manifests/reviewed_cohort_order_stage_audit.json')
    shutil.copyfile(HERE/'figure1_geometry.json',NEW/'source_manifests/pre_cohort_order_geometry_20261007.json')
    bundle=read(NEW/'asset_sources.json')
    bundle.update(schema='cohort-order-EC-medial-three-panel-20261007',historical_upstream_bundle=str(OLD),
       historical_anatomy_display_record=bundle['current_anatomy_display_record'],
       current_anatomy_display_record=str(record_path),current_anatomy_display_record_sha256=sha(record_path),
       cohort_display_order=['SEA-AD','PsychAD'],entorhinal_display_label='EC')
    for entry in bundle['assets']:
        entry['upstream_original_path']=entry['original_path'];entry['original_path']=str(NEW/entry['filename'])
        assert sha(NEW/entry['filename'])==entry['sha256']
    bundle['curated_sources']=[dict(curated_path=str(p),sha256=sha(p))for p in sorted(NEW.rglob('*'))if p.is_file()and p.name!='asset_sources.json']
    atomic(NEW/'asset_sources.json',encoded(bundle))
    for n in spec['nodes']:
        if n['kind']=='image':
            n['path']=str(NEW/Path(n['path']).name)
            if n.get('viewer'):n['viewer_path']=str(NEW/n['viewer'])
    spec['asset_directory']=str(NEW.relative_to(ROOT));spec['asset_provenance']=validate_assets(NEW,required_assets(spec))
    atomic(HERE/'figure1_geometry.json',encoded(spec))
    twice,dx=refine_geometry(spec);assert twice==spec and not any(dx.values())
    render_framework(DEST)
    if sha(DEST/'figure1.png')!=PNG_SHA:raise ValueError('Normal render differs from reviewed candidate')
    export_geometry(read(HERE/'figure1_geometry.json'),DELIVERY,overwrite=False);exact(protected)
    provenance=read(DEST/'figure1.html_provenance.json');browser=read(DEST/'figure1.browser.json');exact(provenance['source_sha256'])
    atomic(display_path,encoded(read(DEST/'figure1.geometry.json')))
    source=copy.deepcopy(old_source)
    previous_raw=source['raw_producer_record'];previous_normalized=source['normalized_render_record']
    source.update(caption=approved,published_caption=approved,source_caption=approved,caption_words=len(approved.split()),
       source_inputs=provenance['source_sha256'],display_data_sha256=sha(display_path),png_sha256=PNG_SHA,svg_sha256=sha(DEST/'figure1.svg'),
       raw_producer_record=dict(html_provenance=provenance,browser_report=browser),
       normalized_render_record=dict(caption=approved,source_inputs=provenance['source_sha256'],PNG_sha256=PNG_SHA,
            SVG_sha256=sha(DEST/'figure1.svg'),size_inches=provenance['size_inches'],scientific_fits=0),
       cohort_order_and_EC_refinement=dict(record=str(record_path.relative_to(ROOT)),record_sha256=sha(record_path),
            previous_source_contract_sha256=incoming[str(source_path)],previous_caption=row['caption'],
            previous_raw_producer_record=previous_raw,previous_normalized_render_record=previous_normalized,
            previous_reporting_archive=str(ARCHIVE.relative_to(ROOT))))
    atomic(source_path,encoded(source));row['caption']=approved
    row['sources']=sorted({*provenance['source_sha256'],str(display_path.relative_to(ROOT)),str(source_path.relative_to(ROOT))})
    for panel in row['panel_source_contracts'].values():panel['sources']=row['sources'];panel['figure_estimand_and_decoding']=approved
    digest=hashlib.sha256(approved.encode()).hexdigest()
    row['caption_editorial_override'].update(source_text=approved,source_text_sha256=digest,published_text=approved,published_text_sha256=digest)
    selector=read(selector_path);selector['source_files']['figure1_curated_assets']=dict(path=str((NEW/'asset_sources.json').relative_to(ROOT)),sha256=sha(NEW/'asset_sources.json'))
    atomic(selector_path,encoded(selector));publication['render_selection_contract']['sha256']=sha(selector_path)
    atomic(publication_path,encoded(publication))
    # The map-only merger otherwise gives the archival candidate's F1 read
    # record precedence. Keep that record historical and bind current F1 only.
    candidate.setdefault('historical_figure1_render_provenance',[]).append(copy.deepcopy(candidate['render_provenance']['figure1']))
    candidate['render_provenance']['figure1']=dict(stem_at_render='figure1',scope='Current normal HTML render; cohort order and EC label only',
       source_inputs=provenance['source_sha256'],primary_png_sha256=PNG_SHA,svg_sha256=sha(DEST/'figure1.svg'),
       published_caption=approved,source_contract=str(source_path.relative_to(ROOT)),scientific_fits=0)
    atomic(candidate_path,encoded(candidate))
    subprocess.run([sys.executable,str(HERE/'build_portfolio.py'),'--map-only'],check=True,cwd=ROOT)
    exact(protected)
    assert [r for r in read(publication_path)['figures']if r['key']!='figure1']==[r for r in prior_publication['figures']if r['key']!='figure1']
    for domain in ('main','supplementary'):
        for a,b in zip(prior_registry[domain],read(registry_path)[domain],strict=True):
            if a['key']!='figure1' and a!=b:raise ValueError('Empirical registry row changed')
    remaining=copy.deepcopy(read(candidate_path));remaining.pop('historical_figure1_render_provenance',None)
    remaining['render_provenance']['figure1']=prior_candidate['render_provenance']['figure1']
    expected=copy.deepcopy(prior_candidate);expected.pop('historical_figure1_render_provenance',None)
    assert remaining==expected
    journal.update(status='complete',after_sha256={str(p):sha(p)for p in targets},new_bundle=str(NEW),
       normal_png_sha256=PNG_SHA,new_PPTX=str(DELIVERY),PPTX_sha256=sha(DELIVERY),
       source_contract_sha256=sha(source_path),display_data_sha256=sha(display_path),caption_words=len(approved.split()),
       other_eleven_figures_data_contracts_captions_exact=True,all_original_source_pixels_exact=True,
       old_anatomy_bundle_and_prior_PPTX_exact=True,master_Word_untouched=True,scientific_runs=0)
    atomic(journal_path,encoded(journal))
    print(json.dumps({k:journal[k]for k in ('status','normal_png_sha256','PPTX_sha256','source_contract_sha256','display_data_sha256','caption_words')}))


if __name__=='__main__':
    if sys.argv[1:]==['--refresh-builder-sourcepins']:refresh_builder_sourcepins()
    elif sys.argv[1:]:raise ValueError('Unknown publisher arguments')
    else:main()
