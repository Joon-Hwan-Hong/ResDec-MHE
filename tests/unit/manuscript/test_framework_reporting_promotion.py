"""Reporting relocation and Word package equivalence protect reviewed content."""
import importlib.util
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("framework_promotion", ROOT / "scripts/audit/publish_framework_revision_assets_20261006.py")
promotion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(promotion)


def test_word_container_metadata_can_change_but_member_content_cannot(tmp_path):
    one, two, changed = [tmp_path / name for name in ['one.docx','two.docx','changed.docx']]
    for path, payload in [(one,b'<document>reviewed</document>'),(two,b'<document>reviewed</document>'),(changed,b'<document>changed</document>')]:
        with ZipFile(path,'w') as package:
            package.writestr('word/document.xml',payload)
            package.writestr('[Content_Types].xml',b'<Types/>')
    assert promotion.package_equal(one,two)
    assert not promotion.package_equal(one,changed)


def test_path_relocation_preserves_caption_text_and_recovers_reviewed_contract():
    original={'caption':'Source old/path.json describes the finding.', 'sources':['old/path.json'],
              'panel':{'artifact':'old/path.json','value':0.123456789}}
    mapped=promotion.relocate(original,{'old/path.json':'durable/path.json'})
    assert mapped['caption']==original['caption'] and mapped['panel']['value']==original['panel']['value']
    assert mapped['sources']==['durable/path.json']
    assert promotion.relocate(mapped,{'durable/path.json':'old/path.json'})==original


def test_all_eight_reporting_families_match_final_table_order():
    assert {row[0]:row[2] for row in promotion.CSV_FAMILIES.values()} == {
        'cohort_characteristics':1,'expression_zeroing':2,'assay_rosters':5,
        'tissue_benchmarks':7,'annotation_purity':4,'software_seeds':9,
        'alternative_targets':6,'tissue_accuracy':8}
