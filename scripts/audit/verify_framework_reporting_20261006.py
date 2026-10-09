"""Read back the exact applied Word/figure/table reporting bundle."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/framework_reframing_20261006/implementation"
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, _text
from docx_validate import validate
from figure_reference_order import first_mentions
from review import review
from supplementary_table_metadata import load_numbering


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    pins = json.loads((WORK / "reporting_bundle_review_pins.json").read_text())
    baseline = json.loads((WORK.parent / "root/protected_baseline.json").read_text())
    master = ROOT / "docs/manuscript/manuscript.docx"
    assert sha(master) == pins["candidate_sha256"]
    assert Docx(master).payload == Docx(WORK / "native/manuscript.docx").payload
    assert not validate(master) and not [f for f in review(master) if f.severity == "REFUSE"]
    for path, expected in baseline.items():
        if path.endswith('.pptx'):
            assert sha(ROOT / path) == expected
    assert sha(ROOT / "docs/manuscript/figure1_framework_20261006.pptx") == pins["pptx_sha256"]
    assert sha(ROOT / "docs/manuscript/supplementary_tables.xlsx") == pins["table_candidate_sha256"]
    manifest = json.loads((WORK / "figure_manifest.json").read_text())
    publication = json.loads((ROOT / "scripts/manuscript/figures/publication_contract.json").read_text())
    records = {r['key']:r for r in publication['figures']}
    captions = {}
    for row in manifest['figures']:
        stem = f"supplementary/figure_S{row['display_number']}" if row['key'].startswith('supplementary') else row['key']
        for suffix, key in [('.png','sha256'),('.svg','svg_sha256')]:
            assert sha(ROOT / 'outputs/canonical/manuscript_figures' / (stem+suffix)) == row[key]
        assert records[row['key']]['caption'] == row['caption']
        captions[row['key']] = len(row['caption'].split())
    assert len(captions) == 12 and max(captions.values()) <= 260
    doc = Docx(master)
    texts = [_text(p) for p in doc.paras]
    cap_pattern = r'^(?:Figure [1-6]|Supplementary (?:Figure [1-6]|Table [1-9])) \|'
    mentions = first_mentions([p.prose for p in doc.listing() if not re.match(cap_pattern,p.prose)])
    assert mentions == {'main':list('123456'),'supplementary':list('123456'),'tables':list('123456789')}
    start,end = texts.index('Discussion'),texts.index('Methods')
    assert len([s for s in texts[start+1:end] if s.strip()]) == 6
    table_names = []
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with ZipFile(ROOT / 'docs/manuscript/supplementary_tables.xlsx') as z:
        sheets = etree.fromstring(z.read('xl/workbook.xml')).find(ns+'sheets')
        table_names = [s.get('name') for s in sheets]
    assert table_names == [f'S{n}' for n in range(1,10)]
    assert load_numbering()[9] == 3 and load_numbering()[5] == 4
    original = ROOT / 'docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv'
    current = original.with_name('supplementary_table_S3_complete_gene_consensus.csv')
    assert sha(original) == sha(current)
    report = {'status':'PASS_SAVED_FRAMEWORK_REPORTING_READBACK','master_sha256':sha(master),
              'word_payload_exactly_matches_reviewed_candidate':True,'caption_word_counts':captions,
              'first_mentions':mentions,'discussion_paragraphs':6,'table_sheets':table_names,
              'workbook_sha256':sha(ROOT/'docs/manuscript/supplementary_tables.xlsx'),
              'editable_pptx_sha256':pins['pptx_sha256'],'protected_author_powerpoints_unchanged':True,
              'complete_gene_csv_bytes_unchanged':True,'package_or_native_reader_refusals':0}
    (WORK/'saved_readback.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
