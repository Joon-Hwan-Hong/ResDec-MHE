"""Publish the reviewed pixel-preserving PNG metadata and actual export provenance."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "scripts/audit"))
from publish_reader_story_revision_20261007 import atomic, encoded

WORK = ROOT / ".scratchpad/reader_revision_20261007"
STAGE = WORK / "production/postpub12"
DEST = ROOT / "outputs/canonical/manuscript_figures"
HERE = ROOT / "scripts/manuscript/figures"
ARCHIVE = DEST / "archive_20261007_figure1_png_metadata"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    audit = read(WORK / "native/png_metadata/metadata_apply_audit.json")
    master = ROOT / "docs/manuscript/manuscript.docx"
    if sha(master) != audit["saved_master_sha256"] or sha(STAGE / "figure1.png") != audit["figure1_sha256"]:
        raise ValueError("Reviewed native metadata package or PNG changed")
    if sha(DEST / "figure1.png") != "89bef94d64f006b02369705fe06347f2da754067420838955954a034a1fb5574":
        raise ValueError("Incoming canonical Figure 1 changed")
    if ARCHIVE.exists():
        raise FileExistsError("Metadata archive exists; inspect before recovery")
    publication = read(HERE / "publication_contract.json")
    row = next(r for r in publication["figures"] if r["key"] == "figure1")
    path = ROOT / row["panel_source_contracts"]["A"]["source_contract"]
    old = read(path)
    provenance = read(STAGE / "figure1.html_provenance.json")
    browser = read(STAGE / "figure1.browser.json")
    for source,expected in provenance["source_sha256"].items():
        if sha(source) != expected:
            raise ValueError(f"Actual browser export source changed: {source}")
    revised = copy.deepcopy(old)
    revised.update(png_sha256=audit["figure1_sha256"],svg_sha256=sha(STAGE / "figure1.svg"),
                   source_inputs=provenance["source_sha256"],
                   raw_producer_record=dict(html_provenance=provenance,browser_report=browser),
                   normalized_render_record=dict(caption=row["caption"],source_inputs=provenance["source_sha256"],
                       PNG_sha256=audit["figure1_sha256"],SVG_sha256=sha(STAGE / "figure1.svg"),
                       size_inches=provenance["size_inches"],scientific_fits=0),
                   metadata_only_correction=dict(previous_record_sha256=sha(path),previous_png_sha256=sha(DEST / "figure1.png"),
                       RGBA_pixels_exact=True,non_pHYs_chunks_exact=True,all_native_XML_and_other_parts_exact=True,
                       requested_dpi=600,record=".scratchpad/reader_revision_20261007/production/png_metadata_fix/validation.json"))
    row["sources"] = sorted({*provenance["source_sha256"],old["display_data_file"],str(path.relative_to(ROOT))})
    for panel in row["panel_source_contracts"].values():
        panel["sources"] = row["sources"]
    fixes = [(path,encoded(revised)),(HERE / "publication_contract.json",encoded(publication))]
    for name in ("figure1.png","figure1.svg","figure1.html","figure1.browser.json","figure1.html_provenance.json","figure1.geometry.json","figure1.word-width.png"):
        fixes.append((DEST / name,(STAGE / name).read_bytes()))
    ARCHIVE.mkdir()
    journal = dict(status="prepared",saved_master_sha256=sha(master),steps=[])
    for target,content in fixes:
        expected = sha(target) if target.exists() else None
        if expected is not None:
            backup = ARCHIVE / target.relative_to(ROOT);backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(target,backup)
            if sha(backup) != expected:
                raise ValueError("Metadata reporting backup changed")
        journal["steps"].append(dict(target=str(target),before=expected,after=hashlib.sha256(content).hexdigest()))
    atomic(WORK / "production/png_metadata_fix/publication_journal.json",encoded(journal))
    for (target,content),step in zip(fixes,journal["steps"],strict=True):
        if (sha(target) if target.exists() else None) != step["before"]:
            raise ValueError("Metadata target changed after backup")
        atomic(target,content)
        if sha(target) != step["after"]:
            raise ValueError("Metadata reporting bytes changed")
    journal["status"] = "complete"
    atomic(WORK / "production/png_metadata_fix/publication_journal.json",encoded(journal))
    print(json.dumps(dict(status="complete",files=len(fixes),master_sha256=sha(master),figure1_sha256=sha(DEST / "figure1.png"),science_runs=0)))


if __name__ == "__main__":
    main()
