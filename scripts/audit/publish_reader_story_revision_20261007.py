"""Install reviewed reporting files after the protected native Word application.

No scientific source is modified. Each outgoing reporting file is backed up and
each installed byte string is checked against the independently reviewed input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/reader_revision_20261007"
PRODUCTION = WORK / "production"
DEST = ROOT / "outputs/canonical/manuscript_figures"
HERE = ROOT / "scripts/manuscript/figures"
TABLE = ROOT / "docs/manuscript/supplementary_tables.xlsx"
TABLE_BASE = "94a2367990250da9f5b91a4745702e4278b82a699f52e4b230ec3541e01292fe"
ARCHIVE = DEST / "archive_20261007_before_scientific_story_revision"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False)+"\n").encode()


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".reader-story-",delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content);stream.flush();os.fsync(stream.fileno())
        if temporary.read_bytes() != content:
            raise ValueError("Reporting staging bytes changed")
        os.replace(temporary,path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def assignments():
    current = read(DEST / "panel_caption_source_map.json")
    jobs = read(WORK / "native/figures_manifest.json")["figures"]
    pairs = [(PRODUCTION / "publication_contract.final.json",HERE / "publication_contract.json"),
             (WORK / "figure1/figure1.geometry.json",HERE / "figure1_geometry.json"),
             (WORK / "tables/supplementary_tables_candidate_v3.xlsx",TABLE),
             (WORK / "figure1/figure1_revised_20261007.pptx",ROOT / "docs/manuscript/figure1_revised_20261007.pptx")]
    for job in jobs:
        old = next(r for domain in ("main","supplementary") for r in current[domain] if r["key"] == job["key"])
        source = ROOT / job["path"]
        pairs += [(source,ROOT / old["path"]),(source.with_suffix(".svg"),ROOT / old["svg_path"])]
    bundle_target = DEST / "framework_display/reader_revision_20261007"
    pairs += [(p,bundle_target / p.relative_to(PRODUCTION / "display_bundle"))
              for p in sorted((PRODUCTION / "display_bundle").rglob("*")) if p.is_file()]
    pairs += [(p,bundle_target / "published_display_data" / p.name)
              for p in sorted((PRODUCTION / "published_display_data").glob("*.json"))]
    contract_target = DEST / "framework_display/source_contracts/reader_story_revision_20261007"
    pairs += [(p,contract_target / p.name) for p in sorted((PRODUCTION / "published_source_contracts").glob("*.json"))]
    for name in ("figure1.html","figure1.geometry.json","figure1.browser.json"):
        pairs.append((WORK / "figure1" / name,DEST / name))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins",required=True,type=Path)
    args = parser.parse_args()
    pins = read(args.pins)
    master = ROOT / "docs/manuscript/manuscript.docx"
    if sha(master) != pins["saved_master_sha256"] or sha(TABLE) != TABLE_BASE:
        raise ValueError("Saved Word or incoming workbook changed at publication boundary")
    if ARCHIVE.exists():
        raise FileExistsError("Archive exists; inspect the publication journal before recovery")
    delivery = ROOT / "docs/manuscript/figure1_revised_20261007.pptx"
    if delivery.exists():
        raise FileExistsError("Editable delivery exists; preserve author PowerPoint edits")
    pairs = assignments()
    if len({str(target) for _,target in pairs}) != len(pairs):
        raise ValueError("Publication assignment targets overlap")
    for path,expected in pins["source_pins"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Reviewed reporting source changed: {path}")
    for source,target in pairs:
        key = str(source.relative_to(ROOT))
        if key not in pins["source_pins"] or sha(source) != pins["source_pins"][key]:
            raise ValueError(f"Unreviewed publication input: {key}")
    previous = read(DEST / "panel_caption_source_map.json")
    previous_hash = sha(DEST / "panel_caption_source_map.json")
    ARCHIVE.mkdir()
    shutil.copyfile(DEST / "panel_caption_source_map.json",ARCHIVE / "panel_caption_source_map.json")
    journal = dict(status="prepared",saved_master_sha256=sha(master),steps=[])
    for source,target in pairs:
        before = sha(target) if target.exists() else None
        if before is not None:
            backup = ARCHIVE / target.relative_to(ROOT);backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(target,backup)
            if sha(backup) != before:
                raise ValueError("Reporting backup changed")
        journal["steps"].append(dict(source=str(source),target=str(target),before=before,after=sha(source),installed=False))
    journal_path = PRODUCTION / "publication_journal.json"
    atomic(journal_path,encoded(journal))
    for step in journal["steps"]:
        target = Path(step["target"])
        if (sha(target) if target.exists() else None) != step["before"]:
            raise ValueError(f"Publication target changed after backup: {target}")
        atomic(target,Path(step["source"]).read_bytes())
        if sha(target) != step["after"]:
            raise ValueError("Installed reporting file differs from review")
        step["installed"] = True;atomic(journal_path,encoded(journal))
    publication = read(HERE / "publication_contract.json")
    for domain in ("main","supplementary"):
        for row in previous[domain]:
            new = next(r for r in publication["figures"] if r["key"] == row["key"])
            row.update(new)
            row["sha256"] = sha(ROOT / row["path"]);row["svg_sha256"] = sha(ROOT / row["svg_path"])
            row["source_provenance_key"] = "reader_story_revision_20261007"
            for key in list(previous["source_contract_catalog"]):
                if key.startswith(row["key"]):
                    del previous["source_contract_catalog"][key]
            for letter,panel in row["panel_source_contracts"].items():
                previous["source_contract_catalog"][row["key"]+letter] = dict(artifacts=panel["sources"],fields=panel["fields"],
                    contract=panel["contract"],figure_estimand_and_decoding=row["caption"],source_contract=panel["source_contract"])
            previous["render_provenance"][row["key"]] = dict(scope="Reviewed source-exact scientific reader revision",
                copied_asset_sha256={row["path"]:row["sha256"],row["svg_path"]:row["svg_sha256"]},
                published_caption=row["caption"],source_contract=next(iter(row["panel_source_contracts"].values()))["source_contract"],
                scientific_fit=False,powerpoint_write=False)
    previous["active_design_plan"] = publication["design_plan"]
    previous.setdefault("render_history",[]).append(dict(event="Reviewed scientific story and visual revision",
        master_sha256=sha(master),archive=str(ARCHIVE),previous_registry_sha256=previous_hash))
    if sha(DEST / "panel_caption_source_map.json") != previous_hash:
        raise ValueError("Current source map changed during publication")
    atomic(DEST / "panel_caption_source_map.json",encoded(previous))
    journal.update(status="complete",table_sha256=sha(TABLE),current_registry_sha256=sha(DEST / "panel_caption_source_map.json"))
    atomic(journal_path,encoded(journal))
    print(json.dumps(dict(status="complete",installed=len(pairs),master_sha256=sha(master),table_sha256=sha(TABLE),editable_pptx=str(delivery))))


if __name__ == "__main__":
    main()
