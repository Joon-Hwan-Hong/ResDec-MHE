"""Preview or apply a reviewed current-anchor refinement through the Word gate.

The source specification must resolve every pending result and bind the completed
PsychAD evaluation. This entrypoint never fits or evaluates a scientific model.
Existing paragraph composition and native-field checks are reused as library
functions; historical apply entrypoints are not executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

import apply_six_figure_revision_20261006 as N
from docx_lib import Docx, EditRefused, _text
from docx_validate import validate
from edit_gate import findings, preview

BASELINE = "4440aa64339b1bd9f7872d6cc5f6232436fbc2e2bc090967563a911f76fd2141"
RIS_SHA = "ed3d0e90a0886b53158e2817d90e2eeea202b50f305e703436f5efda596f1a52"
WORK = ROOT / ".scratchpad/figure1_refinement_20261007/native"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def require_ready(spec, figures):
    if spec["baseline_sha256"] != BASELINE or spec.get("ready") is not True:
        raise EditRefused("Specification must bind the current master and resolve pending work")
    if "PENDING" in json.dumps(spec) or spec.get("new_citations"):
        raise EditRefused("Unresolved results or unreviewed new citations cannot enter the master")
    witness = spec["completed_psychad"]
    path = ROOT / witness["manifest_path"]
    if sha(path) != witness["manifest_sha256"]:
        raise EditRefused("Completed scientific result manifest changed")
    records = load(path)["records"]
    if len(records) != 4 or {(r["route"], r["pathology_mode"]) for r in records} != {
        (route, mode) for route in ("raw", "copath") for mode in ("composite", "zeros")
    } or any(r["metrics"]["n_donors"] != 762 for r in records):
        raise EditRefused("Complete two-target/two-mode result set is required")
    for row in records:
        ensemble = Path(row["path"])
        if sha(ensemble) != row["sha256"]:
            raise EditRefused("Reviewed ensemble changed")
        for fold in range(5):
            cache = ensemble.parent / f"fold{fold}.npz"
            record = load(ensemble.parent / f"fold{fold}.json")
            if sha(cache) != record["npz_sha256"]:
                raise EditRefused("A required frozen-model reading changed")
    review_path = ROOT / witness["independent_review_path"]
    if sha(review_path) != witness["independent_review_sha256"]:
        raise EditRefused("Completed-output review changed")
    review = load(review_path)
    if (review.get("status") != "PASS" or review.get("n_frozen_forward_records") != 20
            or review.get("n_ensembles") != 4):
        raise EditRefused("Independent completed-output review is required")
    if (review.get("manifest_sha256") != witness["manifest_sha256"]
            or Path(review["manifest_path"]).resolve() != path.resolve()):
        raise EditRefused("Independent review must bind this completed scientific manifest")
    if sha(N.MASTER) != BASELINE:
        raise EditRefused("Author master changed; recover its actual anchors before editing")
    doc = Docx(N.MASTER)
    for anchor in spec["expected_anchors"]:
        current = _text(doc.paras[int(anchor["index"])])
        if sha_text(current) != anchor["text_sha256"]:
            raise EditRefused(f"Current paragraph differs: {anchor['index']}")
    for figure in figures["figures"]:
        if len(figure["caption"].split()) > 260:
            raise EditRefused("Figure caption exceeds the author's ceiling")


def sha_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def assemble(spec, figures):
    require_ready(spec, figures)
    N.BASELINE = BASELINE
    N.RIS_BASELINE = RIS_SHA
    # addnext inserts closest to the anchor first: reverse each explicit group.
    translated = dict(spec)
    translated["insertions"] = sorted(spec.get("insertions", []),
                                       key=lambda r: (r["after"], -r["order"]))
    return N.assemble(translated, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-reviewed", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    spec, manifest = load(args.spec), load(args.manifest)
    incoming = Docx(N.MASTER)
    doc, audit = assemble(spec, manifest)
    before = Counter((rule, sentence) for _, rule, sentence in
                     findings({i: _text(p) for i, p in enumerate(incoming.paras)}).elements())
    after = Counter((rule, sentence) for _, rule, sentence in
                    findings({i: _text(p) for i, p in enumerate(doc.paras)}).elements())
    audit["actual_style_delta"] = {"removed": list((before - after).elements()),
                                   "introduced": list((after - before).elements())}
    if not preview(doc, [], N.MASTER.parent / "number_ledger.json", ROOT):
        raise EditRefused("Native edit gate refused the candidate")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "number_ledger.json").write_bytes((N.MASTER.parent / "number_ledger.json").read_bytes())
    # Candidate saves run the same native citation gate as the master.
    (WORK / "references.ris").write_bytes((N.MASTER.parent / "references.ris").read_bytes())
    if args.apply_reviewed:
        if not args.expected_sha256 or sha(args.apply_reviewed) != args.expected_sha256:
            raise EditRefused("Reviewed candidate identity changed")
        reviewed = Docx(args.apply_reviewed)
        from lxml import etree
        if etree.tostring(doc.doc) != etree.tostring(reviewed.doc):
            raise EditRefused("Reviewed text differs from current source/spec assembly")
        for part in doc.payload.keys() | reviewed.payload.keys():
            if part != "word/document.xml" and doc.payload.get(part) != reviewed.payload.get(part):
                raise EditRefused(f"Reviewed package part differs: {part}")
        if validate(reviewed.path):
            raise EditRefused("Reviewed package failed native validation")
        ris = N.MASTER.parent / "references.ris"
        if sha(ris) != RIS_SHA:
            raise EditRefused("Author RIS changed")
        doc.doc, doc.paras, doc.payload, doc.infos = reviewed.doc, reviewed.paras, reviewed.payload, reviewed.infos
        doc.save()
        if sha(ris) != RIS_SHA or Docx(N.MASTER).payload != reviewed.payload:
            raise EditRefused("Saved manuscript or protected reference content differs")
        audit.update(saved_master_sha256=sha(N.MASTER), saved_payload_exact=True)
    else:
        candidate = WORK / "manuscript.docx"
        doc.save(candidate)
        audit.update(candidate=str(candidate), candidate_sha256=sha(candidate))
    audit.update(spec_sha256=sha(args.spec), manifest_sha256=sha(args.manifest),
                 references_unchanged=sha(N.MASTER.parent / "references.ris") == RIS_SHA)
    (WORK / "revision_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (WORK / "manuscript_reader.txt").write_text(doc.text() + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
