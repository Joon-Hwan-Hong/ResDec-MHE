"""Apply the reviewed author candidate through the native manuscript save guards.

An exact candidate hash is required. Default execution audits and previews only;
--apply saves the verified package through Docx.save, preserving a master backup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
sys.path.insert(0, str(ROOT / "scripts/audit"))
from apply_author_review_20261004 import BASELINE, METHODS, TITLE, native, xml
from docx_lib import DOC_PART, WP, A, Docx, R, W, _style, _text
from docx_validate import validate
from edit_gate import preview
from review import review

MASTER = ROOT / "docs/manuscript/manuscript.docx"
FREEZE = ROOT / ".scratchpad/author_review_apply_20261004/baseline/manifest.json"
MAP = ROOT / "outputs/canonical/manuscript_figures/panel_caption_source_map.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReviewedMaster(Docx):
    """Recheck the author source at the save library's final backup boundary."""

    def __init__(self, path: Path, candidate_path: Path, candidate_sha: str):
        super().__init__(path)
        self.reviewed_path = candidate_path
        self.reviewed_sha = candidate_sha

    def backup(self) -> Path:
        if sha(self.path) != BASELINE or sha(self.reviewed_path) != self.reviewed_sha:
            raise ValueError("An author/reviewed input changed while the save guards ran")
        backup = super().backup()
        if sha(backup) != BASELINE or sha(self.path) != BASELINE:
            raise ValueError("Author bytes changed during the required backup")
        return backup


def audit(candidate: Docx, baseline: Docx, mapping: dict) -> dict:
    before, after = native(baseline), native(candidate)
    before.pop("drawings")
    after.pop("drawings")
    if before != after:
        raise ValueError("Protected native fields, equations, links, sources or drawing layout changed")
    expected_relationships = etree.fromstring(baseline.payload["word/_rels/document.xml.rels"])
    for rel in expected_relationships:
        labels = [_text(h) for h in baseline.doc.iter(W + "hyperlink")
                  if h.get(R + "id") == rel.get("Id")]
        if labels in (["syn53446136"], ["syn68554477"]):
            rel.set("Target", "https://www.synapse.org/#!Synapse:" + labels[0])
    actual_relationships = etree.fromstring(candidate.payload["word/_rels/document.xml.rels"])
    if xml(expected_relationships) != xml(actual_relationships):
        raise ValueError("A relationship changed beyond the two approved Synapse targets")
    if [xml(p) for p in baseline.paras[1:13]] != [xml(p) for p in candidate.paras[1:13]]:
        raise ValueError("Author front matter changed")
    if _text(candidate.paras[0]) != TITLE:
        raise ValueError("Candidate title differs from the approved title")
    section = False
    headings = []
    for p in candidate.paras:
        if _style(p) == "Heading1":
            section = _text(p) == "Methods"
        elif section and _style(p) == "Heading3":
            raise ValueError("Methods contains a level-three heading")
        elif section and _style(p) == "Heading2":
            headings.append(_text(p))
    if headings != METHODS:
        raise ValueError("Methods does not contain the nine approved groups")
    table_captions = [p for p in candidate.paras if _text(p).startswith("Supplementary Table ")
                      and " | " in _text(p)]
    if len(table_captions) != 9:
        raise ValueError("The manuscript must contain nine supplementary table captions")
    for p in table_captions:
        ind = p.find(W + "pPr/" + W + "ind")
        keep = p.find(W + "pPr/" + W + "keepLines")
        if (ind is None or ind.get(W + "firstLine") != "0"
                or keep is None or keep.get(W + "val", "1") not in ("1", "true")):
            raise ValueError("Supplementary table caption indentation/pagination changed")
    if mapping["active_design_plan"] != "docs/plans/2026-10-04-author-review-implementation.md":
        raise ValueError("Source map belongs to a different design")
    records = mapping["main"] + mapping["supplementary"]
    if len(records) != 15:
        raise ValueError("The portfolio must contain fifteen figures")
    relations = etree.fromstring(candidate.payload["word/_rels/document.xml.rels"])
    targets = {r.get("Id"): r.get("Target") for r in relations}
    media = set()
    captions = []
    for rec in records:
        prefix = ("Supplementary " if rec["label"].startswith("S") else "") + f"Figure {rec['number']} |"
        matches = [p for p in candidate.paras if _text(p).startswith(prefix)]
        if len(matches) != 1 or _text(matches[0]) != rec["caption"]:
            raise ValueError(f"Caption/source interface changed: {prefix}")
        p = matches[0]
        words = len(_text(p).split())
        if words > 260:
            raise ValueError(f"Caption exceeds author cap: {prefix}")
        ind = p.find(W + "pPr/" + W + "ind")
        if ind is None or ind.get(W + "firstLine") != "0" or ind.get(W + "firstLineChars"):
            raise ValueError(f"Caption indent changed: {prefix}")
        keep = p.find(W + "pPr/" + W + "keepLines")
        if keep is None or keep.get(W + "val", "1") not in ("1", "true"):
            raise ValueError(f"Caption pagination changed: {prefix}")
        image_para = p.getprevious()
        while image_para is not None and not list(image_para.iter(W + "drawing")):
            image_para = image_para.getprevious()
        if image_para is None:
            raise ValueError(f"No adjacent figure for {prefix}")
        blips = list(image_para.iter(A + "blip"))
        if len(blips) != 1:
            raise ValueError(f"Unexpected figure payload count for {prefix}")
        part = "word/" + targets[blips[0].get(R + "embed")]
        asset = ROOT / rec["path"]
        if sha(asset) != rec["sha256"] or hashlib.sha256(candidate.payload[part]).hexdigest() != rec["sha256"]:
            raise ValueError(f"Saved image differs from reviewed asset: {prefix}")
        extent = next(image_para.iter(WP + "extent"))
        width, height = rec["pixels"]
        if int(extent.get("cy")) != round(int(extent.get("cx")) * height / width):
            raise ValueError(f"Figure aspect changed: {prefix}")
        media.add(part)
        captions.append({"label": rec["label"], "words": words, "sha256": rec["sha256"]})
    allowed = {DOC_PART, "word/_rels/document.xml.rels", *media}
    if baseline.payload.keys() != candidate.payload.keys():
        raise ValueError("Package membership changed")
    changed = {name for name in baseline.payload if baseline.payload[name] != candidate.payload[name]}
    if changed - allowed:
        raise ValueError(f"Unexpected package changes: {sorted(changed - allowed)}")
    for name, expected in json.loads(FREEZE.read_text()).items():
        if (name.startswith(("outputs/", "data/"))
                and not name.startswith("outputs/canonical/manuscript_figures/")
                and sha(ROOT / name) != expected["sha256"]):
            raise ValueError(f"A frozen scientific input changed: {name}")
    if any(sha(ROOT / path) != digest for path, digest in mapping["source_sha256"].items()):
        raise ValueError("The cumulative figure source catalogue is stale")
    refusals = [str(f) for f in review(candidate.path) if f.severity == "REFUSE"]
    if refusals:
        raise ValueError("Candidate review refused: " + "\n".join(refusals))
    return {"native_objects_preserved": True, "author_front_matter_preserved": True,
            "only_approved_package_parts_changed": sorted(changed),
            "methods": headings, "figure_captions": captions,
            "scientific_inputs_unchanged": True, "source_catalogue_current": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--expected-candidate-sha256", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MAP,
                        help="scratch source interface for preview; application requires canonical assets")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    candidate_path = args.candidate.resolve()
    if candidate_path == MASTER.resolve() or sha(candidate_path) != args.expected_candidate_sha256:
        raise SystemExit("Candidate is not the exact reviewed separate package")
    if sha(MASTER) != BASELINE:
        raise SystemExit("Author master changed; re-ground against that edit before applying")
    if validate(candidate_path):
        raise SystemExit("Candidate package validation failed")
    baseline = ReviewedMaster(MASTER, candidate_path, args.expected_candidate_sha256)
    candidate = Docx(candidate_path)
    if baseline.skip_review or candidate.skip_review:
        raise ValueError("Actual native save guards are required")
    if args.apply and args.manifest.resolve() != MAP.resolve():
        raise ValueError("Application requires the reviewed canonical figure/source interface")
    mapping = json.loads(args.manifest.read_text())
    report = {"author_baseline_sha256": BASELINE, "reviewed_candidate_sha256": sha(candidate_path),
              "candidate": str(candidate_path), "apply_requested": args.apply,
              **audit(candidate, baseline, mapping)}
    if not preview(candidate, [], MASTER.parent / "number_ledger.json", ROOT):
        raise SystemExit("Edit gate refused the reviewed package")
    if args.apply:
        if sha(MASTER) != BASELINE or sha(candidate_path) != args.expected_candidate_sha256:
            raise ValueError("An author/reviewed input changed during preview")
        reviewed_payload = dict(candidate.payload)
        # Retain the master's path: save() backs up that original before replacement.
        baseline.doc, baseline.paras = candidate.doc, candidate.paras
        baseline.payload, baseline.infos = candidate.payload, candidate.infos
        baseline.save()
        saved = Docx(MASTER)
        if saved.payload != reviewed_payload:
            raise ValueError("Actual saved package differs from the reviewed package")
        report.update(actual_guarded_save_passed=True, saved_master_sha256=sha(MASTER),
                      saved_payload_equals_reviewed_candidate=True)
    else:
        report["master_unchanged"] = sha(MASTER) == BASELINE
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ("only_approved_package_parts_changed", "figure_captions", "methods")}, indent=2))


if __name__ == "__main__":
    main()
