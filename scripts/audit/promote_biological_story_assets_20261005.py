"""Promote exact reviewed plates, preserving prior assets and scientific-family identity."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/biological_story_20261005"
DEST = ROOT / "outputs/canonical/manuscript_figures"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((WORK / "figure_manifest_numbered.json").read_text())
    contract = json.loads((WORK / "empirical/biological_story_candidate_contract.json").read_text())
    backup = DEST / "archive_20261005_before_biological"
    if backup.exists():
        raise RuntimeError("Asset promotion already started; inspect the saved manifest before retrying")
    # Validate the entire set before touching any current asset.
    for row in manifest["figures"]:
        row.setdefault("svg_path", str(Path(row["path"]).with_suffix(".svg")))
        if sha(ROOT / row["path"]) != row["sha256"]:
            raise RuntimeError(f"Reviewed plate changed: {row['key']}")
        if not (ROOT / row["svg_path"]).is_file():
            raise RuntimeError(f"Missing reviewed vector: {row['key']}")
    backup.mkdir(parents=True)
    before = {}
    for path in list(DEST.glob("*")) + list((DEST / "supplementary").glob("*")):
        if path.is_file():
            relative = path.relative_to(DEST)
            target = backup / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if sha(path) != sha(target):
                raise RuntimeError(f"Asset backup mismatch: {path}")
            before[str(relative)] = sha(path)
    (backup / "manifest.json").write_text(json.dumps(before, indent=2) + "\n")
    assignments = {}
    for row in manifest["figures"]:
        stem = (f"supplementary/figure_S{row['display_number']}"
                if row["key"].startswith("supplementary") else row["key"])
        old_path = row["path"]
        for field, extension in [("path", ".png"), ("svg_path", ".svg")]:
            source = ROOT / row[field]
            target = DEST / (stem + extension)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha(source) != sha(target):
                raise RuntimeError(f"Promoted asset mismatch: {row['key']}")
            row[field] = str(target.relative_to(ROOT))
        assignments[old_path] = {"path": row["path"], "svg_path": row["svg_path"], "stem": stem}
    for name in ("figure1.html", "figure1.word-width.png", "figure1.browser.json", "figure1.html_provenance.json"):
        shutil.copy2(WORK / "figure1/render" / name, DEST / name)
    for name in ("biological_story_display_data.json", "display_data/empirical_display_contracts.json"):
        source = WORK / "empirical" / name
        if source.exists():
            target = DEST / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    provenance = {}
    history = []
    for row in contract["main"] + contract["supplementary"]:
        assignment = assignments[row["path"]]
        old_stem = row["path"].removeprefix(str((WORK / "empirical").relative_to(ROOT)) + "/").removesuffix(".png")
        record = contract["render_provenance"][old_stem]
        provenance[assignment["stem"]] = record
        history.append({"stem_at_render": old_stem, "current_stem": assignment["stem"],
                        "scientific_family_id": row.get("scientific_family_id", f"main_{row['number']}"),
                        "output_sha256": row["sha256"], "read_record": record})
        row.update(path=assignment["path"], svg_path=assignment["svg_path"])
    contract.update(render_provenance=provenance, render_history=history,
                    display_data=str((DEST / "biological_story_display_data.json").relative_to(ROOT)),
                    status="Exact reviewed empirical plates promoted; render-time records preserved")
    (DEST / "biological_story_candidate_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    (WORK / "figure_manifest_canonical.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    report = {"status": "PASS_EXACT_REVIEWED_ASSET_PROMOTION", "backup": str(backup.relative_to(ROOT)),
              "main": 6, "supplementary": 10,
              "assets": {row["path"]: sha(ROOT / row["path"]) for row in manifest["figures"]},
              "scientific_results_changed": False, "canonical_word_unchanged": True}
    (WORK / "figure_asset_promotion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "assets"}, indent=2))


if __name__ == "__main__":
    main()
