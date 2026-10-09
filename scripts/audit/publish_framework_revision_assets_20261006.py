"""Install the exact reviewed framework-led reporting bundle after Word application.

This driver does not edit Word, render figures, fit models or write either
protected author PowerPoint. It requires the root's immutable reporting-bundle
pins and the native revision audit. The whole installation is staged before its
first canonical replacement. A partial failure is not automatically retried;
verified backups and the promotion journal identify the recovery state.

The reporting_bundle_review_pins.json interface uses candidate_sha256,
publication_contract_sha256, table_candidate_sha256, table_numbering_sha256,
pptx_sha256 and files {repository-relative-or-absolute source path: SHA256}.
Every copied source, including contracts and browser records, requires a file pin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/framework_reframing_20261006"
IMPL = WORK / "implementation"
DEST = ROOT / "outputs/canonical/manuscript_figures"
DISPLAY = DEST / "framework_display"
CONTRACT_DEST = DISPLAY / "source_contracts"
PUBLICATION_DEST = ROOT / "scripts/manuscript/figures/publication_contract.json"
MASTER = ROOT / "docs/manuscript/manuscript.docx"
TABLE = ROOT / "docs/manuscript/supplementary_tables.xlsx"
PPTX_SOURCE = WORK / "root/figure1/figure1_framework_concept.pptx"
PPTX_DEST = ROOT / "docs/manuscript/figure1_framework_20261006.pptx"
CSV_SOURCE = ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv"
CSV_DEST = CSV_SOURCE.with_name("supplementary_table_S3_complete_gene_consensus.csv")
CSV_FAMILIES = {
    1: ("cohort_characteristics", 1, 1),
    2: ("expression_zeroing", 8, 2),
    3: ("assay_rosters", 4, 5),
    4: ("tissue_benchmarks", 5, 7),
    5: ("annotation_purity", 3, 4),
    6: ("software_seeds", 9, 9),
    7: ("alternative_targets", 7, 6),
    8: ("tissue_accuracy", 6, 8),
}
ARCHIVE = DEST / "archive_20261006_before_framework_revision"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def atomic_json(value, destination):
    """Keep the recovery journal intact if its replacement is interrupted."""
    destination = Path(destination)
    handle, name = tempfile.mkstemp(prefix=".framework-journal-", dir=destination.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        temporary.write_bytes(encoded(value))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def resolved(path):
    return (ROOT / Path(path)).resolve()


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def package_equal(first, second):
    """Compare every uncompressed OOXML member; ZIP metadata is not content."""
    with zipfile.ZipFile(first) as a, zipfile.ZipFile(second) as b:
        names_a, names_b = a.namelist(), b.namelist()
        require(len(names_a) == len(set(names_a)), "Master has duplicate package members")
        require(len(names_b) == len(set(names_b)), "Candidate has duplicate package members")
        return set(names_a) == set(names_b) and all(a.read(n) == b.read(n) for n in names_a)


def walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from walk_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from walk_strings(item)


def relocate(value, translations):
    """Replace only explicitly mapped complete path strings, never substrings."""
    if isinstance(value, str):
        return translations.get(value, value)
    if isinstance(value, list):
        return [relocate(item, translations) for item in value]
    if isinstance(value, dict):
        return {key: relocate(item, translations) for key, item in value.items()}
    return value


def source_hashes(record):
    values = record.get("source_inputs", record.get("source_sha256", {}))
    return {
        str(resolved(path)): value["sha256"] if isinstance(value, dict) else value
        for path, value in values.items()
    }


def validate_master(candidate, expected):
    require(sha(MASTER) == expected, "Applied master differs from the requested reviewed master")
    require(package_equal(MASTER, candidate), "Applied master package differs from reviewed candidate")


def promote(expected_master_sha256):
    require(re.fullmatch(r"[0-9a-f]{64}", expected_master_sha256), "Expected master SHA256 is malformed")
    baseline = read(WORK / "root/protected_baseline.json")
    audit_path = IMPL / "native/revision_audit.json"
    audit = read(audit_path)
    audit_sha = sha(audit_path)
    pins_path = IMPL / "reporting_bundle_review_pins.json"
    pins = read(pins_path)
    pins_sha = sha(pins_path)
    files = {str(resolved(path)): value for path, value in pins["files"].items()}

    def pinned(path, expected=None):
        path = resolved(path)
        require(str(path) in files, f"Reporting source lacks a root-reviewed pin: {path}")
        actual = sha(path)
        require(actual == files[str(path)], f"Reporting source changed after root review: {path}")
        if expected is not None:
            require(actual == expected, f"Reporting source differs from its declared identity: {path}")
        return actual

    candidate = resolved(audit["candidate"])
    require(candidate.is_relative_to(IMPL / "native"), "Native candidate lies outside the reviewed staging directory")
    require(sha(candidate) == audit["candidate_sha256"] == pins["candidate_sha256"], "Native candidate identity differs between review records")
    validate_master(candidate, expected_master_sha256)
    spec, manifest_path = IMPL / "spec_resolved.json", IMPL / "figure_manifest.json"
    require(sha(spec) == audit["spec_sha256"], "Native assembly specification changed")
    require(sha(manifest_path) == audit["manifest_sha256"], "Native figure manifest changed")
    pinned(spec, audit["spec_sha256"])
    pinned(manifest_path, audit["manifest_sha256"])

    protected = {
        resolved(path): value for path, value in baseline.items()
        if path.endswith(".pptx")
    }

    def unchanged_incoming():
        validate_master(candidate, expected_master_sha256)
        require(sha(candidate) == pins["candidate_sha256"], "Reviewed candidate changed during promotion")
        require(sha(pins_path) == pins_sha, "Root reporting-review pins changed during promotion")
        require(sha(audit_path) == audit_sha, "Native revision audit changed during promotion")
        for path, expected in protected.items():
            require(sha(path) == expected, f"Protected PowerPoint changed: {path}")

    unchanged_incoming()
    require(sha(TABLE) == baseline[rel(TABLE)], "Incoming workbook changed")
    require(sha(PUBLICATION_DEST) == baseline[rel(PUBLICATION_DEST)], "Incoming publication contract changed")
    require(not ARCHIVE.exists(), "Promotion archive already exists; inspect its journal before any retry")
    require(not PPTX_DEST.exists(), "New editable Figure 1 destination already exists")
    require(not CSV_DEST.exists() or sha(CSV_DEST) == sha(CSV_SOURCE), "Existing Table S3 gene CSV differs; inspect before promotion")

    publication_path = IMPL / "publication_contract.json"
    publication_sha = pinned(publication_path, pins["publication_contract_sha256"])
    publication = read(publication_path)
    manifest = read(manifest_path)
    table_candidate = IMPL / "tables/supplementary_tables.xlsx"
    table_sha = pinned(table_candidate, pins["table_candidate_sha256"])
    numbering_path = IMPL / "supplementary_table_numbering.json"
    numbering_sha = pinned(numbering_path, pins["table_numbering_sha256"])
    table_numbers = read(numbering_path)["family_to_display"]
    require(table_numbers["gene_consensus"] == 3, "Gene-table companion filename requires reviewed display Table S3")
    require(all(table_numbers[family] == final for family, _, final in CSV_FAMILIES.values()), "Reporting CSV family assignment differs from reviewed table numbering")
    pptx_sha = pinned(PPTX_SOURCE, pins["pptx_sha256"])
    csv_sha = pinned(CSV_SOURCE)
    require(manifest["publication_contract_sha256"] == publication_sha, "Manifest publication contract binding changed")
    require(manifest["source_spec_sha256"] == sha(spec), "Manifest native specification binding changed")
    rows = manifest["figures"]
    specs = {row["key"]: row for row in publication["figures"]}
    require(len(rows) == len(specs) == 12, "Reviewed portfolio must contain exactly twelve unique figures")
    require(all(re.fullmatch(r"figure[1-6]|supplementary[1-9][0-9]*", key) for key in specs), "Publication contains an invalid figure key")
    require(len({row["key"] for row in rows}) == 12 and {row["key"] for row in rows} == set(specs), "Manifest/publication figure identities differ")
    require(sum(row["key"].startswith("figure") for row in rows) == 6, "Reviewed main count differs from six")
    require(sum(row["key"].startswith("supplementary") for row in rows) == 6, "Reviewed supplementary count differs from six")

    # All sources and generated metadata are staged before canonical replacement.
    with tempfile.TemporaryDirectory(prefix="framework-promotion-", dir=IMPL) as name:
        stage = Path(name)
        installations = {}

        def stage_source(source, destination, expected=None):
            source, destination = resolved(source), resolved(destination)
            require(destination.is_relative_to(ROOT), "Reporting destination lies outside the repository")
            expected = pinned(source, expected)
            require(destination not in installations, f"Duplicate installation target: {destination}")
            temp = stage / str(len(installations))
            shutil.copy2(source, temp)
            require(sha(temp) == expected == sha(source), f"Reporting source changed while staging: {source}")
            installations[destination] = {"stage": temp, "sha256": expected, "source": rel(source)}

        def stage_json(value, destination):
            destination = resolved(destination)
            require(destination.is_relative_to(ROOT), "Metadata destination lies outside the repository")
            require(destination not in installations, f"Duplicate generated metadata target: {destination}")
            temp = stage / str(len(installations))
            temp.write_bytes(encoded(value))
            installations[destination] = {"stage": temp, "sha256": sha(temp), "generated": True}

        # Freeze every incoming reporting CSV before overwriting any overlapping
        # numbered filename. Durable named snapshots preserve render-time source
        # identities even when those old filenames acquire a different family.
        translations = {}
        csv_copies = []
        for family_id, (family, incoming, final) in CSV_FAMILIES.items():
            source = CSV_SOURCE.parent / f"supplementary_table_{incoming}.csv"
            snapshot = DISPLAY / "reporting_source_csv" / f"{family}.csv"
            target = CSV_SOURCE.parent / f"supplementary_table_{final}.csv"
            expected = pinned(source)
            stage_source(source, snapshot, expected)
            stage_source(source, target, expected)
            translations[rel(source)] = rel(snapshot)
            translations[str(source)] = str(snapshot)
            csv_copies.append({
                "family_id": family_id, "scientific_family": family,
                "incoming_number": incoming, "final_display_number": final,
                "original_read_time_path": rel(source),
                "durable_original_copy": rel(snapshot),
                "current_display_csv": rel(target), "sha256": expected,
                "all_csv_bytes_estimates_headers_and_source_labels_unchanged": True,
            })
        stage_json({
            "scope": "Byte-exact reporting-CSV snapshots and filename renumbering; original read-time contracts remain unchanged",
            "copies": csv_copies,
        }, DISPLAY / "reporting_source_csv" / "relocation.json")
        obsolete_csv = CSV_SOURCE.parent / "supplementary_table_3.csv"
        obsolete_csv_sha = pinned(obsolete_csv)
        obsolete_snapshot = DISPLAY / "reporting_source_csv" / "annotation_purity.csv"
        require(obsolete_csv not in installations, "Obsolete incoming Table3 CSV is also a current installation target")

        contracts = sorted((IMPL / "source_contracts").glob("*.json"))
        require(contracts, "No reviewed source contracts present")
        for contract in contracts:
            target = CONTRACT_DEST / contract.name
            stage_source(contract, target)
            translations[rel(contract)] = rel(target)
            translations[str(contract)] = str(target)
            # Copy records verbatim; retain their read-time identities and inputs.
            for source, expected in source_hashes(read(contract)).items():
                require(sha(source) == expected, f"Render-time source changed: {source}")
        published = relocate(publication, translations)
        reverse = {target: source for source, target in translations.items()}
        require(relocate(published, reverse) == publication, "Contract relocation changed more than the explicit paths")
        scratch_prefix = str((IMPL / "source_contracts").relative_to(ROOT))
        require(not any(scratch_prefix in text for text in walk_strings(published)), "A publication contract source pointer was not relocated")
        stage_source(publication_path, DISPLAY / "reviewed_publication_contract.json", publication_sha)
        stage_json(published, PUBLICATION_DEST)
        stage_json({
            "reviewed_contract_sha256": publication_sha,
            "installed_contract_sha256": installations[PUBLICATION_DEST]["sha256"],
            "reviewed_contract_copy": rel(DISPLAY / "reviewed_publication_contract.json"),
            "path_translations": translations,
            "reverse_translation_recovers_exact_reviewed_json": True,
            "scientific_values_captions_panels_and_render_inputs_changed": False,
            "source_contract_copies_are_byte_exact": True,
        }, DISPLAY / "publication_contract_relocation.json")

        previous_map_path = DEST / "panel_caption_source_map.json"
        previous = read(previous_map_path) if previous_map_path.exists() else {}
        provenance, main, supplementary = {}, [], []
        source_names = {
            translations.get(text, text)
            for text in previous.get("source_sha256", {})
        }
        for row in rows:
            spec_row = specs[row["key"]]
            require(row["caption"] == spec_row["caption"], f"Manifest caption differs: {row['key']}")
            require(row["display_number"] == spec_row["display_number"], f"Manifest display number differs: {row['key']}")
            require(len(row["caption"].split()) <= 260, f"Caption exceeds the author's cap: {row['key']}")
            is_supplementary = row["key"].startswith("supplementary")
            stem = f"supplementary/figure_S{row['display_number']}" if is_supplementary else row["key"]
            for path_key, hash_key, suffix in (("path", "sha256", ".png"), ("svg_path", "svg_sha256", ".svg")):
                stage_source(row[path_key], DEST / (stem + suffix), row[hash_key])
            contract_names = {
                text for text in walk_strings(spec_row)
                if text in translations and resolved(text).parent == IMPL / "source_contracts"
            }
            require(contract_names, f"Figure lacks a reviewed source contract: {row['key']}")
            provenance[stem] = {
                "stem_at_render": stem,
                "scope": "Exact independently reviewed staged plates; unchanged original render-time source records copied durably",
                "source_record_sha256": {translations[text]: pinned(text) for text in sorted(contract_names)},
                "original_source_record_sha256": {text: pinned(text) for text in sorted(contract_names)},
                "source_asset_sha256_at_read": {row["path"]: row["sha256"], row["svg_path"]: row["svg_sha256"]},
                "copied_asset_sha256": {rel(DEST / (stem + ".png")): row["sha256"], rel(DEST / (stem + ".svg")): row["svg_sha256"]},
                "published_caption": row["caption"], "scientific_fit": False, "powerpoint_render": False,
            }
            original_inputs = {}
            for text in contract_names:
                original_inputs.update(source_hashes(read(resolved(text))))
            provenance[stem]["original_source_sha256_at_read"] = original_inputs
            provenance[stem]["source_sha256_at_read"] = {
                translations.get(path, path): expected
                for path, expected in original_inputs.items()
            }
            provenance[stem]["source_input_path_translations"] = {
                path: translations[path] for path in original_inputs
                if path in translations
            }
            entry = {
                **published["figures"][next(i for i, s in enumerate(publication["figures"]) if s["key"] == row["key"])],
                "number": row["display_number"], "label": f"S{row['display_number']}" if is_supplementary else str(row["display_number"]),
                "path": rel(DEST / (stem + ".png")), "svg_path": rel(DEST / (stem + ".svg")),
                "sha256": row["sha256"], "svg_sha256": row["svg_sha256"],
                "embedding_width_inches": 6.5, "source_provenance_key": stem,
            }
            from PIL import Image
            with Image.open(resolved(row["path"])) as image:
                entry.update(pixels=list(image.size), width_inches=7.25, height_inches=7.25 * image.height / image.width)
            if is_supplementary:
                entry.update(family_number=int(row["key"][len("supplementary"):]), family_id=spec_row["scientific_family_id"])
            (supplementary if is_supplementary else main).append(entry)
            source_names.update(relocate(spec_row["sources"], translations))
        main.sort(key=lambda item: item["number"])
        supplementary.sort(key=lambda item: item["number"])
        require([row["number"] for row in main] == [1, 2, 3, 4, 5, 6], "Main display numbering is not complete")
        require([row["number"] for row in supplementary] == [1, 2, 3, 4, 5, 6], "Supplementary display numbering is not complete")

        for artifact in ("figure1.html", "figure1.word-width.png", "figure1.browser.json", "figure1.geometry.json", "figure1.html_provenance.json"):
            stage_source(IMPL / "framework" / artifact, DEST / artifact)
        source_names.update(
            translations.get(text, text)
            for text in read(IMPL / "framework/figure1.html_provenance.json")["source_sha256"]
        )
        source_names.add(rel(PUBLICATION_DEST))
        source_identity = {}
        for text in sorted(source_names):
            path = resolved(text)
            source_identity[text] = installations[path]["sha256"] if path in installations else sha(path)
        history = list(previous.get("render_history", []))
        history.extend({"stem_at_render": stem, "read_record": value} for stem, value in provenance.items())
        caption_map = {
            **previous, "status": "Exact independently reviewed framework-led portfolio installed",
            "main": main, "supplementary": supplementary,
            "supplementary_family_to_number": publication["supplementary_family_to_display"],
            "supplementary_family_number_map": {str(row["family_number"]): row["number"] for row in supplementary},
            "source_contract_catalog": {f"{row['key']}{panel}": value for row in published["figures"] for panel, value in row["panel_source_contracts"].items()},
            "active_design_plan": publication["design_plan"],
            "source_sha256": source_identity, "render_provenance": provenance, "render_history": history,
            "display_data": rel(DEST / "biological_story_display_data.json"),
            "hash_tracking_scope": "Current reporting-source hashes and cumulative unchanged read-time history; no statistical rerun or hash-only source-record refresh",
            "palette": {
                "model": "#0072B2", "tabular_base": "#D55E00",
                "sparse_population": "#E69F00", "neurons": "#009E73",
                "glia": "#CC79A7", "assay_readout": "#000000",
                "technical_runs": "#777777", "continuous_sequential": "bilbao",
                "signed_or_centred": "PuOr_r",
            },
        }
        stage_json(caption_map, previous_map_path)
        stage_json({"status": "Exact reviewed framework-led portfolio", "main": [], "supplementary": [], "source_sha256": {}, "render_provenance": provenance, "display_data": rel(CONTRACT_DEST)}, DEST / "biological_story_candidate_contract.json")
        stage_json({"source_contracts": {contract.name: read(contract) for contract in contracts}, "reviewed_publication_contract_sha256": publication_sha}, DEST / "biological_story_display_data.json")
        stage_source(table_candidate, TABLE, table_sha)
        stage_source(numbering_path, ROOT / "docs/manuscript/supplementary_table_numbering.json", numbering_sha)
        stage_source(CSV_SOURCE, CSV_DEST, csv_sha)
        stage_source(PPTX_SOURCE, PPTX_DEST, pptx_sha)
        stage_json({"pptx_sha256": pptx_sha, "source": rel(PPTX_SOURCE), "root_reporting_review_pins_sha256": sha(pins_path), "scope": "Exact reviewed editable package copied; no regeneration; prior export sidecar is not asserted current"}, PPTX_DEST.with_suffix(".pptx.promotion.json"))

        # Recheck every reviewed source at the final boundary, not just staged bytes.
        for item in installations.values():
            if "source" in item:
                pinned(item["source"], item["sha256"])
        unchanged_incoming()
        require(sha(TABLE) == baseline[rel(TABLE)], "Workbook changed before reporting write boundary")
        require(sha(PUBLICATION_DEST) == baseline[rel(PUBLICATION_DEST)], "Publication contract changed before reporting write boundary")
        ARCHIVE.mkdir(parents=True, exist_ok=False)
        prior = {}
        # Preserve the entire live reporting layer and prior source-contract layer.
        archived_paths = {path for path in DEST.glob("*") if path.is_file()}
        archived_paths.update(path for path in (DEST / "supplementary").glob("*") if path.is_file())
        archived_paths.update(path for path in CONTRACT_DEST.rglob("*") if path.is_file())
        archived_paths.update(
            CSV_SOURCE.parent / f"supplementary_table_{incoming}.csv"
            for _, incoming, _ in CSV_FAMILIES.values()
        )
        archived_paths.update(path for path in installations if path.exists())
        for path in sorted(archived_paths):
            target = ARCHIVE / "repository" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            require(sha(path) == sha(target), f"Verified reporting backup failed: {path}")
            prior[rel(path)] = {"sha256": sha(path), "backup": rel(target)}
        shutil.copy2(pins_path, ARCHIVE / "reporting_bundle_review_pins.json")
        shutil.copy2(audit_path, ARCHIVE / "native_revision_audit.json")
        journal = {"status": "STAGED_WITH_VERIFIED_BACKUPS", "expected_master_sha256": expected_master_sha256, "candidate_sha256": pins["candidate_sha256"], "prior": prior, "planned": {rel(path): item["sha256"] for path, item in installations.items()}, "planned_removals": {rel(obsolete_csv): {"sha256": obsolete_csv_sha, "durable_original_copy": rel(obsolete_snapshot)}}, "removed": {}, "installed": {}, "not_previously_present": [rel(path) for path in installations if not path.exists()]}
        journal_path = ARCHIVE / "promotion_journal.json"
        atomic_json(journal, journal_path)
        for destination, item in installations.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            old = prior.get(rel(destination))
            require(sha(destination) == old["sha256"] if old else not destination.exists(), f"Canonical reporting path changed during promotion: {destination}")
            require(sha(item["stage"]) == item["sha256"], f"Staged reporting file changed: {destination}")
            handle, temp_name = tempfile.mkstemp(prefix=".framework-install-", dir=destination.parent)
            os.close(handle)
            temporary = Path(temp_name)
            try:
                shutil.copy2(item["stage"], temporary)
                require(sha(temporary) == item["sha256"], f"Copy changed reporting bytes: {destination}")
                if destination == PPTX_DEST:
                    os.link(temporary, destination)  # Never replace an author's new file.
                else:
                    os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            require(sha(destination) == item["sha256"], f"Installed reporting bytes differ: {destination}")
            journal["installed"][rel(destination)] = item["sha256"]
            journal["status"] = "INSTALLATION_IN_PROGRESS"
            atomic_json(journal, journal_path)
        unchanged_incoming()
        require(sha(CSV_SOURCE) == csv_sha, "Original full-precision gene table changed")
        require(sha(CSV_DEST) == csv_sha, "Current displayed Table3 gene companion was not installed")
        require(sha(obsolete_csv) == obsolete_csv_sha, "Obsolete incoming Table3 report changed before removal")
        require(sha(obsolete_snapshot) == obsolete_csv_sha, "Immutable annotation CSV snapshot differs before stale-report removal")
        obsolete_backup = resolved(prior[rel(obsolete_csv)]["backup"])
        require(sha(obsolete_backup) == obsolete_csv_sha, "Archived incoming Table3 report differs before removal")
        obsolete_csv.unlink()
        journal["removed"][rel(obsolete_csv)] = {
            "sha256_at_removal": obsolete_csv_sha,
            "archived_original": rel(obsolete_backup),
            "durable_original_copy": rel(obsolete_snapshot),
            "scope": "Obsolete live reporting filename; original estimates retained byte-exact in both copies",
        }
        atomic_json(journal, journal_path)
        journal["status"] = "PASS_EXACT_REVIEWED_REPORTING_PROMOTION"
        atomic_json(journal, journal_path)
        result = {
            "status": journal["status"], "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "master_sha256": sha(MASTER), "reviewed_candidate_sha256": sha(candidate),
            "uncompressed_word_package_equal": True, "protected_powerpoints_preserved": {rel(path): sha(path) for path in protected},
            "new_editable_pptx_sha256": sha(PPTX_DEST), "workbook_sha256": sha(TABLE),
            "gene_csv_original_and_display_copy_sha256": csv_sha,
            "numbered_reporting_csvs": csv_copies,
            "obsolete_live_reporting_csv_removed": journal["removed"],
            "reviewed_publication_contract_sha256": publication_sha,
            "installed_publication_contract_sha256": sha(PUBLICATION_DEST),
            "main": 6, "supplementary": 6, "assets_archive": rel(ARCHIVE),
            "scientific_result_files_changed": False, "ordinary_render_or_fit_executed": False,
        }
        (IMPL / "reporting_promotion.json").write_bytes(encoded(result))
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-master-sha256", required=True)
    args = parser.parse_args()
    promote(args.expected_master_sha256)


if __name__ == "__main__":
    main()
