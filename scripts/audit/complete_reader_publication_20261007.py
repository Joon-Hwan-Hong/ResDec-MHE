"""Bind approved display captions to exact staged render records and portable routes."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/reader_revision_20261007"
PRODUCTION = WORK / "production"
FINAL_DATA = ROOT / "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007"
FINAL_CONTRACTS = ROOT / "outputs/canonical/manuscript_figures/framework_display/source_contracts/reader_story_revision_20261007"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")


def original_record(job):
    key = job["key"]
    path = ROOT / job["path"]
    if key == "figure1":
        audit = read(WORK / "figure1/build_audit.json")
        geometry = WORK / "figure1/figure1.geometry.json"
        return dict(caption=job["caption"], source_inputs={str(geometry):sha(geometry),
                    str(ROOT / "scripts/audit/build_reader_figure1_20261007.py"):sha(ROOT / "scripts/audit/build_reader_figure1_20261007.py"),
                    **{a["original_path"]:a["sha256"] for a in audit["source_images"]}},
                    source_assets_manifest=str(ROOT / "outputs/canonical/manuscript_figures/framework_display/figure1_assets_medial_20261007/asset_sources.json"),
                    scientific_fits=0, plate_inches=[7.25,7.25*1320/1120])
    fresh = PRODUCTION / "normal11/source_contracts" / (png_stem(key) + ".json")
    if fresh.exists():
        record = read(fresh)
        if "supplementary" in record:
            rows = [r for r in record["supplementary"] if r["key"] == key]
            if len(rows) != 1:
                raise ValueError(f"Support-family source binding is not unique: {key}")
            row = copy.deepcopy(rows[0])
            row["source_inputs"] = record["source_sha256"]
            row["shared_source_wrapper_sha256"] = sha(fresh)
            return row
        return record
    if key == "figure2":
        return read(path.parent / "figure2_contract.json")
    if key == "figure3":
        return read(path.with_suffix(".contract.json"))
    if key == "supplementary7":
        return read(path.with_suffix(".contract.json"))
    return read(path.with_suffix(".source_contract.json"))


def png_stem(key):
    return key if key.startswith("figure") else "figure_S" + str({"supplementary4":1,
        "supplementary2":2,"supplementary3":3,"supplementary8":4,"supplementary10":5,"supplementary7":6}[key])


def main():
    publication = read(PRODUCTION / "publication_contract.final.json")
    jobs = read(WORK / "native/figures_manifest.json")["figures"]
    source_dir = PRODUCTION / "published_source_contracts"
    display_dir = PRODUCTION / "published_display_data"
    source_dir.mkdir(exist_ok=True)
    display_dir.mkdir(exist_ok=True)
    references = read(PRODUCTION / "render_selection.references.json")
    sys.path.insert(0, str(ROOT / "scripts/manuscript/figures"))
    from render_selection_20261007 import load_selection, normalize_record
    selection, selection_pins = load_selection({"render_selection_contract":references["staged"]}, ROOT)
    for job in jobs:
        key = job["key"]
        png = ROOT / job["path"]
        if sha(png) != job["sha256"]:
            raise ValueError(f"Reviewed native image changed: {key}")
        row = next(r for r in publication["figures"] if r["key"] == key)
        original = original_record(job)
        raw_file = PRODUCTION / "normal11/source_contracts" / (png_stem(key) + ".json")
        raw_producer = read(raw_file) if raw_file.exists() else copy.deepcopy(original)
        if selection["routes"][key]["mode"] == "external":
            actual = read(PRODUCTION / "normal11/actual_source_contracts.json")["contracts"][selection["routes"][key]["display_key"]]
            if sha(actual["actual_contract"]) != actual["sha256"]:
                raise ValueError("Actual normal-render contract changed")
            original = normalize_record(original, Path(actual["actual_contract"]).parent, selection["routes"][key], selection_pins)
            if original["sha256"] != job["sha256"]:
                raise ValueError("Normal-render source and reviewed native image differ")
        caption = job["caption"]
        archived = original["caption"]
        row.update(caption_numbering="display", caption_editorial_override=dict(
            source_text=archived, source_text_sha256=hashlib.sha256(archived.encode()).hexdigest(),
            published_text=caption, published_text_sha256=hashlib.sha256(caption.encode()).hexdigest(),
            reason="Approved source-exact scientific reader revision, panel decoding and final display numbering; archival renderer text preserved."))
        data = WORK / "figure1/figure1.geometry.json" if key == "figure1" else png.with_suffix(".data.json")
        if key != "figure1" and not data.is_file():
            data = PRODUCTION / "normal11/source_contracts" / (png_stem(key) + ".data.json")
        if not data.is_file():
            raise ValueError(f"Missing source-bound display data: {key}: {data}")
        display = display_dir / f"{key}.data.json"
        display.write_bytes(data.read_bytes())
        final_display = FINAL_DATA / "published_display_data" / display.name
        inputs = original.get("source_inputs", original.get("source_pins", original.get("source_sha256", {})))
        # Keep only actual file bindings; symbolic source names remain in the raw record.
        inputs = {str((ROOT / Path(p)).resolve()):h for p,h in inputs.items()
                  if (ROOT / Path(p)).is_file()}
        for p,h in inputs.items():
            expected = h["sha256"] if isinstance(h,dict) else h
            if sha(p) != expected:
                raise ValueError(f"Staged scientific/display source changed: {p}")
        contract_path = source_dir / f"{key}_source_contract.json"
        final_contract = FINAL_CONTRACTS / contract_path.name
        published = dict(figure_key=key, caption=caption, published_caption=caption,
                         caption_words=len(caption.split()), source_caption=archived,
                         normalized_render_record=copy.deepcopy(original), raw_producer_record=raw_producer, source_inputs=inputs,
                         display_data_file=str(final_display.relative_to(ROOT)), display_data_sha256=sha(display),
                         panel_letters=list(row["panels"]), panels=row["panels"],
                         png_sha256=sha(png), svg_sha256=sha(png.with_suffix(".svg")),
                         scientific_fits=0, evaluation_runs=0, source_contract_scope="Current displayed stored-data evidence; original read-time records retained.")
        write(contract_path,published)
        row["sources"] = sorted({*inputs, str(final_display.relative_to(ROOT)), str(final_contract.relative_to(ROOT))})
        field_map = {
            "figure3":dict(A=["psychad_primary.raw"], B=["psychad_primary.copath"],
                           C=["existing_F3.regional_original_summaries"], D=["existing_F3.count_distributions"],
                           E=["existing_F3.source_marker_observations"]),
            "figure2":dict(A=["original_display.population_expression_loss"], B=["original_display.gene_interaction_scaled"],
                           C=["SHISA6_MGE_observations","restored_mean_fits"], D=["original_display.slope_contrasts"],
                           E=["original_display.hes4_partial_association"]),
            "supplementary7":dict(A=["A"], B=["B"], C=["C"]),
        }
        row["panel_source_contracts"] = {letter:dict(source_contract=str(final_contract.relative_to(ROOT)),
            sources=row["sources"], fields=field_map.get(key,{}).get(letter,[]), contract=description,
            figure_estimand_and_decoding=caption) for letter,description in row["panels"].items()}
    portable = references.get("portable", references.get("final"))
    staged = references.get("staged")
    if portable is None or staged is None:
        raise ValueError(f"Unexpected reviewed route references: {references}")
    publication["render_selection_contract"] = portable
    write(PRODUCTION / "publication_contract.final.json",publication)
    staging = copy.deepcopy(publication)
    staging["render_selection_contract"] = staged
    write(PRODUCTION / "publication_contract.staged.json",staging)
    write(PRODUCTION / "publication_inputs.json",dict(
        files={str(p.relative_to(ROOT)):sha(p) for p in [PRODUCTION / "publication_contract.final.json",
              PRODUCTION / "publication_contract.staged.json", *sorted(source_dir.glob("*.json")), *sorted(display_dir.glob("*.json"))]},
        portable_selection=portable, staged_selection=staged, science_runs=0))
    print(json.dumps({"figures":len(jobs), "maximum_caption_words":max(len(r['caption'].split()) for r in publication['figures']),
                      "portable_selection":portable,"staged_catalog":str(PRODUCTION / "publication_contract.staged.json")}))


if __name__ == "__main__":
    main()
