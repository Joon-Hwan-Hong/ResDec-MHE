"""Resolve approved scientific families and stage the complete reporting bundle.

No Word master, author PowerPoint or scientific result is changed. Source and
caption records remain exact; final display numbers are explicit translations.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/framework_reframing_20261006/implementation"
HERE = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from supplementary_table_metadata import FAMILY_IDS, load_numbering, renumber_workbook


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def main():
    spec = read(WORK / "manuscript_spec/spec.json")
    if spec["pending_caption_figures"]:
        raise ValueError("Source-bound captions are incomplete")
    virtual = read(WORK / "manuscript_spec/virtual_paragraphs.json")
    from framework_revision_review_overlay_20261006 import apply

    spec, virtual = apply(spec, virtual)
    first = []
    for row in virtual:
        for family in re.findall(r"\{\{TABLE:([^}]+)\}\}", row["text"]):
            if family not in first:
                first.append(family)
    if set(first) != set(FAMILY_IDS.values()):
        raise ValueError("All nine scientific table families must be introduced")
    table_map = {family: n + 1 for n, family in enumerate(first)}
    supp_map = spec["supplementary_family_to_display"]

    def resolve(text):
        text = re.sub(
            r"\{\{TABLE:([^}]+)\}\}", lambda m: f"Table S{table_map[m[1]]}", text
        )
        text = re.sub(
            r"\{\{SUPFIG:([^}]+)\}\}", lambda m: f"Fig. S{supp_map[m[1]]}", text
        )
        # Caption/title family tokens need the full visible label.
        text = re.sub(r"^Table S([1-9]) \|", r"Supplementary Table \1 |", text)
        text = re.sub(r"^Fig\. S([1-6]) \|", r"Supplementary Figure \1 |", text)
        return text

    resolved = dict(spec)
    resolved["revisions"] = {
        key: resolve(text) for key, text in spec["revisions"].items()
    }
    resolved["insertions"] = [
        dict(row, text=resolve(row["text"])) for row in spec["insertions"]
    ]
    resolved["table_family_to_display"] = table_map
    resolved["source_spec_sha256"] = sha(WORK / "manuscript_spec/spec.json")
    dump(WORK / "spec_resolved.json", resolved)
    dump(
        WORK / "numbering.json",
        {
            "table_family_to_display": table_map,
            "supplementary_family_to_display": supp_map,
        },
    )
    dump(
        WORK / "resolved_virtual_paragraphs.json",
        [dict(row, text=resolve(row["text"])) for row in virtual],
    )
    (WORK / "resolved_candidate.txt").write_text(
        "\n\n".join(resolve(row["text"]) for row in virtual) + "\n"
    )

    publication = read(HERE / "publication_contract.json")
    old = {row["key"]: row for row in publication["figures"]}
    out = WORK / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    source_contracts = WORK / "source_contracts"
    source_contracts.mkdir(parents=True, exist_ok=True)
    manifest = []
    records = []

    def row_for_main(n):
        if n == 1:
            return {
                "path": str(WORK / "framework/figure1.png"),
                "svg_path": str(WORK / "framework/figure1.svg"),
                "source_inputs": read(WORK / "framework/figure1.html_provenance.json")[
                    "source_sha256"
                ],
                "panels": {
                    "A": "Cohort anatomy and provider embeddings",
                    "B": "Molecular input matrices",
                    "C": "Integrated prediction framework",
                    "D": "Schematic scientific output formats",
                },
            }, WORK / "framework/figure1.html_provenance.json"
        source = WORK / ("f23" if n in {2, 3} else "f456") / f"figure{n}_contract.json"
        return read(source), source

    def stage(
        key,
        display,
        row,
        source_contract,
        image_anchor,
        caption_anchor,
        supplement=False,
    ):
        stem = f"supplementary/figure_S{display}" if supplement else f"figure{display}"
        caption = resolved["revisions"].get(
            str(caption_anchor), resolve(old[key]["caption"])
        )
        if len(caption.split()) > 260:
            raise ValueError(f"Caption too long: {key}")
        png = Path(row.get("path", row.get("png")))
        svg = Path(row.get("svg_path", row.get("svg")))
        if not png.is_absolute():
            png = ROOT / png
        if not svg.is_absolute():
            svg = ROOT / svg
        for source, suffix in [(png, ".png"), (svg, ".svg")]:
            target = out / (stem + suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = row.get(
                "sha256" if suffix == ".png" else "svg_sha256",
                row.get(
                    "png_sha256" if suffix == ".png" else "svg_sha256", sha(source)
                ),
            )
            if sha(source) != expected:
                raise ValueError(f"Rendered source changed: {source}")
            shutil.copy2(source, target)
            if sha(target) != expected:
                raise ValueError(f"Figure copy changed: {target}")
        raw_sources = row.get("source_inputs", row.get("source_sha256", {}))
        paths = list(raw_sources) or row.get("sources", old[key]["sources"])
        curated = source_contracts / (key + "_source_contract.json")
        if source_contract is not None:
            shutil.copy2(source_contract, curated)
            if sha(source_contract) != sha(curated):
                raise ValueError("Source-contract copy changed")
            paths = [rel(curated), *paths]
        panels = row.get("panels", old[key]["panels"])
        record = {
            "key": key,
            "number": int(key.removeprefix("supplementary")) if supplement else display,
            "display_number": display,
            "caption": caption,
            "panels": panels,
            "sources": list(dict.fromkeys(paths)),
            "panel_source_contracts": {
                letter: {
                    "artifacts": list(dict.fromkeys(paths)),
                    "fields": [],
                    "contract": job,
                    "figure_estimand_and_decoding": caption,
                    "source_contract": rel(curated) if source_contract else None,
                }
                for letter, job in panels.items()
            },
        }
        raw_caption = row.get("caption")
        if raw_caption is None and str(caption_anchor) in spec.get(
            "caption_editorial_overrides", {}
        ):
            raw_caption = spec["caption_editorial_overrides"][str(caption_anchor)][
                "source_text"
            ]
        if raw_caption is not None:
            record["caption_editorial_override"] = {
                "source_text": raw_caption,
                "source_text_sha256": hashlib.sha256(raw_caption.encode()).hexdigest(),
                "published_text": caption,
                "published_text_sha256": hashlib.sha256(caption.encode()).hexdigest(),
                "reason": "Reviewed reader wording and explicit figure/table first-mention translations; scientific values and encodings preserved.",
            }
        if supplement:
            record["scientific_family_id"] = old[key].get("scientific_family_id")
        records.append(record)
        manifest.append(
            {
                "key": key,
                "display_number": display,
                "path": rel(out / (stem + ".png")),
                "svg_path": rel(out / (stem + ".svg")),
                "sha256": sha(out / (stem + ".png")),
                "svg_sha256": sha(out / (stem + ".svg")),
                "image_paragraph": image_anchor,
                "caption_paragraph": caption_anchor,
                "caption": caption,
            }
        )

    for n in range(1, 7):
        row, contract = row_for_main(n)
        anchors = spec["figure_anchors"][str(n)]
        stage(
            f"figure{n}",
            n,
            row,
            contract,
            anchors["image_paragraph"],
            anchors["caption_paragraph"],
        )
    support = read(WORK / "support/support_contract.json")
    support_rows = {row["number"]: row for row in support["supplementary"]}
    old_supp_display = {1: 4, 2: 2, 3: 3, 4: 10, 5: 8, 6: 7}
    for old_display, family in old_supp_display.items():
        key = f"supplementary{family}"
        writer_name = next(
            name
            for name, value in spec["supplementary_family_ids"].items()
            if value == family
        )
        display = supp_map[writer_name]
        cap_anchor = 180 + 2 * old_display
        if family == 2:
            contract = WORK / "f23/figure_s2_contract.json"
            row = read(contract)
        elif family == 10:
            contract = WORK / "f456/supplementary/figure_S4_contract.json"
            row = read(contract)
        elif family in support_rows:
            contract = WORK / "support/support_contract.json"
            row = dict(support_rows[family], source_inputs=support["source_sha256"])
        else:
            prior_map = read(ROOT / "outputs/canonical/manuscript_figures/panel_caption_source_map.json")
            historical = prior_map["render_provenance"][f"supplementary/figure_S{old_display}"]
            at_read = historical["source_sha256_at_read"]
            scientific_inputs = {}
            for path in old[key]["sources"]:
                if path.startswith("scripts/"):
                    continue
                if path not in at_read or sha(ROOT / path) != at_read[path]:
                    raise ValueError(f"Retained scientific source no longer matches its original render: {path}")
                scientific_inputs[path] = at_read[path]
            contract = WORK / f"retained_{key}_contract.json"
            row = dict(
                old[key],
                path=str(
                    ROOT
                    / f"outputs/canonical/manuscript_figures/supplementary/figure_S{old_display}.png"
                ),
                svg_path=str(
                    ROOT
                    / f"outputs/canonical/manuscript_figures/supplementary/figure_S{old_display}.svg"
                ),
            )
            row.update(source_inputs=scientific_inputs, original_render_provenance=historical,
                       preservation_scope="Existing reviewed PNG/SVG retained; original render-time record preserved verbatim. Scientific source bytes rechecked; historical implementation hashes are not refreshed.")
            row["sha256"] = sha(row["path"])
            row["svg_sha256"] = sha(row["svg_path"])
            dump(contract, row)
        stage(key, display, row, contract, cap_anchor - 1, cap_anchor, True)
    stable_sup_numbers = {
        old[key]["scientific_family_id"]: next(
            row["display_number"] for row in records if row["key"] == key
        )
        for key in old
        if key.startswith("supplementary")
    }
    publication.update(
        version="2026-10-06-framework-led-six-main-figures",
        figures=records,
        design_plan="docs/plans/2026-10-06-framework-led-manuscript-implementation.md",
        supplementary_family_to_display=stable_sup_numbers,
        selection_reason="Framework and cohorts, neuronal relationships, independent anatomy, ante-mortem modelling, measured molecular correspondence and cognitive target/timing form one scientific argument.",
    )
    dump(WORK / "publication_contract.json", publication)
    dump(
        WORK / "figure_manifest.json",
        {
            "figures": manifest,
            "source_spec_sha256": sha(WORK / "spec_resolved.json"),
            "publication_contract_sha256": sha(WORK / "publication_contract.json"),
        },
    )
    target = {family: table_map[name] for family, name in FAMILY_IDS.items()}
    report = renumber_workbook(
        WORK / "tables/supplementary_tables.cohorts.xlsx",
        WORK / "tables/supplementary_tables.xlsx",
        source_numbering=load_numbering(),
        target_numbering=target,
    )
    workbook = WORK / "tables/supplementary_tables.xlsx"
    with zipfile.ZipFile(workbook) as archive:
        members = [(info, archive.read(info.filename)) for info in archive.infolist()]
    changed = []
    for n, (info, payload) in enumerate(members):
        if (
            info.filename.startswith("xl/worksheets/")
            and b"canonical tissue hybrid" in payload
        ):
            members[n] = (
                info,
                payload.replace(
                    b"canonical tissue hybrid", b"canonical ResDec-MHE tissue predictor"
                ),
            )
            changed.append(info.filename)
    if len(changed) != 1:
        raise ValueError("Expected exactly one historical model-name note in workbook")
    with zipfile.ZipFile(workbook, "w") as archive:
        for info, payload in members:
            archive.writestr(info, payload)
    report["display_note_correction"] = {
        "parts": changed,
        "old": "canonical tissue hybrid",
        "new": "canonical ResDec-MHE tissue predictor",
        "scientific_cells_changed": False,
    }
    report["final_workbook_sha256"] = sha(workbook)
    dump(WORK / "tables/numbering_readback.json", report)
    dump(
        WORK / "supplementary_table_numbering.json",
        {
            "basis": "Approved framework-led manuscript first-mention order; all nine stable scientific families preserved",
            "family_to_display": table_map,
        },
    )
    print(
        json.dumps(
            {
                "main": 6,
                "supplementary": 6,
                "table_family_to_display": table_map,
                "supplementary_family_to_display": supp_map,
                "spec": rel(WORK / "spec_resolved.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
