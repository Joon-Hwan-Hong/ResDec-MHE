"""Bind the approved six-figure draft to exact staged images and source contracts.

This prepares reporting metadata and a Word input manifest. It never changes
the Word master, original editable illustration, or scientific result arrays.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/six_figure_revision_20261006"
HERE = ROOT / "scripts/manuscript/figures"
sys.path.insert(0, str(HERE))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def curate(path, name=None):
    """Keep original read-time records byte-exact in the durable local bundle."""
    target = (
        ROOT
        / "outputs/canonical/manuscript_figures/six_figure_display/source_contracts"
        / (name or Path(path).name)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    assert sha(path) == sha(target)
    return rel(target)


def main():
    spec = read(WORK / "manuscript_spec/spec.json")
    publication = read(HERE / "publication_contract.json")
    old = {row["key"]: row for row in publication["figures"]}
    f235 = {
        row["number"]: row
        for row in read(WORK / "figures_f2_f3_f5/panel_contract.json")["main"]
    }
    support = {
        row["display_number"]: row
        for row in read(WORK / "support/support_contract.json")["supplementary"]
    }
    jobs = {
        1: {
            "A": "Molecular inputs and independent cohorts",
            "B": "Integrated brain and blood modelling routes",
            "C": "Biological questions",
        },
        2: {
            "A": "Cellular expression dependence",
            "B": "Gene expression–pathology interaction",
            "C": "SHISA6 expression, pathology and cognition",
            "D": "HES4 expression, pathology and cognition",
        },
        3: {
            "A": "Source-specific marker expression",
            "B": "Native annotation composition",
            "C": "Marker expression across ten regions",
            "D": "Cohort-specific gene interaction estimates",
        },
        5: {
            "A": "Serum-readable brain proteins and cognition",
            "B": "Measured brain VGF and pathology-adjusted cognition",
        },
    }
    captions = dict(zip(range(1, 7), [24, 35, 45, 52, 58, 70]))
    sources235 = curate(
        WORK / "figures_f2_f3_f5/source_manifest.json", "f235_source_manifest.json"
    )
    contract235 = curate(
        WORK / "figures_f2_f3_f5/panel_contract.json", "f235_panel_contract.json"
    )
    support_contract = curate(WORK / "support/support_contract.json")
    records, manifest = [], []
    out = WORK / "portfolio"
    (out / "supplementary").mkdir(parents=True, exist_ok=True)
    for number in range(1, 7):
        key = f"figure{number}"
        if number == 1:
            source = WORK / "framework/figure1.png"
            inputs = [
                rel(HERE / name)
                for name in (
                    "figure1_design.py",
                    "figure1_geometry.json",
                    "figure1_html.py",
                    "export_figure1_pptx.py",
                )
            ]
            inputs += [
                "outputs/canonical/manuscript_figures/figure1_assets_revised/asset_sources.json"
            ]
            panel_records = {
                p: {"artifacts": inputs, "contract": job, "fields": []}
                for p, job in jobs[1].items()
            }
        elif number in f235:
            row = f235[number]
            source = ROOT / row["path"]
            inputs = [
                contract235,
                sources235,
                rel(HERE / "biological_revision_20261006.py"),
            ]
            panel_records = {
                p: {
                    "artifacts": inputs + data.get("sources", []),
                    "contract": jobs[number][p],
                    "display_records": data,
                    "fields": data.get("fields", [data.get("field", "")]),
                }
                for p, data in row["panel_source_data"].items()
            }
        else:
            stem = "figure4_rna" if number == 4 else "figure6_timing"
            contract = WORK / "figures_f4_f6" / (stem + "_contract.json")
            data = read(contract)
            source = WORK / "figures_f4_f6" / (stem + ".png")
            inputs = [curate(contract), rel(HERE / "biological_rna_timing_20261006.py")]
            for original in data["source_inputs"]:
                path = Path(original)
                if path.is_relative_to(WORK / "figures_f4_f6"):
                    path = (
                        ROOT
                        / "outputs/canonical/manuscript_figures/six_figure_display/rna_timing"
                        / path.relative_to(WORK / "figures_f4_f6")
                    )
                if path.is_relative_to(ROOT / ".scratchpad"):
                    continue
                if path.is_file():
                    inputs.append(str(path))
            jobs[number] = data["panels"]
            panel_records = {
                p: {
                    "artifacts": inputs,
                    "contract": job,
                    "fields": [],
                    "display_contract": inputs[0],
                }
                for p, job in jobs[number].items()
            }
        caption = spec["revisions"][str(captions[number])]
        for data in panel_records.values():
            data["figure_estimand_and_decoding"] = caption
        records.append(
            {
                "key": key,
                "number": number,
                "display_number": number,
                "caption": caption,
                "panels": jobs[number],
                "sources": inputs,
                "panel_source_contracts": panel_records,
            }
        )
        for suffix in (".png", ".svg"):
            shutil.copy2(source.with_suffix(suffix), out / (key + suffix))
        manifest.append(
            {
                "key": key,
                "display_number": number,
                "path": rel(out / (key + ".png")),
                "svg_path": rel(out / (key + ".svg")),
                "sha256": sha(out / (key + ".png")),
                "svg_sha256": sha(out / (key + ".svg")),
                "image_paragraph": captions[number] - 1,
                "caption_paragraph": captions[number],
                "caption": caption,
            }
        )
    families = [4, 2, 3, 10, 8, 7]
    for number, family in enumerate(families, 1):
        key = f"supplementary{family}"
        cap_index = 180 + 2 * number
        row = support[number] if number in support else old[key]
        row = dict(row)
        if number in support:
            row["sources"] = [support_contract, *row["sources"]]
        row.update(
            key=key,
            number=family,
            display_number=number,
            caption=spec["revisions"].get(str(cap_index), old[key]["caption"]),
        )
        if number == 4:
            row["panels"] = {
                "A": "Adjustment and donor-reassignment controls",
                "B": "Paired cached brain-input reference",
            }
            row["panel_source_contracts"] = {
                p: {
                    "artifacts": row["sources"],
                    "fields": [],
                    "contract": text,
                    "figure_estimand_and_decoding": row["caption"],
                }
                for p, text in row["panels"].items()
            }
        records.append(
            {
                k: v
                for k, v in row.items()
                if k not in {"path", "svg_path", "sha256", "svg_sha256"}
            }
        )
        source = ROOT / (
            row["path"]
            if number in support
            else f"outputs/canonical/manuscript_figures/supplementary/figure_S{number}.png"
        )
        for suffix in (".png", ".svg"):
            target = out / "supplementary" / (f"figure_S{number}" + suffix)
            shutil.copy2(source.with_suffix(suffix), target)
        png = out / "supplementary" / f"figure_S{number}.png"
        manifest.append(
            {
                "key": key,
                "display_number": number,
                "path": rel(png),
                "svg_path": rel(png.with_suffix(".svg")),
                "sha256": sha(png),
                "svg_sha256": sha(png.with_suffix(".svg")),
                "image_paragraph": cap_index - 1,
                "caption_paragraph": cap_index,
                "caption": row["caption"],
            }
        )
    publication.update(
        version="2026-10-06-six-biological-main-figures",
        figures=records,
        design_plan="docs/plans/2026-10-06-six-figure-biological-revision-implementation.md",
        selection_reason="Each main figure supports a distinct biological question; retained functional controls occupy the existing six supplements.",
    )
    (HERE / "publication_contract.json").write_text(
        json.dumps(publication, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    assert len(manifest) == 12 and all(
        len(row["caption"].split()) <= 260 for row in manifest
    )
    (WORK / "figure_manifest.json").write_text(
        json.dumps(
            {
                "figures": manifest,
                "source_spec_sha256": sha(WORK / "manuscript_spec/spec.json"),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "main": 6,
                "supplementary": 6,
                "manifest": rel(WORK / "figure_manifest.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
