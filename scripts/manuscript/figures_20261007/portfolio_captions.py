"""Current captions and figure-builder interface, with stable family provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from portfolio_numbering import (
    SUPPLEMENTARY_FAMILIES,
    SUPPLEMENTARY_NUMBERS,
    supplementary_number,
    supplementary_stem,
)
from portfolio_sources import CONTRACT_PATH, PUBLICATION, RECORDS, SOURCE_CATALOG

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/canonical/manuscript_figures"
MAX_CAPTION_WORDS = 260
MAX_SUPPLEMENTARY_FIGURES = 6
MAIN_CAPTIONS = {n: RECORDS[f"figure{n}"]["caption"] for n in range(1, 7)}
MAIN_PANELS = {n: RECORDS[f"figure{n}"]["panels"] for n in range(1, 7)}
SUPP_CAPTIONS = {
    n: RECORDS[f"supplementary{n}"]["caption"] for n in SUPPLEMENTARY_FAMILIES
}
SUPP_PANELS = {
    n: RECORDS[f"supplementary{n}"]["panels"] for n in SUPPLEMENTARY_FAMILIES
}


def configure_publication(path):
    """Configure caption/source dictionaries for an explicit supported catalogue."""
    global CONTRACT_PATH
    import portfolio_sources as sources
    data = sources.configure_publication(path)
    CONTRACT_PATH = sources.CONTRACT_PATH
    MAIN_CAPTIONS.clear(); MAIN_CAPTIONS.update({n: RECORDS[f"figure{n}"]["caption"] for n in range(1, 7)})
    MAIN_PANELS.clear(); MAIN_PANELS.update({n: RECORDS[f"figure{n}"]["panels"] for n in range(1, 7)})
    SUPP_CAPTIONS.clear(); SUPP_CAPTIONS.update({n: RECORDS[f"supplementary{n}"]["caption"] for n in SUPPLEMENTARY_FAMILIES})
    SUPP_PANELS.clear(); SUPP_PANELS.update({n: RECORDS[f"supplementary{n}"]["panels"] for n in SUPPLEMENTARY_FAMILIES})
    return data


def validate_caption_caps(main=None, supplementary=None):
    selected = SUPP_CAPTIONS if supplementary is None else supplementary
    if len(selected) > MAX_SUPPLEMENTARY_FIGURES:
        raise ValueError(
            "Supplementary figure allocation exceeds the author's six-figure cap"
        )
    failures = []
    for family, captions in (
        ("Figure", MAIN_CAPTIONS if main is None else main),
        (
            "Supplementary family",
            SUPP_CAPTIONS if supplementary is None else supplementary,
        ),
    ):
        for number, caption in captions.items():
            count = len(caption.split())
            if count > MAX_CAPTION_WORDS:
                failures.append(f"{family} {number}: {count} > {MAX_CAPTION_WORDS}")
    if failures:
        raise ValueError("Caption limit exceeded: " + "; ".join(failures))


def write_map(input_hashes=None, rendered=None, out_dir=None):
    """Refresh current sources without claiming a metadata-only call rendered them."""
    from PIL import Image

    validate_caption_caps()
    destination = OUT if out_dir is None else Path(out_dir).resolve()
    destination.relative_to(ROOT)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "panel_caption_source_map.json"
    previous = json.loads(output.read_text()) if output.exists() else {}
    empirical_path = destination / "biological_story_candidate_contract.json"
    empirical = (
        json.loads(empirical_path.read_text()) if empirical_path.exists() else {}
    )
    hashes = (
        set(previous.get("source_sha256", {}))
        | set(empirical.get("source_sha256", {}))
        | set(input_hashes or {})
    )
    hashes.add(str(CONTRACT_PATH.relative_to(ROOT)))
    provenance = {
        **previous.get("render_provenance", {}),
        **empirical.get("render_provenance", {}),
        **(rendered or {}),
    }
    history = list(previous.get("render_history", []))
    for key, record in provenance.items():
        if not any(
            item.get("stem_at_render") == key and item.get("read_record") == record
            for item in history
        ):
            history.append({"stem_at_render": key, "read_record": record})
    framework_source = destination / "figure1.html_provenance.json"
    if framework_source.exists():
        framework = json.loads(framework_source.read_text())
        hashes.update(framework["source_sha256"])

    def entry(family, supplementary=False):
        key = f"supplementary{family}" if supplementary else f"figure{family}"
        specification = RECORDS[key]
        stem = supplementary_stem(family) if supplementary else key
        display = supplementary_number(family) if supplementary else family
        png, svg = destination / f"{stem}.png", destination / f"{stem}.svg"
        obj = {
            **specification,
            "number": display,
            "label": f"S{display}" if supplementary else str(display),
            "path": str(png.relative_to(ROOT)),
            "svg_path": str(svg.relative_to(ROOT)),
            "embedding_width_inches": 6.5,
            "source_provenance_key": stem,
        }
        if supplementary:
            obj.update(family_number=family, family_id=SUPPLEMENTARY_FAMILIES[family])
        hashes.update(specification["sources"])
        if png.exists():
            with Image.open(png) as im:
                obj["pixels"] = list(im.size)
                dpi = im.info.get("dpi")
                if not dpi or min(dpi) <= 0:
                    raise ValueError(f"Figure PNG lacks physical-size DPI metadata: {png}")
                obj["width_inches"] = im.width / dpi[0]
                obj["height_inches"] = im.height / dpi[1]
            obj["sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
        if svg.exists():
            obj["svg_sha256"] = hashlib.sha256(svg.read_bytes()).hexdigest()
        return obj

    main = [entry(n) for n in range(1, 7)]
    supplementary = [
        entry(n, True) for n in sorted(SUPPLEMENTARY_FAMILIES, key=supplementary_number)
    ]
    report = {
        "status": "Current biological-story portfolio; independent reviews pin the reviewed output hashes",
        "main": main,
        "supplementary": supplementary,
        "supplementary_family_to_number": SUPPLEMENTARY_NUMBERS,
        "supplementary_family_number_map": {
            str(n): supplementary_number(n) for n in SUPPLEMENTARY_FAMILIES
        },
        "source_contract_catalog": SOURCE_CATALOG,
        "active_design_plan": PUBLICATION["design_plan"],
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in sorted(hashes)
        },
        "render_provenance": provenance,
        "render_history": history,
        "hash_tracking_scope": "Current hashes of cumulative known display inputs and source contracts. Per-render records retain read-time identity. Map-only updates neither render marks nor certify their review.",
        "palette": {
            "model": "#0072B2",
            "tabular_base": "#D55E00",
            "sparse_population": "#E69F00",
            "neurons": "#009E73",
            "glia": "#CC79A7",
            "assay_readout": "#000000",
            "technical_runs": "#777777",
            "continuous_sequential": "bilbao",
            "signed_or_centred": "PuOr_r",
        },
        "display_data": str(
            (destination / "biological_story_display_data.json").relative_to(ROOT)
        ),
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


if __name__ == "__main__":
    write_map()
