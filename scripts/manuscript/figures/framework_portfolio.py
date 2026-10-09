"""Regenerate the approved framework-led portfolio from existing result inputs.

Selected renders stage separately and verify source/asset bytes before copying.
This dispatcher never fits a scientific model, reconstructs RNA or writes Word
or PowerPoint. Caption table references follow the explicit current family map.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import biological_story_views as V
import style as S

ROOT = S.ROOT
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
UV = Path("/home/bic/joonh/.local/bin/uv")
PUBLICATION_PATH = HERE / "publication_contract.json"
SOURCE_TABLE_FAMILIES = {1: 1, 2: 9, 3: 5, 4: 3, 5: 4, 6: 8, 7: 7, 8: 2, 9: 6}
SOURCE_SUPPLEMENTARY_FAMILIES = {1: 4, 2: 2, 3: 3, 4: 10, 5: 8, 6: 7}
READER_DATA = (
    ROOT
    / "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007"
)


def configure_publication(path):
    """Select an explicit reviewed catalogue through the supported source/caption loader."""
    global PUBLICATION_PATH
    from portfolio_captions import configure_publication as configure
    from render_selection_20261007 import load_selection
    data = json.loads(Path(path).read_text())
    # 8 October dispatch begin
    # Insertion-only block (run_frozen_20261007.strip_dispatch removes it to recover the
    # 7 October pinned bytes). The contract's selection schema chooses the loader.
    from run_frozen_20261007 import V2_SCHEMA, load_selection_live, selection_schema
    if selection_schema(data, ROOT) == V2_SCHEMA:
        from render_selection_20261008 import load_selection
    else:
        load_selection = load_selection_live
    # 20261008b dispatch begin
    from dispatch_20261008b import configure_loader
    load_selection = configure_loader(data, ROOT, load_selection)
    # 20261008b dispatch end
    # 8 October dispatch end
    load_selection(data, ROOT)
    configure(path)
    PUBLICATION_PATH = Path(path).resolve()
    return data


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(script, arguments):
    subprocess.run(
        [
            str(UV),
            "run",
            "--no-sync",
            "--quiet",
            str(ROOT / ".venv/bin/python"),
            str(HERE / script),
            *map(str, arguments),
        ],
        check=True,
        cwd=ROOT,
    )


def input_hashes(record):
    raw = record.get(
        "source_inputs", record.get("source_sha256", record.get("source_pins", {}))
    )
    return {
        str((ROOT / Path(path)).resolve()): (
            value["sha256"] if isinstance(value, dict) else value
        )
        for path, value in raw.items()
    }


def published_caption(caption, key):
    record = next(
        row
        for row in json.loads(PUBLICATION_PATH.read_text())["figures"]
        if row["key"] == key
    )
    if record.get("caption_numbering") == "display":
        translated = caption
    else:
        from scripts.manuscript.supplementary_table_metadata import load_numbering

        numbers = load_numbering()
        translated = re.sub(
            r"\bTable S([1-9])\b",
            lambda m: f"Table S{numbers[SOURCE_TABLE_FAMILIES[int(m[1])]]}",
            caption,
        )
        translated = re.sub(
            r"\b(Supplementary Figures? |Fig\. S)([1-6])",
            lambda m: (
                m[1]
                + str(V.supplementary_number(SOURCE_SUPPLEMENTARY_FAMILIES[int(m[2])]))
            ),
            translated,
        )
    if translated == record["caption"]:
        return translated
    override = record.get("caption_editorial_override", {})
    if (
        caption != override.get("source_text")
        or hashlib.sha256(caption.encode()).hexdigest()
        != override.get("source_text_sha256")
        or record["caption"] != override.get("published_text")
        or hashlib.sha256(record["caption"].encode()).hexdigest()
        != override.get("published_text_sha256")
        or not override.get("reason")
    ):
        raise ValueError(
            f"Rendered caption differs from reviewed publication contract: {key}"
        )
    return override["published_text"]


def install(builder, row, contract, destination, key, stem, source_stem=None):
    sources = input_hashes(row)
    for path, expected in sources.items():
        if sha(path) != expected:
            raise ValueError(f"Figure input changed after read: {path}")
    pairs = []
    for path_key, hash_key, suffix in (
        ("path", "sha256", ".png"),
        ("svg_path", "svg_sha256", ".svg"),
    ):
        source_value = row.get(path_key, row.get("png" if suffix == ".png" else "svg"))
        if source_value is None:
            source_name = source_stem or row.get("stem", Path(stem).name)
            source_value = Path(contract).parent / (source_name + suffix)
        source = Path(source_value)
        expected = row.get(
            hash_key, row.get("png_sha256" if suffix == ".png" else "svg_sha256")
        )
        if sha(source) != expected:
            raise ValueError(
                f"Rendered figure differs from its source record: {source}"
            )
        pairs.append((source, destination / (stem + suffix), expected))
    caption = published_caption(row["caption"], key)
    staged = []
    try:
        for source, target, expected in pairs:
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(
                prefix=".framework-plate-", dir=target.parent
            )
            os.close(handle)
            temp = Path(name)
            shutil.copy2(source, temp)
            staged.append((temp, target))
            if sha(temp) != expected or sha(source) != expected:
                raise ValueError(f"Figure changed during output staging: {source}")
        for temp, target in staged:
            os.replace(temp, target)
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)
    builder.INPUTS.update(
        {
            str(Path(path).relative_to(ROOT))
            if Path(path).is_relative_to(ROOT)
            else path: value
            for path, value in sources.items()
        }
    )
    builder.RENDERS[stem] = {
        "stem_at_render": stem,
        "source_contract": str(contract),
        "source_record_sha256": {str(contract): sha(contract)},
        "implementation_sha256_at_read": {
            str(Path(__file__).resolve()): sha(__file__),
            str(PUBLICATION_PATH): sha(PUBLICATION_PATH),
        },
        "source_sha256_at_read": sources,
        "source_asset_sha256_at_read": {
            str(source): expected for source, _, expected in pairs
        },
        "copied_asset_sha256": {str(target): sha(target) for _, target, _ in pairs},
        "caption_source_text": row["caption"],
        "published_caption": caption,
        "caption_table_reference_map": (
            {}
            if next(
                record
                for record in json.loads(PUBLICATION_PATH.read_text())["figures"]
                if record["key"] == key
            ).get("caption_numbering")
            == "display"
            else SOURCE_TABLE_FAMILIES
        ),
        "scientific_fit": False,
        "powerpoint_write": False,
    }


def render(builder, destination, mains, supplements):
    publication = json.loads(PUBLICATION_PATH.read_text())
    publication_sha = sha(PUBLICATION_PATH)
    reader_mode = publication.get("reader_refinement_20261007") is True
    from render_selection_20261007 import load_selection, normalize_record, render_arguments
    # 8 October dispatch begin
    # Insertion-only block. An 8 October contract renders through its own selection; a
    # 7 October contract keeps this function's original body, with code pins checked by
    # the live-equivalence loader, and may not overwrite the 8 October canonical plates.
    from run_frozen_20261007 import V2_SCHEMA, guard_canonical, load_selection_live, selection_schema
    # 20261008b dispatch begin
    from dispatch_20261008b import render_override
    override = render_override(publication, ROOT, PUBLICATION_PATH, destination)
    if override is not None:
        return override(builder, destination, mains, supplements, PUBLICATION_PATH)
    # 20261008b dispatch end
    if selection_schema(publication, ROOT) == V2_SCHEMA:
        from framework_portfolio_20261008 import render_portfolio
        return render_portfolio(builder, destination, mains, supplements, PUBLICATION_PATH)
    guard_canonical(PUBLICATION_PATH, destination)
    load_selection = load_selection_live
    # 8 October dispatch end
    revision, revision_pins = load_selection(publication, ROOT)
    requested_supplements = list(supplements)
    destination = Path(destination).resolve()
    work = (
        ROOT
        / ".scratchpad"
        / (
            "framework_portfolio_render_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        )
    )
    work.mkdir(parents=True)
    selected = set(mains)
    overridden_mains, overridden_supplements = set(), set()
    if revision is not None:
        requested = [f"figure{n}" for n in mains] + [f"supplementary{n}" for n in supplements]
        for key in requested:
            route = revision["routes"][key]
            if route["mode"] != "external":
                continue
            stage = work / key
            run(route["renderer"], render_arguments(route, revision, ROOT, stage))
            contract = stage / route["contract_file"]
            row = normalize_record(json.loads(contract.read_text()), stage, route, revision_pins)
            install(builder, row, contract, destination, key, route["display_key"])
            if key.startswith("figure"):
                overridden_mains.add(int(key.removeprefix("figure")))
            else:
                overridden_supplements.add(int(key.removeprefix("supplementary")))
        builder.INPUTS.update({str(Path(p).relative_to(ROOT)): h for p, h in revision_pins.items()})
    selected -= overridden_mains
    supplements = [n for n in supplements if n not in overridden_supplements]
    if reader_mode:
        chosen = sorted(selected & {2, 3, 5})
        if chosen:
            stage = work / "reader_main"
            run("reader_refinement_20261007.py", ["--out", stage, "--figures", *chosen])
            for number in chosen:
                contract = stage / f"figure{number}_contract.json"
                install(
                    builder,
                    json.loads(contract.read_text()),
                    contract,
                    destination,
                    f"figure{number}",
                    f"figure{number}",
                )
        if 2 in supplements:
            data_file = Path(
                publication.get(
                    "reader_supplement_data_file",
                    READER_DATA / "supplementary2.data.json",
                )
            )
            if not data_file.is_absolute():
                data_file = ROOT / data_file
            stage = work / "reader_supplement2"
            run(
                "reader_supplement_20261007.py",
                ["--data-file", data_file, "--output-dir", stage],
            )
            contract = stage / "contract.json"
            install(
                builder,
                json.loads(contract.read_text()),
                contract,
                destination,
                "supplementary2",
                f"supplementary/figure_S{V.supplementary_number(2)}",
                source_stem="figure_s2",
            )
    for script, domain, family, flag, source_stem in [
        (
            "framework_neuronal_regional_20261006.py",
            set() if reader_mode else {2, 3},
            2,
            "--include-s2",
            "figure_s2",
        ),
        (
            "framework_blood_bridge_time_20261006.py",
            {4, 6} if reader_mode else {4, 5, 6},
            10,
            "--supplementary4",
            "figure_S4",
        ),
    ]:
        if reader_mode and family == 2:
            continue
        chosen = sorted(selected & domain)
        if not chosen and family not in supplements:
            continue
        stage = work / str(min(domain))
        run(
            script,
            [
                "--out",
                stage,
                "--figures",
                *chosen,
                *([flag] if family in supplements else []),
            ],
        )
        jobs = [
            (f"figure{n}", f"figure{n}", stage / f"figure{n}_contract.json")
            for n in chosen
        ]
        if family in supplements:
            jobs.append(
                (
                    f"supplementary{family}",
                    f"supplementary/figure_S{V.supplementary_number(family)}",
                    (stage / "supplementary" if family == 10 else stage)
                    / f"{source_stem}_contract.json",
                )
            )
        for key, stem, contract in jobs:
            row = json.loads(contract.read_text())
            install(builder, row, contract, destination, key, stem)
    chosen_support = sorted(
        {4: 1, 8: 5}[family] for family in supplements if family in {4, 8}
    )
    if chosen_support:
        stage = work / "support"
        run(
            "six_figure_support_20261006.py",
            ["--out", stage, "--figures", *chosen_support],
        )
        contract = stage / "support_contract.json"
        rows = json.loads(contract.read_text())
        for row in rows["supplementary"]:
            row = dict(row)
            row["source_inputs"] = rows["source_sha256"]
            n = row["display_number"]
            family = {1: 4, 5: 8}[n]
            install(
                builder,
                row,
                contract,
                destination,
                f"supplementary{family}",
                f"supplementary/figure_S{V.supplementary_number(family)}",
            )
    V.B = builder
    S.OUT = destination
    S.start()
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    for family in supplements:
        if V.supplementary_number(family) in {3, 6}:
            V.supporting_functions()[family]()
    if sha(PUBLICATION_PATH) != publication_sha:
        raise ValueError(
            "Publication contract changed during selected figure rendering"
        )
    if any(sha(path) != expected for path, expected in revision_pins.items()):
        raise ValueError("Reviewed render-selection source changed during rendering")
    (work / "render_selection.json").write_text(
        json.dumps(
            {
                "mains": list(mains),
                "supplementary_families": requested_supplements,
                "ordinary_render_reconstructs_rna": False,
                "powerpoint_write": False,
                "scientific_fit": False,
                "reader_refinement_20261007": reader_mode,
                "reader_revision_selection": publication.get("render_selection_contract"),
                "overridden_main_figures": sorted(overridden_mains),
                "overridden_supplementary_families": sorted(overridden_supplements),
            },
            indent=2,
        )
        + "\n"
    )
