"""Regenerate the biological portfolio with selected-plate and read-time provenance.

Empirical renders stage under .scratchpad. RNA reconstruction is an explicit,
separate command; ordinary plotting uses the verified observed-array cache.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import biological_story_views as V
import style as S

ROOT = S.ROOT
HERE = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"
RNA_CACHE = ROOT / "outputs/canonical/manuscript_figures/six_figure_display/rna_timing"


def _run(script, arguments):
    subprocess.run([str(PYTHON), str(HERE / script), *map(str, arguments)], check=True)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pins(paths):
    return {str(Path(path).resolve()): _sha(path) for path in paths}


def _implementation_pins(script):
    return _pins([Path(__file__), HERE / script, HERE / "style.py",
                  HERE / "biological_story_views.py", HERE / "build_portfolio.py"])


def _copy_pair(pairs, expected):
    """Check both source assets before writing, then pin the actual copied bytes."""
    source_pins = _pins([source for source, _ in pairs])
    for source, _ in pairs:
        actual = source_pins[str(Path(source).resolve())]
        if actual != expected[str(Path(source).resolve())]:
            raise ValueError(f"Rendered asset disagrees with its source contract: {source}")
    copied_pins = {}
    for source, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        actual = _sha(target)
        if actual != source_pins[str(Path(source).resolve())]:
            raise ValueError(f"Rendered asset changed while copying: {source}")
        copied_pins[str(target.resolve())] = actual
    return {"source_asset_sha256_at_read": source_pins,
            "copied_asset_sha256": copied_pins}


def _copy_record(row, destination, number):
    pairs, expected = [], {}
    for field, suffix in (("path", ".png"), ("svg_path", ".svg")):
        source = ROOT / row[field]
        target = destination / f"figure{number}{suffix}"
        pairs.append((source, target))
        expected[str(source.resolve())] = row["sha256" if field == "path" else "svg_sha256"]
    return _copy_pair(pairs, expected)


def render(builder, destination: Path, mains, supplements):
    """Called by the established portfolio CLI; no Word or PowerPoint write."""
    destination = Path(destination).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    work = ROOT / ".scratchpad" / f"biological_portfolio_render_{stamp}"
    work.mkdir(parents=True)
    stage235 = work / "f235"
    chosen = sorted(set(mains) & {2, 3, 5})
    if chosen:
        implementation = _implementation_pins("biological_revision_20261006.py")
        _run("biological_revision_20261006.py", ["--output-dir", stage235, "--figures", *chosen])
        contract = stage235 / "panel_contract.json"
        manifest_path = stage235 / "source_manifest.json"
        record = json.loads(contract.read_text())
        manifest = json.loads(manifest_path.read_text())
        metadata_pins = _pins([contract, manifest_path])
        for row in record["main"]:
            number = row["number"]
            assets = _copy_record(row, destination, number)
            builder.RENDERS[f"figure{number}"] = {
                "stem_at_render": f"figure{number}", "source_contract": str(contract),
                "source_manifest": str(manifest_path), "source_record_sha256": metadata_pins,
                "source_sha256_at_read": dict(manifest["full_file_sha256"]),
                "implementation_sha256_at_dispatch": implementation,
                "tensor_tracking_scope": manifest["tensor_tracking_scope"],
                "selected_tensor_slices_pinned_by": str(manifest_path), **assets,
            }
    chosen46 = sorted(set(mains) & {4, 6})
    if chosen46:
        if not RNA_CACHE.is_dir():
            raise FileNotFoundError("Verified RNA/timing display cache missing; reconstruct explicitly before plotting")
        stage46 = work / "f46"
        cache_files = sorted(path for path in RNA_CACHE.rglob("*") if path.is_file())
        cache_pins = _pins(cache_files)
        shutil.copytree(RNA_CACHE, stage46)
        cache_copy_pins = _pins([stage46 / path.relative_to(RNA_CACHE) for path in cache_files])
        if any(cache_pins[str(path.resolve())] != cache_copy_pins[str((stage46 / path.relative_to(RNA_CACHE)).resolve())]
               for path in cache_files):
            raise ValueError("Verified RNA/timing cache changed while staging")
        implementation = _implementation_pins("biological_rna_timing_20261006.py")
        _run("biological_rna_timing_20261006.py", ["--out", stage46,
             *(["--rna"] if 4 in chosen46 else []), *(["--timing"] if 6 in chosen46 else [])])
        for number, stem in ((4, "figure4_rna"), (6, "figure6_timing")):
            if number in chosen46:
                contract = stage46 / (stem + "_contract.json")
                record = json.loads(contract.read_text())
                pairs = [(stage46 / (stem + suffix), destination / f"figure{number}{suffix}")
                         for suffix in (".png", ".svg")]
                assets = _copy_pair(pairs, record["assets"])
                builder.RENDERS[f"figure{number}"] = {
                    "stem_at_render": f"figure{number}", "source_contract": str(contract),
                    "source_record_sha256": _pins([contract]),
                    "source_sha256_at_read": {name: meta["sha256"] for name, meta in record["source_inputs"].items()},
                    "implementation_sha256_at_dispatch": implementation,
                    "observed_array_cache": str(RNA_CACHE), "cache_source_sha256_at_copy": cache_pins,
                    "cache_copy_sha256_at_start": cache_copy_pins,
                    "cache_tracking_scope": "Copied frozen display-cache bytes; figure-specific dependencies remain in the pinned source contract",
                    **assets,
                }
    current_numbers = {V.supplementary_number(family) for family in supplements}
    selected_support = current_numbers & {1, 5}
    if selected_support:
        support = work / "support"
        implementation = _implementation_pins("six_figure_support_20261006.py")
        _run("six_figure_support_20261006.py", ["--out", support, "--figures", *sorted(selected_support)])
        contract = support / "support_contract.json"
        record = json.loads(contract.read_text())
        rows = {row["display_number"]: row for row in record["supplementary"]}
        for number in selected_support:
            row = rows[number]
            pairs = [(support / "supplementary" / (f"figure_S{number}" + suffix),
                      destination / "supplementary" / (f"figure_S{number}" + suffix)) for suffix in (".png", ".svg")]
            expected = {str(pairs[0][0].resolve()): row["sha256"],
                        str(pairs[1][0].resolve()): row["svg_sha256"]}
            assets = _copy_pair(pairs, expected)
            builder.RENDERS[f"supplementary/figure_S{number}"] = {
                "stem_at_render": f"supplementary/figure_S{number}",
                "source_contract": str(contract), "source_record_sha256": _pins([contract]),
                "source_sha256_at_read": dict(record["source_sha256"]),
                "implementation_sha256_at_dispatch": implementation, **assets,
            }
    V.B = builder
    S.OUT = destination
    S.start()
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    for family in supplements:
        if V.supplementary_number(family) not in {1, 5}:
            V.supporting_functions()[family]()
    (work / "render_selection.json").write_text(json.dumps({
        "mains": list(mains), "supplementary_families": list(supplements),
        "ordinary_render_reconstructs_rna": False, "powerpoint_write": False,
    }, indent=2) + "\n")
