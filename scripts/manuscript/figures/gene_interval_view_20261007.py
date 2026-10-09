"""Stage a Figure 2B interval-display variant from the sealed reader data.

The frozen reader constructs A/C/D/E unchanged. A bounded final-save callback
replaces only B's heatmap, its colour bar and its local q key with three forests.
No interval, coefficient, q, expression SD or fit is recalculated. The original
reader data/caption guards execute unchanged before the variant is saved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import reader_refinement_20261007 as R

GENES = ("SHISA6", "HES4", "GRM8")
POPULATION_LABELS = (
    "MGE", "CGE", "CT/6b", "Deep IT", "Upper IT",
    "LAMP5-LHX6/\nChandelier", "Deep NP",
)
XLIM = (-0.25, 0.40)
DEFAULT_OUT = R.ROOT / ".scratchpad/reader_revision_20261007/empirical/gene_interval_variant"
BASE_SOURCE_MANIFEST = R.ROOT / "outputs/canonical/manuscript_figures/framework_display/reader_revision_20261007/base_sources.json"
BASE_SOURCE_MANIFEST_SHA256 = "6e5d05de9dc310f87cce15fcd0f72d7c8a7345ac532cd7b5ce35df56c5210f4e"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def axis_signature(axis):
    """Exact signatures of the original unaffected plotting artists."""
    return plain({
        "position": axis.get_position().bounds,
        "limits": [axis.get_xlim(), axis.get_ylim()],
        "labels": [axis.get_xlabel(), axis.get_ylabel()],
        "ticks": [axis.get_xticks(), axis.get_yticks()],
        "tick_text": [[t.get_text() for t in axis.get_xticklabels()],
                      [t.get_text() for t in axis.get_yticklabels()]],
        "lines": [{"x": line.get_xdata(), "y": line.get_ydata(),
                   "colour": line.get_color(), "style": line.get_linestyle(),
                   "marker": line.get_marker(), "width": line.get_linewidth(),
                   "marker_face": line.get_markerfacecolor(),
                   "marker_edge": line.get_markeredgecolor(),
                   "marker_size": line.get_markersize()} for line in axis.lines],
        "collections": [{"offsets": c.get_offsets(), "array": c.get_array(),
                         "face_colours": c.get_facecolors(),
                         "edge_colours": c.get_edgecolors(),
                         "paths": [p.vertices for p in c.get_paths()]}
                        for c in axis.collections],
        "texts": [{"value": t.get_text(), "position": t.get_position(),
                   "font": t.get_fontsize(), "colour": t.get_color()}
                  for t in axis.texts],
    })


def draw_interval_columns(fig, rows):
    """Plot the original stored coefficients, intervals and global q marks."""
    populations = list(dict.fromkeys(row["cell_type"] for row in rows))
    lookup = {(row["cell_type"], row["gene"]): row for row in rows}
    assert len(rows) == 21 and len(populations) == 7 and len(lookup) == 21
    columns = []
    drawn = []
    for j, gene in enumerate(GENES):
        axis = R.ax(fig, 4.74 + 0.79 * j, 0.64, 0.68, 2.10)
        axis.axvline(0, color="#b3b3b3", lw=0.65)
        for i, population in enumerate(populations):
            row = lookup[(population, gene)]
            interval = row["scaled_ci95"]
            beta = row["scaled_beta"]
            assert len(interval) == 2 and XLIM[0] < interval[0] <= beta <= interval[1] < XLIM[1]
            filled = row["q_storey"] < 0.10
            line, = axis.plot(interval, [i, i], color=R.S.C["ink"], lw=1.0)
            point, = axis.plot(beta, i, "o", ms=4.0, color=R.S.C["ink"],
                               mfc=R.S.C["ink"] if filled else "white", mew=0.85)
            assert list(line.get_xdata()) == interval
            assert list(point.get_xdata()) == [beta]
            assert list(point.get_ydata()) == [i]
            drawn.append({"cell_type": population, "gene": gene,
                          "scaled_beta": beta, "scaled_ci95": interval,
                          "q_storey": row["q_storey"], "filled": filled,
                          "original_row": row["original_row"],
                          "expression_sd_ddof1": row["expression_sd_ddof1"],
                          "n": row["n"], "n_population_input": row["n_population_input"]})
        axis.set_xlim(XLIM)
        axis.set_ylim(6.55, -0.55)
        axis.set_xticks([-0.2, 0, 0.2], ["−0.2", "0", "0.2"])
        axis.set_yticks(range(7), POPULATION_LABELS if j == 0 else [])
        axis.tick_params(axis="y", length=0)
        axis.text(0.5, 1.065, gene, transform=axis.transAxes, ha="center",
                  va="bottom", fontsize=8.5, fontstyle="italic")
        R.S.grid(axis, "x")
        columns.append(axis)
    R.text(fig, 5.82, 3.03, "Slope change per expression SD", ha="center", fontsize=8.2)
    R.text(fig, 4.18, 3.35, "● q<0.10   ○ other q · Bars: 95% CI", fontsize=8.2)
    return columns, drawn


@contextmanager
def interval_save_callback(completion):
    original_finish = R.finish

    def finish(fig, stem, caption, data, purpose):
        assert stem == "figure2"
        rows = data["original_display"]["gene_interaction_scaled"]
        b = next(axis for axis in fig.axes if axis.images)
        expected = np.array([[r["scaled_beta"] for r in rows if r["cell_type"] == population]
                             for population in dict.fromkeys(r["cell_type"] for r in rows)])
        np.testing.assert_array_equal(b.images[0].get_array(), expected)
        cb = next(axis for axis in fig.axes if axis.get_xlabel() == "Slope change per expression SD")
        unaffected = [axis for axis in fig.axes if axis not in [b, cb]]
        assert len(unaffected) == 5  # A, C, two D plots and E.
        before = [axis_signature(axis) for axis in unaffected]
        q_key = next(t for t in fig.texts if t.get_text() == "● q<0.10   ○ other q")
        retained_texts = [t for t in fig.texts if t is not q_key]
        before_text = [(t.get_text(), t.get_position(), t.get_fontsize()) for t in retained_texts]
        b.remove(); cb.remove(); q_key.remove()
        _columns, drawn = draw_interval_columns(fig, rows)
        after = [axis_signature(axis) for axis in unaffected]
        after_text = [(t.get_text(), t.get_position(), t.get_fontsize()) for t in retained_texts]
        assert before == after and before_text == after_text
        completion.update({
            "untouched_panel_signatures": {"before": before, "after": after,
                                          "exact_equality": True,
                                          "panels": ["A", "C", "D upper", "D lower", "E"]},
            "untouched_figure_text_exact_equality": before_text == after_text,
            "B_original_source_rows": rows,
            "B_drawn_rows": drawn,
            "B_population_order": list(dict.fromkeys(r["cell_type"] for r in rows)),
            "B_gene_column_order": list(GENES), "B_common_xscale": list(XLIM),
            "B_q_interpretation": "Original global Storey q<0.10 determines fill; original robust 95% coefficient intervals are separate and have no new multiple-testing adjustment",
            "source_caption_guard": "Original frozen source text passed unchanged to original reader.finish",
            "published_caption_pending": "Root must decode coefficient positions and original robust 95% bars before choosing/publishing this variant",
        })
        original_finish(fig, stem, caption, data,
                        "Source-preserving Figure 2B original robust-interval display variant; A/C/D/E unchanged")
        record_path = R.OUT / "figure2_contract.json"
        record = json.loads(record_path.read_text())
        record.update({"variant": "gene_interval_view_20261007", "panel_replacement": "B only",
                       "interval_count": 21, "new_intervals": 0,
                       "display_transforms": "B alone: replace signed coefficient tiles with original stored coefficients and scaled robust 95% intervals on a common x-axis. Fill uses the same original global Storey q threshold. A/C/D/E geometry, values and styling unchanged.",
                       "published_caption_pending": completion["published_caption_pending"]})
        record_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")

    R.finish = finish
    try:
        yield
    finally:
        R.finish = original_finish


def render(out, data_root=R.DEFAULT_DATA, base_source_manifest=BASE_SOURCE_MANIFEST):
    out = Path(out).resolve()
    if not out.is_relative_to(R.ROOT / ".scratchpad"):
        raise ValueError("Interval variant stages only in scratch")
    base_source_manifest = Path(base_source_manifest).resolve()
    if sha(base_source_manifest) != BASE_SOURCE_MANIFEST_SHA256:
        raise ValueError("Approved base-source manifest changed")
    baseline = json.loads(base_source_manifest.read_text())
    if baseline.get("schema") != "reviewed-empirical-source-manifest-v1":
        raise ValueError("Unreviewed base-source manifest schema")
    frozen = {str(R.ROOT / path): expected
              for path, expected in baseline["source_sha256"].items()}
    if any(sha(path) != expected for path, expected in frozen.items()):
        raise ValueError("Frozen base empirical source changed")
    manifest_path = Path(data_root).resolve() / "bundle_manifest.json"
    if sha(manifest_path) != R.BUNDLE_SHA256:
        raise ValueError("Original bundle manifest changed")
    manifest = json.loads(manifest_path.read_text())
    pins = {str(manifest_path): sha(manifest_path), str(Path(__file__).resolve()): sha(__file__),
            str(Path(R.__file__).resolve()): sha(R.__file__),
            str(base_source_manifest): sha(base_source_manifest)}
    for relative, expected in manifest["runtime_shared_modules"].items():
        path = R.ROOT / relative
        if sha(path) != expected:
            raise ValueError("Pinned runtime shared module changed")
        pins[str(path)] = expected
    out.mkdir(parents=True, exist_ok=True)
    state = {name: getattr(R, name) for name in ["OUT", "DATA_ROOT", "MANIFEST", "PINS", "RECORDS", "CURRENT"]}
    caller_figures = set(plt.get_fignums())
    completion = {"status": "STAGED_VARIANT_FOR_COMPARISON", "scope": "Figure 2B only",
                  "scientific_fits": 0, "new_intervals": 0, "evaluation_runs": 0,
                  "frozen_source_before": frozen}
    try:
        R.OUT = out; R.DATA_ROOT = Path(data_root).resolve(); R.MANIFEST = manifest
        R.PINS = pins; R.RECORDS = []
        with matplotlib.rc_context():
            R.start()
            with interval_save_callback(completion):
                R.render2()
        original = R.DATA_ROOT / "figure2.data.json"
        assert sha(out / "figure2.data.json") == sha(original)
        assert all(sha(path) == expected for path, expected in R.PINS.items())
        completion["source_inputs"] = R.PINS.copy()
        completion["full_display_data_byte_identical"] = True
        completion["frozen_source_after"] = {path: sha(path) for path in frozen}
        assert completion["frozen_source_before"] == completion["frozen_source_after"]
        completion["asset_hashes"] = {str(out / name): sha(out / name) for name in
                                       ["figure2.png", "figure2.svg", "figure2.data.json", "figure2_contract.json"]}
        (out / "variant_completion.json").write_text(json.dumps(completion, indent=2, allow_nan=False) + "\n")
    finally:
        for name, value in state.items():
            setattr(R, name, value)
        for number in set(plt.get_fignums()) - caller_figures:
            plt.close(number)
    return completion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data-root", type=Path, default=R.DEFAULT_DATA)
    parser.add_argument("--base-source-manifest", type=Path, default=BASE_SOURCE_MANIFEST)
    args = parser.parse_args()
    report = render(args.out, args.data_root, args.base_source_manifest)
    print(json.dumps({"output": str(args.out.resolve()), "status": report["status"],
                      "interval_count": len(report["B_drawn_rows"]),
                      "unaffected_panels_exact": report["untouched_panel_signatures"]["exact_equality"],
                      "new_intervals": 0, "scientific_fits": 0}))
