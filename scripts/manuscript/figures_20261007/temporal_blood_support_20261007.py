"""Replace only S6A with saved blood/RADC historical-outcome correspondence.

The frozen clinical-support renderer creates B/C and their original keys. A is
drawn from already recorded fold correlations/weighted means; its first key is
replaced. Portable B/C input JSON replaces the source loader without changing
their procedures or values. No scientific fit, score, correlation or null runs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

import cvd_check as CVD
import style as S

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = ROOT / ".scratchpad/reader_revision_20261007/temporal_s6/bundle"
BUNDLE_SHA256 = "ab74cf4a443f0d22b44e797b1055bb3898873559350d1c59880957c2130426ad"
BASE_MANIFEST_SHA256 = "6e5d05de9dc310f87cce15fcd0f72d7c8a7345ac532cd7b5ce35df56c5210f4e"
ARCHIVAL_CAPTION_SHA256 = "86ad28e2905ec22636a6ee6dda6861cc4d38c9c1a018acc639b2b840d9c73bd2"
CAPTION = (
    "Supplementary Figure 6 | Historical blood correspondence and clinical reference comparisons. "
    "A) Existing full-panel blood scores versus RADC's pathology-adjusted global historical-decline "
    "slope. The cognitive-level target was adjusted once on each assay roster (253 serum/346 stack "
    "donors); assay predictors used the original five outer folds. Grey circles are stored "
    "within-fold Spearman correlations in 248 serum/321 stack donors with RADC slopes; diamonds "
    "are n−3-weighted Fisher means (0.2083/0.1632). Local p-values use two-sided within-fold "
    "outcome permutation, without refitting scores (2,000 draws). The independently constructed "
    "RADC outcome supplies a historical comparison within the same cohort. These donors differ "
    "from the 194 outside-cohort serum-scoring donors. "
    "B) Five paired folds compare the earlier global cognitive composite with a scoring-fold-selected "
    "tissue predictor of pathology-adjusted level. The visit is closest to three years before death "
    "and retained at lag at least one year. Scoring counts are 52/56/55/53/55, totalling 271. "
    "Connectors pair fold estimates; both arms score the same donors. "
    "C) Four pathology-adjusted-level prediction arms. Serum fits 238/scores 186; SRM fits 256/scores "
    "333. The two-stage increases in r over cognitive assessment are 0.0002 and 0.0111, respectively. "
    "Lines join analysis conditions; shapes and line styles identify assays. RADC, Rush Alzheimer's "
    "Disease Center; SRM, selected reaction monitoring."
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(bundle: Path, base_source_manifest: Path | None = None):
    bundle = bundle.resolve()
    if sha(bundle / "bundle_manifest.json") != BUNDLE_SHA256:
        raise ValueError("Temporal S6 bundle manifest changed")
    manifest = json.loads((bundle / "bundle_manifest.json").read_text())
    for relative, digest in manifest["files"].items():
        if sha(bundle / relative) != digest:
            raise ValueError(f"Temporal S6 portable source changed: {relative}")
    base_path = base_source_manifest or bundle / "base_sources.json"
    if sha(base_path) != BASE_MANIFEST_SHA256:
        raise ValueError("Approved empirical base source manifest changed")
    base = json.loads(base_path.read_text())
    for relative, digest in {**base["source_sha256"], **manifest["render_dependency_sha256"]}.items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Approved clinical-support render source changed: {relative}")
    if sha(bundle / "archival_caption.txt") != ARCHIVAL_CAPTION_SHA256:
        raise ValueError("Captured archival caption changed")
    data = json.loads((bundle / "figure_S6.data.json").read_text())
    support = json.loads((bundle / "scoped_support.json").read_text())
    for row in data["A"]:
        original = support["blood_global_RADC"][row["arm"]]
        result = original["saved_readout"]
        expected = {
            "n": result["n"], "weighted_Fisher_rho": result["fold_wise_rho"],
            "p_within_fold_permutation": result["p_perm"],
            "five_original_fold_correlations": [result["per_fold"][str(f)]["rho"] for f in range(5)],
            "five_original_fold_n": [result["per_fold"][str(f)]["n"] for f in range(5)],
            "target_fit_n": original["score_protocol"]["target"]["n_fitted_on"],
        }
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError(f"Saved blood/RADC result changed: {row['arm']}")
        if row["n"] != len(original["vectors"]["blood_score"]):
            raise ValueError("Blood/RADC vector donor scope changed")
    if data["model_error_comparator_included"] or len(data["A"]) != 2:
        raise ValueError("Only the two approved blood/RADC arms belong in S6A")
    for key, name in (("B", "clinical_B"), ("C", "clinical_C")):
        if data[key] != json.loads((bundle / f"{name}.source.json").read_text()):
            raise ValueError(f"Clinical support panel {key} data changed")
    return data, manifest


def artist_signature(axis):
    """Capture actual retained plot data, geometry, marks and labels."""
    return {
        "position": list(map(float, axis.get_position().bounds)),
        "xlim": list(map(float, axis.get_xlim())), "ylim": list(map(float, axis.get_ylim())),
        "xticks": list(map(float, axis.get_xticks())), "yticks": list(map(float, axis.get_yticks())),
        "xlabel": axis.get_xlabel(), "ylabel": axis.get_ylabel(),
        "xticklabels": [t.get_text() for t in axis.get_xticklabels()],
        "yticklabels": [t.get_text() for t in axis.get_yticklabels()],
        "lines": [{"x": np.asarray(line.get_xdata()).tolist(), "y": np.asarray(line.get_ydata()).tolist(),
                   "colour": line.get_color(), "marker": line.get_marker(), "markersize": line.get_markersize(),
                   "linestyle": line.get_linestyle(), "linewidth": line.get_linewidth()}
                  for line in axis.lines],
        "text": [(t.get_text(), t.get_position(), t.get_fontsize()) for t in axis.texts],
    }


def render(bundle: Path, output: Path, base_source_manifest: Path | None = None) -> dict:
    data, manifest = load_bundle(bundle, base_source_manifest)
    output = output.resolve()
    if (ROOT / "outputs/canonical/manuscript_figures").resolve() in (output, *output.parents):
        raise ValueError("Render S6 to staging; root publishes reviewed canonical assets")
    output.mkdir(parents=True, exist_ok=True)
    import biological_story_views as V
    import build_portfolio as B

    S.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    original_loader, original_auc, original_finish, original_builder = B.load, B.matched_auc, V.finish, V.B
    original_output = S.OUT
    record = {}
    reads = {}
    ancestor_reads = {}

    def portable_loader(relative):
        entry = manifest["source_map"].get(relative)
        if entry is None:
            raise ValueError(f"Unapproved scientific source requested by S6: {relative}")
        reads[str((bundle / entry["portable_file"]).resolve())] = entry["sha256"]
        ancestor_reads[relative] = entry["sha256"]
        return json.loads((bundle / entry["portable_file"]).read_text())

    def draw_blood(axis):
        for y, row in zip((1, 0), data["A"]):
            axis.plot(row["five_original_fold_correlations"], np.full(5, y), "o",
                      color=S.C["field"], ms=4.2, alpha=0.8, linestyle="none", zorder=2)
            axis.plot(row["weighted_Fisher_rho"], y, "D", color=S.C["assay"],
                      ms=6, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        display_labels = {"stacked_346": "Combined blood score"}
        axis.set_yticks([1, 0], [f"{display_labels.get(row['arm'], row['label'])}\nn={row['n']} · p={row['p_within_fold_permutation']:.4f}" for row in data["A"]])
        axis.set_xlim(-0.12, 0.42)
        axis.set_ylim(-0.55, 1.55)
        axis.set_xlabel("Blood score–historical decline ρ")
        axis.axvline(0, color=S.C["field"], lw=0.7)
        S.grid(axis, "x")

    def capture_finish(fig, number, archival_caption, panels, sources, family=None):
        nonlocal record
        if number != 7 or family != "clinical_reference":
            raise ValueError("Unexpected clinical-support family")
        if hashlib.sha256((archival_caption + "\n").encode()).hexdigest() != ARCHIVAL_CAPTION_SHA256:
            raise ValueError("Archival source caption changed; it is distinct from the new display caption")
        for axis in fig.axes:
            B.model_names(axis)
            B.compact_counts(axis)
        retained_axes = [fig.axes[i] for i in (2, 3, 4, 5)]
        before = [artist_signature(axis) for axis in retained_axes]
        fig.delaxes(fig.axes[1])  # only the old A key
        handles = [Line2D([], [], color=S.C["field"], marker="o", linestyle="none", markersize=4.2, label="Within-fold correlation"),
                   Line2D([], [], color=S.C["assay"], marker="D", linestyle="none", markersize=6, label="Weighted Fisher mean")]
        V.key(fig, 0.83, 2.82, 6.03, handles, ncol=2)
        after = [artist_signature(axis) for axis in retained_axes]
        if before != after:
            raise ValueError("Retained B/C artists changed during S6A replacement")
        if len(CAPTION.split()) > 260 or any(axis.get_title() for axis in fig.axes):
            raise ValueError("Caption ceiling or no-subfigure-title requirement failed")
        fig.canvas.draw()
        overlaps = S.no_text_overlaps(fig)
        if overlaps:
            raise ValueError(f"S6 text overlap: {overlaps}")
        minfont = min(t.get_fontsize() for axis in fig.axes for t in S.drawn_texts(axis)) * 6.5 / fig.get_figwidth()
        if minfont < 7:
            raise ValueError("S6 text below7pt at Word width")
        # The existing scientific style writer checks frame/text extents and plate size.
        S.OUT = output
        paths = S.write(fig, "figure_S6")
        png, svg = paths
        new_image = np.asarray(Image.open(png).convert("RGB"))
        baseline = np.asarray(Image.open(bundle / "baseline_S6.png").convert("RGB"))
        # Everything below the replaced A and its key is an exact pixel-preservation check.
        crop_start = round(new_image.shape[0] * 3.08 / 8.5)
        if new_image.shape != baseline.shape or not np.array_equal(new_image[crop_start:], baseline[crop_start:]):
            raise ValueError("Retained S6B/C pixels differ from the approved frozen baseline")
        proofs = output / "proofs"
        proofs.mkdir(exist_ok=True)
        proof = Image.fromarray(new_image).resize((975, round(new_image.shape[0] * 975 / new_image.shape[1])), Image.Resampling.LANCZOS)
        proof.save(proofs / "figure_S6.normal.word-width.png")
        proof.convert("L").save(proofs / "figure_S6.grayscale.word-width.png")
        linear = CVD.linear(np.asarray(proof, float) / 255)
        for kind, matrix in CVD.SIM.items():
            simulated = CVD.gamma(linear @ (CVD.LMS2RGB @ matrix @ CVD.RGB2LMS).T)
            Image.fromarray(np.rint(simulated * 255).astype("uint8")).save(proofs / f"figure_S6.{kind}.word-width.png")
        (output / "figure_S6.caption.txt").write_text(CAPTION + "\n")
        (output / "figure_S6.data.json").write_bytes((bundle / "figure_S6.data.json").read_bytes())
        record = {
            "status": "PASS", "figure_key": "supplementary_figure_S6", "stem": "figure_S6",
            "caption": CAPTION, "caption_words": len(CAPTION.split()), "caption_word_count": len(CAPTION.split()),
            "source_bundle": str(bundle.resolve()), "source_bundle_sha256": BUNDLE_SHA256,
            "base_source_manifest_sha256": BASE_MANIFEST_SHA256, "archival_caption_sha256": ARCHIVAL_CAPTION_SHA256,
            "panel_letters": ["A", "B", "C"], "panels": {"A": "Blood/RADC historical construct correspondence", "B": "Unchanged paired prior-assessment folds", "C": "Unchanged two-stage clinical comparisons"},
            "source_inputs": {**reads, str((bundle / "scoped_support.json").resolve()): sha(bundle / "scoped_support.json")},
            "scientific_ancestor_sha256": {**ancestor_reads, "original_scoped_support": manifest["original_scoped_support_sha256"]},
            "renderer_path": str(Path(__file__).resolve()), "renderer_sha256": sha(Path(__file__).resolve()),
            "plate_inches": [7.25, 8.5], "word_width_inches": 6.5, "minimum_word_font_pt": minfont,
            "retained_B_C_artist_signatures_unchanged": before == after,
            "retained_B_C_signatures": before, "retained_B_C_pixels_exact": True,
            "retained_pixel_crop_start": crop_start, "baseline_png_sha256": manifest["baseline_S6_png_sha256"],
            "subfigure_titles": [], "text_overlap_probe": overlaps,
            "data_sha256": sha(output / "figure_S6.data.json"),
            "assets": {str(png): sha(png), str(svg): sha(svg)},
            "proofs": {str(p): sha(p) for p in sorted(proofs.glob("*.png"))},
            "scientific_fits": 0, "new_scores": 0, "new_correlations": 0, "new_nulls": 0,
            "A_mean_procedure": "Original stored n-minus3-weighted within-fold Fisher mean; not recomputed from rounded fold points",
            "model_error_comparator_included": False,
        }
        (output / "figure_S6.contract.json").write_text(json.dumps(record, indent=2) + "\n")

    try:
        B.load = portable_loader
        B.matched_auc = draw_blood
        V.finish = capture_finish
        V.B = B
        V.clinical_support()
    finally:
        B.load, B.matched_auc, V.finish, V.B = original_loader, original_auc, original_finish, original_builder
        S.OUT = original_output
        plt.close("all")
    if not record:
        raise ValueError("Clinical-support renderer did not deliver its expected plate")
    return copy.deepcopy(record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--base-source-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.check_only:
        load_bundle(args.bundle, args.base_source_manifest)
        print(json.dumps({"status": "PASS", "bundle_sha256": BUNDLE_SHA256, "scientific_execution": False}))
        return 0
    if args.output is None:
        parser.error("--output staging directory is required")
    record = render(args.bundle, args.output, args.base_source_manifest)
    print(json.dumps({k: record[k] for k in ("status", "caption_words", "minimum_word_font_pt", "retained_B_C_pixels_exact")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
