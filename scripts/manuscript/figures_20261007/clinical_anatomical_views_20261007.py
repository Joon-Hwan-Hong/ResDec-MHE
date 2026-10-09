"""Render the reviewed clinical/anatomical Figure 3 from portable saved arrays.

PsychAD predictions/targets/metrics are copied from its source-verified full
framework primary ensembles. SEA-AD estimates, ROSMAP source counts and marker
profiles are copied unchanged from the preceding audited Figure 3 display data.
Only display quantiles, deterministic horizontal jitter and ECDF coordinates
are formed here. There is no fit, inference, correlation, null or model import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from PIL import Image

import cvd_check as CVD
import style as S

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = ROOT / ".scratchpad/reader_revision_20261007/clinical_f3/bundle"
BUNDLE_SHA256 = "b9fbfefa0816c7eafa5881bca89060a9c86360250291459210481b98de1c2f85"
PRIMARY_MANIFEST_SHA256 = "e23ca93fa3e46d960e01e3755d8dda001d7bc1bff096bf23cc01b6c7c1a9c4fa"
OUTPUT_REVIEW_SHA256 = "d848adac4c252443c21e43208c77fdf5510004e91efc801c6ddecf6ffb7a8d25"
PREVIOUS_F3_SHA256 = "6d43133a6cd8109af5524dbe35a3a71ec5f2f0a8c05bd70189b579f3f578a52c"
WIDTH, HEIGHT = 6.5, 8.98
SOURCE_GROUPS = ("dlpfc_only", "multiregion_only", "both")
SOURCE_LABELS = ("DLPFC only", "Multiregion only", "Both sources")
SOURCE_STYLES = ("-", "--", ":")
COPIED_FIELDS = (
    "regional_original_summaries", "count_distributions",
    "source_marker_observations", "sample_scope",
)
CAPTION = (
    "Figure 3 | Independent clinical and anatomical applications and source-resolved molecular profiles. "
    "A–B) Primary staging-composite full-framework predictions averaged over five frozen models "
    "in the same 762 PsychAD donors. A shows model scores at seven observed ratings oriented "
    "toward better cognition (−CDR). Points are donors with horizontal display jitter; boxes span "
    "the 25th–75th percentiles with median lines and no whiskers. Local n counts donors. "
    "B shows observed Braak/CERAD-adjusted −CDR against its separately trained route's score. "
    "Displayed Spearman ρ and R² are the original recorded metrics, without recalibration. "
    "C) Original correlations for five frozen ROSMAP models in each of ten SEA-AD regions; "
    "grey points reuse each region's donors and black marks are arithmetic means. Regional "
    "absolute-scale R² values are negative (Table S4). "
    "D) Assigned focal-group nucleus distributions in all 516 ROSMAP donors, including zeros; "
    "log1p spacing retains nucleus-count ticks. Source strata contain 405/71/40 donors. "
    "E) All 437 carrying donors: actual population-average SST/NOS1 expression coloured by NPY "
    "on shared scales, separated by the same input sources. Profiles summarize the mapped group, "
    "not individual-nucleus coexpression. CDR, clinical dementia rating; DFC, dorsolateral prefrontal; "
    "MTG/ITG/STG, middle/inferior/superior temporal; MEC/LEC, medial/lateral entorhinal; "
    "AnG, angular gyrus; FI, frontoinsular; HIP, hippocampus; V1C, primary visual cortex."
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(bundle: Path) -> tuple[dict, dict]:
    """Refuse changed inputs and verify serialization against audited NPZ arrays."""
    bundle = bundle.resolve()
    manifest_path = bundle / "bundle_manifest.json"
    if sha(manifest_path) != BUNDLE_SHA256:
        raise ValueError("Clinical F3 bundle manifest changed")
    manifest = json.loads(manifest_path.read_text())
    for relative, digest in manifest["files"].items():
        if sha(bundle / relative) != digest:
            raise ValueError(f"Clinical F3 portable source changed: {relative}")
    if sha(bundle / "provenance/psychad_full_manifest.json") != PRIMARY_MANIFEST_SHA256:
        raise ValueError("Full PsychAD scientific manifest changed")
    if sha(bundle / "provenance/psychad_completed_output_review.json") != OUTPUT_REVIEW_SHA256:
        raise ValueError("Completed PsychAD output review changed")
    if sha(bundle / "previous_figure3.data.json") != PREVIOUS_F3_SHA256:
        raise ValueError("Previous audited Figure 3 display data changed")
    data = json.loads((bundle / "figure3.data.json").read_text())
    previous = json.loads((bundle / "previous_figure3.data.json").read_text())
    if any(data["existing_F3"][key] != previous[key] for key in COPIED_FIELDS):
        raise ValueError("Existing regional/source Figure 3 values or order changed")
    review = json.loads((bundle / "provenance/psychad_completed_output_review.json").read_text())
    if (review["status"], review["n_frozen_forward_records"], review["n_ensembles"], review["n_donors"]) != ("PASS", 20, 4, 762):
        raise ValueError("PsychAD output review scope is not the completed full framework")
    for route in ("raw", "copath"):
        part = data["psychad_primary"][route]
        source = np.load(bundle / f"provenance/psychad_primary_{route}.npz", allow_pickle=True)
        if part["donor_order"] != source["val_subject_ids"].astype(str).tolist():
            raise ValueError(f"PsychAD {route} donor order changed")
        for key, original in (("observed_oriented_target", "y_true"), ("model_score", "prediction")):
            if not np.array_equal(np.asarray(part[key], float), source[original].astype(float)):
                raise ValueError(f"PsychAD {route} {key} changed")
        audited = next(r for r in review["ensembles"] if r["route"] == route and r["pathology_mode"] == "composite")
        if part["metrics"] != audited["metrics"] or part["source_npz_sha256"] != audited["sha256"]:
            raise ValueError(f"PsychAD {route} recorded metrics/source changed")
        if len(part["donor_order"]) != 762 or len(set(part["donor_order"])) != 762:
            raise ValueError(f"PsychAD {route} donor scope changed")
    if data["psychad_primary"]["raw"]["donor_order"] != data["psychad_primary"]["copath"]["donor_order"]:
        raise ValueError("PsychAD routes no longer share the same762 donors")
    return data, manifest


def place(fig, x, y, w, h):
    return S.place(fig, x, y, w, h)


def figtext(fig, x, y, value, **kwargs):
    return fig.text(x / WIDTH, 1 - y / HEIGHT, value, va="top", **kwargs)


def letter(fig, value, x, y):
    figtext(fig, x, y, value, fontsize=11, fontweight="bold")


def ecdf(axis, values, **kwargs):
    observed = np.sort(np.asarray(values, float))
    axis.step(observed, np.arange(1, len(observed) + 1) / len(observed), where="post", **kwargs)


def metric_text(axis, part):
    metrics = part["metrics"]
    axis.text(
        0.035, 0.97,
        f"ρ = {metrics['spearman']:.4f}\nR² = {metrics['R2']:.4f}".replace("-", "−"),
        transform=axis.transAxes, va="top", fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )


def render(bundle: Path, output: Path) -> dict:
    """Write a staging plate and source contract; canonical publication is separate."""
    data, manifest = load_bundle(bundle)
    output = output.resolve()
    if (ROOT / "outputs/canonical/manuscript_figures").resolve() in (output, *output.parents):
        raise ValueError("Render to a staging directory; root publishes the reviewed Figure 3")
    output.mkdir(parents=True, exist_ok=True)
    S.start()
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.7,
    })
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    raw, copath = (data["psychad_primary"][k] for k in ("raw", "copath"))
    existing = data["existing_F3"]

    letter(fig, "A", 0.08, 0.12)
    a = place(fig, 0.60, 0.56, 2.60, 1.96)
    observed = np.asarray(raw["observed_oriented_target"], float)
    scores = np.asarray(raw["model_score"], float)
    levels = raw["ordinal_levels"]
    quantile_records = []
    for i, level in enumerate(levels):
        indices = np.flatnonzero(observed == level)
        values = scores[indices]
        # Display positions only. Every y remains the exact saved model score.
        offset = ((indices * 0.6180339887498949) % 1 - 0.5) * 0.52
        a.scatter(i + offset, values, s=5.5, color=S.C["field"], alpha=0.39,
                  linewidths=0, zorder=2)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        a.add_patch(Rectangle((i - 0.29, q1), 0.58, q3 - q1,
                              facecolor="none", edgecolor=S.C["model"], linewidth=0.9, zorder=3))
        a.plot([i - 0.29, i + 0.29], [median, median], color=S.C["model"], lw=1.25, zorder=4)
        quantile_records.append({"oriented_CDR": level, "n": len(indices), "display_q25_q50_q75": [float(q1), float(median), float(q3)]})
    if [r["n"] for r in quantile_records] != raw["ordinal_donor_counts"]:
        raise ValueError("Raw PsychAD ordinal display counts changed")
    a.set_xticks(range(len(levels)), [f"{(0 if v == 0 else v):g}\nn={n}".replace("-", "−") for v, n in zip(levels, raw["ordinal_donor_counts"])])
    a.set_xlim(-0.6, len(levels) - 0.4)
    a.set_ylim(-3.85, 0.52)
    a.set_ylabel("Model score")
    a.set_xlabel("Observed −CDR (PsychAD)")
    S.grid(a)
    metric_text(a, raw)

    letter(fig, "B", 3.41, 0.12)
    b = place(fig, 3.97, 0.56, 2.23, 1.96)
    b.scatter(copath["observed_oriented_target"], copath["model_score"], s=6,
              color=S.C["model"], alpha=0.40, linewidths=0)
    b.set_ylabel("Model score")
    b.set_xlabel("Observed adjusted −CDR\n(PsychAD)")
    S.grid(b)
    metric_text(b, copath)
    b.text(0.97, 0.055, "n=762", ha="right", transform=b.transAxes, fontsize=8)

    letter(fig, "C", 0.08, 3.01)
    c = place(fig, 1.02, 3.24, 1.96, 2.10)
    regions = existing["regional_original_summaries"]
    if len(regions) != 10 or any(len(r["spearman"]) != 5 for r in regions):
        raise ValueError("SEA-AD fifty-reading scope changed")
    for i, region in enumerate(regions):
        c.scatter(region["spearman"], np.full(5, i), s=10, color="#999")
        c.plot(region["descriptive_five_model_mean"], i, "|", color=S.C["ink"], ms=7, mew=1.15)
    c.set_yticks(range(10), [f"{r['region']} · n={r['scored_donors']}" for r in regions])
    c.set_ylim(9.6, -0.6)
    c.set_xlabel("SEA-AD prediction–cognition ρ")
    S.grid(c, "x")

    letter(fig, "D", 3.42, 3.01)
    d = place(fig, 3.97, 3.24, 2.23, 2.10)
    for group, name, ls in zip(SOURCE_GROUPS, SOURCE_LABELS, SOURCE_STYLES):
        values = existing["count_distributions"][group]
        ecdf(d, np.log1p(values), color=S.C["ink"], ls=ls, lw=1.15, label=f"{name}; n={len(values)}")
    d.set_xticks(np.log1p([0, 1, 10, 100, 1000]), ["0", "1", "10", "100", "1000"])
    d.set_ylim(0, 1.03)
    d.set_ylabel("Donor fraction")
    d.set_xlabel("Assigned nuclei per donor")
    d.legend(loc="upper left", bbox_to_anchor=(-0.06, -0.31), handlelength=2.3, borderaxespad=0,
             labelspacing=0.35, fontsize=7.7)
    d.text(0.97, 0.05, "437 / 516 carrying donors", transform=d.transAxes,
           ha="right", fontsize=7.7)
    S.grid(d)

    letter(fig, "E", 0.08, 6.63)
    cmap = ListedColormap(np.loadtxt(bundle / "lajolla.txt"), name="lajolla")
    profiles = existing["source_marker_observations"]
    maxxy = max(max(profiles[s][key]) for s in SOURCE_GROUPS for key in ("SST", "NOS1"))
    maxc = max(max(profiles[s]["NPY"]) for s in SOURCE_GROUPS)
    for i, (group, name) in enumerate(zip(SOURCE_GROUPS, SOURCE_LABELS)):
        part = profiles[group]
        e = place(fig, 0.62 + 1.85 * i, 7.00, 1.41, 1.38)
        points = e.scatter(part["SST"], part["NOS1"], c=part["NPY"], cmap=cmap,
                           vmin=0, vmax=maxc, s=10, alpha=0.85, edgecolors="#777", linewidth=0.15)
        e.set_xlim(-0.08, maxxy + 0.08)
        e.set_ylim(-0.08, maxxy + 0.08)
        e.set_xticks([0, 2, 4])
        e.set_yticks([0, 2, 4])
        e.text(0, 1.12, f"{name} · n={part['n']}", transform=e.transAxes, fontsize=7.8, va="bottom")
        e.set_xlabel("SST expression", fontstyle="italic")
        if i == 0:
            e.set_ylabel("NOS1 expression", fontstyle="italic")
        S.grid(e)
    cb = fig.colorbar(points, cax=place(fig, 5.86, 7.00, 0.10, 1.38))
    cb.set_ticks([0, maxc], labels=["0", f"{maxc:.2f}"])
    cb.ax.tick_params(labelsize=7.7)
    cb.set_label("NPY expression", fontsize=8, fontstyle="italic", labelpad=4)

    fig.canvas.draw()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    renderer = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    outside = []
    for t in texts:
        bounds = t.get_window_extent(renderer).transformed(inv)
        if bounds.x0 < -0.015 or bounds.y0 < -0.015 or bounds.x1 > WIDTH + 0.015 or bounds.y1 > HEIGHT + 0.015:
            outside.append({"text": t.get_text(), "bounds_inches": list(bounds.bounds)})
    overlaps = S.no_text_overlaps(fig)
    minfont = min(t.get_fontsize() for t in texts)
    if outside or overlaps or minfont < 7 or len(CAPTION.split()) > 260:
        raise ValueError(f"Figure 3 geometry/caption failed: outside={outside}, overlaps={overlaps}, minfont={minfont}, caption_words={len(CAPTION.split())}")
    if any(axis.get_title() for axis in fig.axes):
        raise ValueError("Subfigure titles are excluded by the author")
    png, svg = (output / f"figure3.{ext}" for ext in ("png", "svg"))
    fig.savefig(png, dpi=450)
    fig.savefig(svg, metadata={"Date": None})
    (output / "figure3.caption.txt").write_text(CAPTION + "\n")
    shutil.copyfile(bundle / "figure3.data.json", output / "figure3.data.json")
    proofs = output / "proofs"
    proofs.mkdir(exist_ok=True)
    proof = Image.open(png).convert("RGB")
    proof = proof.resize((975, round(proof.height * 975 / proof.width)), Image.Resampling.LANCZOS)
    proof.save(proofs / "figure3.normal.word-width.png")
    proof.convert("L").save(proofs / "figure3.grayscale.word-width.png")
    linear = CVD.linear(np.asarray(proof, float) / 255)
    for kind, matrix in CVD.SIM.items():
        simulated = CVD.gamma(linear @ (CVD.LMS2RGB @ matrix @ CVD.RGB2LMS).T)
        Image.fromarray(np.rint(simulated * 255).astype("uint8")).save(proofs / f"figure3.{kind}.word-width.png")
    record = {
        "status": "PASS", "figure": "3", "panel_letters": ["A", "B", "C", "D", "E"],
        "subfigure_titles": [], "plate_inches": [WIDTH, HEIGHT], "word_width_inches": 6.5,
        "minimum_word_font_pt": minfont, "caption_words": len(CAPTION.split()),
        "renderer_path": str(Path(__file__).resolve()),
        "renderer_sha256": sha(Path(__file__).resolve()),
        "shared_style_sha256": sha(Path(S.__file__).resolve()),
        "CVD_helper_sha256": sha(Path(CVD.__file__).resolve()),
        "source_bundle": str(bundle.resolve()), "source_bundle_sha256": BUNDLE_SHA256,
        "upstream_guards": manifest["upstream_guards"], "copied_existing_F3_fields": list(COPIED_FIELDS),
        "previous_rank_matrix_retained_in_research_record": True,
        "raw_ordinal_quantile_display_records": quantile_records,
        "raw_points": 762, "adjusted_points": 762, "SEAAD_readings": 50,
        "source_ECDF_donors": 516, "source_marker_donors": 437,
        "geometry_outside": outside, "text_overlap_probe": overlaps,
        "display_transforms": ["Exact ordinal category positions", "Linear within-category display quantiles", "Deterministic index jitter", "Sorted original-count log1p ECDF", "Original marker palette normalization"],
        "scientific_fits": 0, "scientific_forwards": 0, "recalculated_scientific_metrics": 0,
        "new_nulls": 0, "KDE": False,
        "assets": {str(png): sha(png), str(svg): sha(svg)},
        "proofs": {str(p): sha(p) for p in sorted(proofs.glob("*.png"))},
    }
    (output / "figure3.contract.json").write_text(json.dumps(record, indent=2) + "\n")
    plt.close(fig)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.check_only:
        load_bundle(args.bundle)
        print(json.dumps({"status": "PASS", "bundle_sha256": BUNDLE_SHA256, "scientific_execution": False}))
        return 0
    if args.output is None:
        parser.error("--output staging directory is required")
    record = render(args.bundle, args.output)
    print(json.dumps({k: record[k] for k in ("status", "plate_inches", "minimum_word_font_pt", "caption_words")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
