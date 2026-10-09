"""Render two disposable biological-data views from preserved sources.

No statistical helper, model, bootstrap, null or fitted curve is executed. Protein
axes and gene estimates are read from their original results. Donor clouds read
the original pseudobulk entries and measured clinical variables, without refitting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/manuscript/figures"))
import style as S

from src.data.constants import CELL_TYPE_ORDER

OUT = ROOT / ".scratchpad/figure_rethink_20261005/prototypes"
FIT = ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference"
GENES = [("MGE interneuron", "SHISA6"), ("Deep-layer corticothalamic and 6b", "HES4")]
SOURCE_GLYPHS = {"dlpfc_only": "o", "multiregion_only": "s", "both": "^"}
METHODS = ["gcm_independence", "formal_mediation", "interaction_term_de", "quantile_regression"]
SOURCES: dict[str, str] = {}
TENSOR_SLICES: dict[str, dict] = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source(path):
    path = Path(path)
    SOURCES[str(path.relative_to(ROOT))] = sha(path)
    return path


def jload(rel):
    return json.loads(source(ROOT / rel).read_text())


def figure_text(fig, x, y, text, **kw):
    width, height = fig.get_size_inches()
    return fig.text(x / width, 1 - y / height, text, va="top", **kw)


def prepare_style():
    S.start()
    plt.rcParams.update({"font.size": 10.2, "axes.labelsize": 10.2,
                        "xtick.labelsize": 9.3, "ytick.labelsize": 9.3,
                        "legend.fontsize": 9.3})


def write_prototype(fig, stem):
    # The author requested this complete quantity name. All other label and
    # geometry checks remain the shared pipeline's checks.
    approved = {"Protein association with\npathology-adjusted cognition (r)"}
    normal = S.long_axis_labels
    def labels(figure):
        checks = normal(figure)
        for n, ax in enumerate(figure.get_axes()):
            if ax.get_ylabel() in approved:
                checks = [x for x in checks if not x.startswith(f"ax{n} ylabel ")]
        return checks
    S.long_axis_labels = labels
    try:
        return S.write(fig, stem)
    finally:
        S.long_axis_labels = normal


def readable_relevant():
    joined = jload("outputs/canonical/modalities_snapshot/readable_vs_relevant.json")
    scan = jload("outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json")
    assert scan["sex_adjusted"] is True
    primary = {row["protein"]: row for row in scan["rows"]}
    rows = joined["per_protein"]
    assert len(rows) == len(primary) == 67 and len({x["protein"] for x in rows}) == 67
    assert joined["axis_overlap_donors"] == 0
    for row in rows:
        stored = primary[row["protein"]]
        assert (row["readability_r"], row["readability_q_BH"], row["readability_n"]) == (
            stored["r"], stored["q_BH"], stored["n_heldout"])
        assert row["is_exp171_hit"] == (stored["q_BH"] < .05)
    hit = [row for row in rows if row["is_exp171_hit"]]
    assert len(hit) == 10
    # Two observed cognitive-direction examples supplement all ten readable hits.
    other = [row for row in rows if not row["is_exp171_hit"]]
    examples = [max(other, key=lambda x: (x["relevance_r"], x["protein"])),
                min(other, key=lambda x: (x["relevance_r"], x["protein"]))]
    names = {"VGF", "SYT12", "SYN1", "SYT1", "SV2B", *[row["protein"] for row in examples]}
    assert {"VGF", "SYT12"} <= names

    fig = plt.figure(figsize=(7.25, 5.85))
    figure_text(fig, .16, .12, "Measured brain proteins: serum predictability and cognition", fontsize=12)
    ax = S.place(fig, .90, .64, 6.10, 4.20)
    for supported in (False, True):
        selected = [row for row in rows if row["is_exp171_hit"] == supported]
        ax.scatter([x["readability_r"] for x in selected], [x["relevance_r"] for x in selected],
                   s=34, marker="o", facecolor=S.C["assay"] if supported else "white",
                   edgecolor=S.C["assay"] if supported else S.C["field"], lw=.8, zorder=3)
    ax.axhline(0, color=S.C["field"], lw=.7)
    ax.axvline(0, color=S.C["field"], lw=.7)
    ax.set_xlim(-.13, .315)
    ax.set_ylim(-.27, .315)
    ax.set_xlabel("Serum→brain protein prediction (r)")
    ax.set_ylabel("Protein association with\npathology-adjusted cognition (r)")
    S.grid(ax)
    # Label all ten supported proteins and the two explicitly selected examples.
    labels = {
        "VGF": (.222, .286), "SYT12": (.260, .190), "IGFBP5": (.104, -.233),
        "STX1A": (.065, .147), "SV2B": (.270, .018), "SYT1": (.248, .057),
        "STX4": (.259, -.023), "SYN1": (.247, -.080), "STX1B": (.247, -.049),
        "PADI2": (.187, -.128), "CD44": (.254, -.113), "GSTP1": (.196, -.163),
    }
    for row in rows:
        if row["protein"] in names:
            x, y = labels[row["protein"]]
            ax.annotate(row["protein"], xy=(row["readability_r"], row["relevance_r"]),
                        xytext=(x, y), fontsize=9.3, color=S.C["ink"],
                        arrowprops={"arrowstyle": "-", "color": S.C["field"], "lw": .55},
                        ha="left" if x >= row["readability_r"] else "right")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color="black", markersize=6,
                               label="Serum-prediction q < 0.05"),
                        Line2D([], [], marker="o", linestyle="", color=S.C["field"],
                               markerfacecolor="white", markersize=6, label="Other measured proteins")],
               loc="lower center", bbox_to_anchor=(.55, .06), ncol=2, frameon=False)
    caption = (
        "Prototype 1 | Serum access and cognitive relationships of measured brain proteins. "
        "Each point is one of 67 targeted SRM proteins. The horizontal coordinate is held-out Pearson "
        "correlation of sex-adjusted serum prediction with measured brain protein; the vertical coordinate "
        "is Pearson correlation of measured brain protein with the cross-fitted co-pathology-adjusted "
        "cognitive composite. These use disjoint donor sets: horizontal scoring counts range from 162 to "
        "195 outside-cohort donors, and vertical counts from 467 to 487 modelling-cohort donors. Filled "
        "points pass the horizontal scan's Benjamini–Hochberg q below 0.05; open points are its other "
        "proteins. VGF, SYT12, SYN1, SYT1 and SV2B are named alongside the strongest positive and negative "
        "vertical estimates among the other proteins, STX1A and IGFBP5. The vertical axis is an unadjusted "
        "protein/residual correlation within the 516-donor modelling pool. Protein names are measured protein "
        "labels. Lines connect labels to points; reference axes mark zero. The plot displays stored point "
        "estimates; their separate donor sets define two molecule-level relationships.")
    paths = write_prototype(fig, "protein_joint")
    return {"caption": caption, "paths": list(map(str, paths)), "rows": rows,
            "label_selection": "Five discussed supported proteins plus maximum/minimum signed y among the other 57; all 67 plotted and all ten support marks retained",
            "third_pathology_axis": "No per-protein pathology-association field in the retained joint artifact",
            "uncertainty": "No stored axis intervals; none generated"}


def gene_records():
    result = {key: {} for key in GENES}
    for method in METHODS:
        with source(FIT / method / "per_ct_gene.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["cell_type"], row["gene"]
                if key in result:
                    assert method not in result[key]
                    result[key][method] = row
    source_table = source(ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S2_complete_gene_consensus.csv")
    with source_table.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["cell_type"], row["gene"]
            if key not in result:
                continue
            result[key]["consensus"] = row
            for method in METHODS:
                for field, value in row.items():
                    if field.startswith(method + "__"):
                        assert value == result[key][method][field.split("__", 1)[1]]
    assert all(set(row) == {*METHODS, "consensus"} for row in result.values())
    assert all(int(row[method]["n_used"]) == 516 for row in result.values() for method in METHODS)
    return result


def donor_clouds():
    frame = pd.read_parquet(source(ROOT / "cache/metadata_cohort_filtered.parquet"))
    assert len(frame) == frame["ROSMAP_IndividualID"].astype(str).nunique() == 516
    genes = list(map(str, np.load(source(ROOT / "data/precomputed/gene_names.npy"), allow_pickle=True)))
    assert len(genes) == len(set(genes)) == 4785
    components = jload("outputs/canonical/interpretability/loco_donor_component_map.json")["assign"]
    meta = pd.read_csv(source(ROOT / "data/metadata_ROSMAP/metadata.csv"), low_memory=False)
    meta["ROSMAP_IndividualID"] = meta["ROSMAP_IndividualID"].astype(str)
    meta = meta.set_index("ROSMAP_IndividualID")
    ids = frame["ROSMAP_IndividualID"].astype(str).tolist()
    assert all(s in meta.index and s in components for s in ids)
    for field in ("cogn_global", "gpath"):
        assert np.array_equal(frame[field].to_numpy(float), meta.loc[ids, field].to_numpy(float))
    # These are the raw-cognition labels read by the canonical pipeline, not a residual or prediction.
    for fold in range(5):
        z = np.load(source(ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz"), allow_pickle=True)
        assert np.array_equal(z["y_true"], meta.loc[list(map(str, z["val_subject_ids"])), "cogn_global"].to_numpy(np.float32))
    indices = [(list(CELL_TYPE_ORDER).index(ct), genes.index(gene)) for ct, gene in GENES]
    result = []
    for _, row in frame.iterrows():
        sid = str(row["ROSMAP_IndividualID"])
        path = ROOT / "data/precomputed" / f"{sid}.pt"
        stat = path.stat()
        stored = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        assert stored["pseudobulk"].shape == (31, 4785)
        slice_rows = []
        for key, (ct, gene) in zip(GENES, indices):
            value = float(stored["pseudobulk"][ct, gene])
            present = bool(stored["cell_type_mask"][ct])
            assert np.isfinite(value) and np.isfinite(float(row["gpath"])) and np.isfinite(float(row["cogn_global"]))
            if not present:
                assert value == 0
            result.append({"subject_id": sid, "cell_type": key[0], "gene": key[1],
                           "expression": value, "present": present, "source_component": components[sid],
                           "gpath": float(row["gpath"]), "cogn_global": float(row["cogn_global"])})
            slice_rows.append((ct, gene, value, present))
        TENSOR_SLICES[str(path.relative_to(ROOT))] = {
            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "shape": list(stored["pseudobulk"].shape), "entries": slice_rows,
            "selected_slice_sha256": hashlib.sha256(json.dumps(slice_rows).encode()).hexdigest()}
    assert len(result) == 1032
    return result


def gene_direction():
    records = gene_records()
    donors = donor_clouds()
    fig = plt.figure(figsize=(7.25, 8.95))
    figure_text(fig, .16, .12, "Observed donor variation and distinct gene-association effects", fontsize=12)
    for i, (ct, gene) in enumerate(GENES):
        left = .73 + 3.37 * i
        label = "MGE interneurons" if i == 0 else "Deep-layer CT/6b"
        figure_text(fig, left - .50, .49, "AB"[i], fontsize=12, fontweight="bold")
        figure_text(fig, left, .49, "$\\it{" + gene + "}$ · " + label, fontsize=11.1)
        ax = S.place(fig, left, .85, 2.87, 1.77)
        rows = [row for row in donors if row["gene"] == gene]
        norm = Normalize(0, max(row["expression"] for row in rows))
        for component, marker in SOURCE_GLYPHS.items():
            for present in (False, True):
                group = [row for row in rows if row["source_component"] == component and row["present"] == present]
                ax.scatter([x["gpath"] for x in group], [x["cogn_global"] for x in group],
                           c=[x["expression"] for x in group] if present else None,
                           cmap="cividis" if present else None, norm=norm if present else None,
                           facecolors=None if present else "none", edgecolors=None if present else "#555555",
                           marker=marker, s=10, linewidths=.45, alpha=.64 if present else .48)
        ax.set_xlim(0, max(row["gpath"] for row in donors) * 1.05)
        ax.set_ylim(min(row["cogn_global"] for row in donors) - .1, max(row["cogn_global"] for row in donors) + .1)
        ax.set_xlabel("Global AD pathology")
        ax.set_ylabel("Measured cognition" if i == 0 else "")
        S.grid(ax)
        color = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="cividis"),
                            cax=S.place(fig, left, 3.10, 2.87, .10), orientation="horizontal")
        color.set_label("Mean log-normalized expression", labelpad=2)
        color.ax.tick_params(labelsize=8.9, length=2)
    handles = [Line2D([], [], marker=m, linestyle="", color="#333333", markersize=5, label=label)
               for (_, m), label in zip(SOURCE_GLYPHS.items(), ["DLPFC input", "Multiregion input", "Both inputs"])]
    handles += [Line2D([], [], marker="o", markerfacecolor="none", linestyle="", color="#555555",
                       markersize=5, label="No population input")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .597), ncol=4,
               frameon=False, fontsize=8.9, handletextpad=.4, columnspacing=.7)

    method_layout = [
        ("gcm_independence", "C", .74, 4.43, "Partial association", "Residual-product T", "T_stat", None),
        ("formal_mediation", "D", 4.10, 4.43, "Mediation estimate", "ACME", "acme", "acme"),
        ("interaction_term_de", "E", .74, 6.64, "Pathology-by-expression slope", "Interaction coefficient", "beta_interaction", "beta_interaction"),
        ("quantile_regression", "F", 4.10, 6.64, "Conditional-percentile difference", "90th − 50th coefficient", "delta_beta", "delta_beta"),
    ]
    for method, letter, left, top, heading, ylabel, field, interval in method_layout:
        figure_text(fig, left - .50, top - .39, letter, fontsize=12, fontweight="bold")
        figure_text(fig, left, top - .39, heading, fontsize=10.3)
        ax = S.place(fig, left, top, 2.87, 1.34)
        ax.axhline(0, color=S.C["field"], lw=.7)
        for i, key in enumerate(GENES):
            row = records[key][method]
            value = float(row[field])
            if interval:
                ax.plot([i, i], [float(row[interval + "_ci_lo_95"]), float(row[interval + "_ci_hi_95"])],
                        color="black", lw=1.3)
            ax.plot(i, value, "o", color="black", mfc="black" if float(row["q_storey"]) < .1 else "white", ms=6, zorder=3)
            if method == "interaction_term_de":
                quantile = records[key]["quantile_regression"]
                for shift, column, marker in [(-.22, "delta_tau05", "s"), (.22, "delta_tau09", "^")]:
                    ax.plot(i + shift, float(quantile[column]), marker=marker, color="#555555", ms=5,
                            linestyle="", mfc="#555555", zorder=3)
        ax.set_xlim(-.5, 1.5)
        ax.set_xticks([0, 1], ["SHISA6", "HES4"])
        for tick in ax.get_xticklabels():
            tick.set_fontstyle("italic")
        ax.set_ylabel(ylabel)
        S.grid(ax)
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", color="black", label="Method q < 0.10"),
                        Line2D([], [], marker="o", linestyle="", color="black", markerfacecolor="white", label="Other method q"),
                        Line2D([], [], marker="s", linestyle="", color="#555555", label="50th-percentile slope"),
                        Line2D([], [], marker="^", linestyle="", color="#555555", label="90th-percentile slope")],
               loc="lower center", bbox_to_anchor=(.52, .004), ncol=2, frameon=False,
               fontsize=8.9, columnspacing=1.0)
    caption = (
        "Prototype 2 | Measured donor variation and separate association estimands. A/B) Panels show raw "
        "global pathology and cognition for the same 516 donors; shade gives mean log-normalized expression "
        "of SHISA6 in MGE interneurons or HES4 in deep-layer corticothalamic/6b neurons. Source shapes identify "
        "RNA-input components; hollow points have a false recorded population-input mask. Colour scales are separate by gene. "
        "These are measured observations with no fitted curves. C) GCM standardized residual-product T after "
        "separate linear pathology adjustment. D) ACME pathology–expression–cognition product with stored "
        "BCa donor-bootstrap 95% interval. E) Mean-model pathology-by-expression coefficient with stored "
        "normal HC3 95% interval, plus the original 50th/90th conditional-percentile interaction coefficients. "
        "F) Their 90th-minus-50th difference with the stored analytic iid cross-quantile 95% interval. Filled/open "
        "circles identify each method's global Storey q below 0.10 or otherwise. The separate square/triangle "
        "coefficients have no individual intervals or q encoded. Each original method uses all 516 donors, "
        "raw cognitive-composite and native pathology scales, and normalized-log expression. The four "
        "ordinates retain their own units and ranges. GCM T is dimensionless; ACME is cognition per pathology "
        "unit; mean/quantile interaction coefficients are cognition per pathology-times-expression unit. "
        "MGE, medial ganglionic eminence; CT, corticothalamic. Separate effect signs retain their distinct "
        "observational estimands.")
    paths = write_prototype(fig, "gene_direction")
    return {"caption": caption, "paths": list(map(str, paths)),
            "records": {ct + "/" + gene: record for (ct, gene), record in records.items()},
            "observed_rows": donors, "fitted_curves": False,
            "source_counts": dict(Counter(x["source_component"] for x in donors if x["gene"] == "SHISA6"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if not out.is_relative_to(ROOT / ".scratchpad") or "baseline" in out.parts:
        raise ValueError("Prototype output must stay in private scratch outside a baseline")
    out.mkdir(parents=True, exist_ok=True)
    S.OUT = out
    prepare_style()
    records = {"protein_joint": readable_relevant(), "gene_direction": gene_direction()}
    for name, record in records.items():
        if len(record["caption"].split()) > 260:
            raise ValueError("Prototype caption exceeds the author ceiling")
        (out / (name + ".caption.txt")).write_text(record["caption"] + "\n")
        (out / (name + ".data.json")).write_text(json.dumps(record, indent=2) + "\n")
    if any(sha(ROOT / p) != digest for p, digest in SOURCES.items()):
        raise ValueError("A prototype source changed during rendering")
    for rel, record in TENSOR_SLICES.items():
        path = ROOT / rel
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (record["size"], record["mtime_ns"]):
            raise ValueError("A donor input identity changed during rendering")
        current = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        for ct, gene, value, present in record["entries"]:
            if (float(current["pseudobulk"][ct, gene]), bool(current["cell_type_mask"][ct])) != (value, present):
                raise ValueError("A plotted donor input changed during rendering")
    metadata = {"status": "RENDERED_DISPOSABLE_PROTOTYPES", "script_sha256": sha(Path(__file__)),
                "source_sha256": SOURCES, "tensor_slice_sources": TENSOR_SLICES,
                "tensor_hash_scope": "Selected original pseudobulk entries and presence; full unused nucleus storage is not claimed hashed",
                "output_sha256": {p.name: sha(p) for p in out.glob("*.png")},
                "scientific_fits_or_new_inference": 0, "source_limits": [S.WIDTH, S.MAX_HEIGHT],
                "minimum_nominal_font_pt": 8.9, "minimum_font_at_word_width_pt": 8.9 * 6.5 / 7.25,
                "source_methods": "Stored result extraction and raw observations only; no fitted helper called"}
    (out / "prototype_source_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items()
                      if k not in {"source_sha256", "tensor_slice_sources"}}, indent=2))


if __name__ == "__main__":
    main()
