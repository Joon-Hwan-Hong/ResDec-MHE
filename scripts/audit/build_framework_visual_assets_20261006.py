"""Stage existing-input matrices, neutral technical-run dots and palette choices.

No estimator, UMAP, significance test, null or scientific result is fitted or
changed. The blood heatmaps depict encoded input features, not raw analytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratchpad/framework_reframing_20261006/root"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix(values, cmap, norm, path):
    fig = plt.figure(figsize=(3, 3 * values.shape[0] / values.shape[1]))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(values, cmap=cmap, norm=norm, interpolation="none", aspect="equal")
    ax.axis("off")
    fig.savefig(path, dpi=400, transparent=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "assets")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    palette_dir = WORK / "assets/palettes"
    palettes = {name: ListedColormap(np.loadtxt(palette_dir / f"{name}.txt"), name=name)
                for name in ("bilbao", "lajolla")}
    source = ROOT / ".scratchpad/figure_rethink_20261005/matrices/variance32_source_values.npz"
    z = np.load(source, allow_pickle=True)
    population, nuclei = z["present_population_slice"], z["nucleus"]
    upper = float(max(population.max(), nuclei.max()))
    norm = Normalize(0, upper)
    for name, cmap in palettes.items():
        matrix(population, cmap, norm, out / f"brain_population_{name}.png")
        matrix(nuclei, cmap, norm, out / f"brain_nuclei_{name}.png")
    raw_source = ROOT / "outputs/canonical/antemortem_panels_per_fold.npz"
    blood = np.load(raw_source, allow_pickle=True)
    features, has = blood["signature"][0], blood["has_platform"][0]
    candidates = np.flatnonzero(has.all(axis=1))
    if len(candidates) < 16:
        raise ValueError("Insufficient actual five-platform donors for the declared matrix crop")
    donor_rows = candidates[:16]
    names = [str(name) for name in blood["platforms"]]
    display, records = {}, []
    for j, name in enumerate(names):
        lo, hi = blood["component_slices"][j]
        values = features[donor_rows, int(lo):int(hi)]
        if not np.isfinite(values).all():
            raise ValueError("Covered donor rows have nonfinite encoded features")
        sd = values.std(axis=0, ddof=0)
        eligible = np.flatnonzero(sd > 0)
        order = eligible[np.argsort(-sd[eligible], kind="stable")[:10]]
        if len(order) != 10:
            raise ValueError("Not enough varying feature columns; do not fabricate a matrix")
        selected = values[:, order]
        standardized = (selected-selected.mean(axis=0)) / selected.std(axis=0, ddof=0)
        display[name] = standardized
        records.append({"platform": name, "source_feature_slice": [int(lo), int(hi)],
                        "display_column_indices": order.tolist(), "source_values": selected.tolist(),
                        "display_values": standardized.tolist(), "display_normalization": "Per-feature z score across the16 displayed donors; ddof0, no fitted outcome/no clipping"})
    bound = max(float(np.abs(values).max()) for values in display.values())
    blood_norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    for name, values in display.items():
        matrix(values, "PuOr_r", blood_norm, out / f"blood_{name}_features.png")
    # Neutral marks retain every original technical repeat and the exact mean.
    dependence_source = ROOT / "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json"
    d = json.loads(dependence_source.read_text())["strata"]["all_donors"]["delta_r2_canonical_minus_occluded"]
    seeds = list(d)
    cells = [r["cell_type"] for r in json.loads((ROOT / "outputs/canonical/interpretability/loco_reporting_table.json").read_text())["per_cell_type"] if r["median_cells"] > 0]
    values = np.array([[d[seed][cell] for seed in seeds] for cell in cells])
    means = values.mean(axis=1)
    order = np.argsort(-means, kind="stable")
    labels = {"Splatter": "SST/NPY/NOS1 group", "Deep-layer corticothalamic and 6b": "Deep-layer CT/6b",
              "LAMP5-LHX6 and Chandelier": "LAMP5-LHX6/Chandelier", "Upper-layer intratelencephalic": "Upper-layer IT",
              "Deep-layer intratelencephalic": "Deep-layer IT", "Deep-layer near-projecting": "Deep-layer NP",
              "Oligodendrocyte precursor": "OPC", "Committed oligodendrocyte precursor": "Committed OPC"}
    fig, ax = plt.subplots(figsize=(7.25, 5.1))
    fig.subplots_adjust(left=.39, right=.97, top=.90, bottom=.15)
    for y, k in enumerate(order):
        ax.scatter(values[k], y+np.linspace(-.12, .12, len(seeds)), s=19, color="#858585", edgecolors="white", linewidths=.4)
        ax.plot(means[k], y, "|", color="#222222", markersize=11, markeredgewidth=1.5)
    ax.set_yticks(range(len(order)), [labels.get(cells[k], cells[k]) for k in order], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="#D0D0D0", linewidth=.8)
    ax.set_xlabel(r"Loss of prediction accuracy after expression removal ($\Delta R^2$)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)
    fig.text(.04, .96, "A   Expression information used by the predictor", fontsize=11, weight="bold")
    fig.text(.4, .035, "Five dots: technical repetitions   |   Black mark: mean", fontsize=9)
    fig.savefig(out / "figure2A_neutral_runs.png", dpi=400)
    fig.savefig(out / "figure2A_neutral_runs.svg", metadata={"Date": None})
    plt.close(fig)
    # A side-by-side palette choice changes no displayed data or scales.
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    for ax, (name, cmap) in zip(axes, [*palettes.items(), ("Greys", plt.colormaps["Greys"])]):
        image = ax.imshow(nuclei, cmap=cmap, norm=norm, interpolation="none")
        ax.set_title(name.replace("_r", ""), fontsize=11)
        ax.set_xlabel("Genes", fontsize=10); ax.set_ylabel("Nuclei", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=.045, pad=.04).ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "palette_choices.png", dpi=250)
    plt.close(fig)
    report = {"source_sha256": {str(source.relative_to(ROOT)): sha(source), str(raw_source.relative_to(ROOT)): sha(raw_source),
                                str(dependence_source.relative_to(ROOT)): sha(dependence_source)},
              "brain": {"population_shape": list(population.shape), "nucleus_shape": list(nuclei.shape), "range": [0, upper], "source_values_unchanged": True},
              "blood": {"source_fold": 0, "source_role": "Encoded model-input features; not raw analyte concentrations", "donor_row_indices": donor_rows.tolist(),
                        "common_five_platform_donors": int(len(candidates)), "range": [-bound, bound], "platforms": records},
              "neutral_run_display": {"cells": cells, "seed_source_order": seeds, "values": values.tolist(), "means": means.tolist(),
                                      "scientific_values_changed": False, "run_identity_encodings_removed": True},
              "scientific_inference_run": False, "canonical_writes": False}
    (out / "display_source_manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"staged_assets": str(out), "blood_platforms": names, "brain_range": [0, upper], "blood_range": [-bound, bound]}))


if __name__ == "__main__":
    main()
