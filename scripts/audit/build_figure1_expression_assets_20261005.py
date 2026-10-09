#!/usr/bin/env python3
"""Stage genuine cached expression illustrations; no model/embedding execution.

Two author-approved, outcome-independent 32-gene selections share the same
cached donor and real nucleus rows. Values retain the stored expression scale.
The output is a review gallery, not a replacement of publication assets.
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
import torch
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/precomputed/R1015854.pt"
SOURCE_SHA = "53327a29ce64735120ee77f9851e289a6369989e463ec77719bc57117780ca18"
GENES = ROOT / "data/precomputed/gene_names.npy"
N_GENES = 32
N_NUCLEI = 24
MASK_COLOUR = "#dedede"
INK = "#222222"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def axes(fig, left, top, width, height):
    fw, fh = fig.get_size_inches()
    return fig.add_axes([left / fw, 1 - (top + height) / fh, width / fw, height / fh])


def text(fig, x, top, value, size=9, **kwargs):
    fw, fh = fig.get_size_inches()
    return fig.text(x / fw, 1 - top / fh, value, fontsize=size, color=INK,
                    va="top", **kwargs)


def draw(ax, values, norm, present=None, groups=None):
    mask = np.zeros(values.shape, dtype=bool)
    if present is not None:
        mask[:] = ~present[:, None]
    cmap = matplotlib.colormaps["cividis"].with_extremes(bad=MASK_COLOUR)
    image = ax.imshow(np.ma.array(values, mask=mask), cmap=cmap, norm=norm,
                      interpolation="nearest", aspect="auto")
    if present is not None:
        for row in np.flatnonzero(~present):
            ax.add_patch(Rectangle((-.5, row - .5), values.shape[1], 1,
                                   facecolor="none", edgecolor="#888888",
                                   hatch="///", linewidth=0))
    if groups is not None:
        for boundary in groups[1:]:
            ax.axhline(boundary - .5, color="white", linewidth=1)
    ax.tick_params(length=0, colors=INK, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white",
                metadata={"Date": None})
    plt.close(fig)


def crop(values, stem, norm, present=None, groups=None):
    # 64 pixels per original matrix entry; no interpolation between entries.
    fig = plt.figure(figsize=(values.shape[1] * .16, values.shape[0] * .16))
    ax = fig.add_axes([0, 0, 1, 1])
    draw(ax, values, norm, present, groups)
    ax.set_axis_off()
    fig.savefig(stem.with_suffix(".png"), dpi=400, facecolor="white")
    # pcolormesh provides editable, coloured SVG rectangles for each source cell.
    plt.close(fig)
    fig = plt.figure(figsize=(values.shape[1] * .16, values.shape[0] * .16))
    ax = fig.add_axes([0, 0, 1, 1])
    mask = np.zeros(values.shape, dtype=bool)
    if present is not None:
        mask[:] = ~present[:, None]
    cmap = matplotlib.colormaps["cividis"].with_extremes(bad=MASK_COLOUR)
    ax.pcolormesh(np.ma.array(values, mask=mask), cmap=cmap, norm=norm,
                  edgecolors="none", shading="flat")
    ax.set_xlim(0, values.shape[1]); ax.set_ylim(values.shape[0], 0)
    if present is not None:
        for row in np.flatnonzero(~present):
            ax.add_patch(Rectangle((0, row), values.shape[1], 1, facecolor="none",
                                   edgecolor="#888888", hatch="///", linewidth=0))
    if groups is not None:
        for boundary in groups[1:]:
            ax.axhline(boundary, color="white", linewidth=1)
    ax.set_axis_off()
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", metadata={"Date": None})
    plt.close(fig)


def overview(stem, pop, nuclei, gene_names, population_names, present, norm, title):
    fig = plt.figure(figsize=(7.25, 9.0))
    text(fig, .18, .13, title, 11, weight="bold")
    text(fig, .18, .37, "One cached donor; 32 input genes; stored expression values", 9)
    text(fig, .18, .72, "Population profiles", 10, weight="bold")
    ax = axes(fig, 2.85, .90, 4.09, 4.40)
    draw(ax, pop, norm, present)
    ax.set_yticks(range(len(population_names)), population_names)
    ax.set_xticks(range(len(gene_names)), gene_names, rotation=90)
    for label in ax.get_xticklabels():
        label.set_fontstyle("italic")
    text(fig, .18, 6.17, "Individual-nucleus gene expression", 10, weight="bold")
    ax = axes(fig, 2.85, 6.40, 4.09, 1.82)
    image = draw(ax, nuclei, norm)
    ticks = [0, 4, 8, 12, 16, 20, 23]
    ax.set_yticks(ticks, [str(i + 1) for i in ticks])
    ax.set_xticks([])
    ax.set_xlabel("Same 32 genes, same source order", fontsize=9, color=INK)
    text(fig, .20, 6.47, "24 cached astrocyte nuclei\nRows 1–24 in cached set order\n\nPopulation profiles average all\navailable nuclei within each type.", 8.5)
    cb = fig.colorbar(image, cax=axes(fig, .35, 7.65, 2.05, .12), orientation="horizontal")
    cb.ax.tick_params(labelsize=8, colors=INK, length=2)
    cb.set_label("Log1p-normalized expression", fontsize=8.5, color=INK)
    fig.legend(handles=[Patch(facecolor=MASK_COLOUR, edgecolor="#888888", hatch="///",
                              label="No assigned nuclei in sample")], loc="upper left",
               bbox_to_anchor=(.04, .075), frameon=False, fontsize=8)
    text(fig, .18, 8.77, "Shared linear scale; dark blue = zero; hatching = no assigned nuclei in sample.", 8)
    save(fig, stem)


def grouped_overview(stem, values, gene_names, names, norm, title):
    fig = plt.figure(figsize=(7.25, 7.4))
    text(fig, .18, .13, title + ": grouped nucleus inputs", 11, weight="bold")
    text(fig, .18, .38, "12 cached nuclei per population; four distinct sets; one donor", 9)
    ax = axes(fig, 2.85, .77, 4.09, 5.45)
    image = draw(ax, values, norm, groups=[0, 12, 24, 36])
    ax.set_yticks([5.5, 17.5, 29.5, 41.5], names)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xticks(range(len(gene_names)), gene_names, rotation=90)
    for label in ax.get_xticklabels():
        label.set_fontstyle("italic")
    cb = fig.colorbar(image, cax=axes(fig, .42, 1.38, .12, 3.50))
    cb.ax.tick_params(labelsize=8, colors=INK, length=2)
    cb.set_label("Log1p-normalized expression", fontsize=9, color=INK)
    text(fig, .18, 6.99, "White lines separate population sets; rows retain their cached order.", 8.5)
    save(fig, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(ROOT / ".scratchpad")
    out.mkdir(parents=True, exist_ok=True)
    protected = [ROOT / "docs/manuscript/manuscript.docx",
                 ROOT / "docs/manuscript/figure1_editable.pptx"]
    protected_before = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Declared input example changed")
    data = torch.load(SOURCE, map_location="cpu", weights_only=True, mmap=True)
    pb = data["pseudobulk"].numpy()
    cell = data["cell_data"].numpy()
    present = data["cell_type_mask"].numpy()
    counts = data["cell_counts"].numpy()
    offsets = data["cell_offsets"].numpy()
    names = data["cell_type_order"]
    genes = np.load(GENES, allow_pickle=True).astype(str)
    if pb.shape != (31, len(genes)) or cell.shape[1] != len(genes):
        raise ValueError("Expression axes do not match the cached gene/population order")
    if not np.array_equal(present, counts > 0) or not np.all(pb[~present] == 0):
        raise ValueError("Population-presence contract differs from cached values")
    if not np.isfinite(pb).all() or not np.isfinite(cell).all() or np.min(cell) < 0:
        raise ValueError("Nonfinite or negative cached expression")
    if offsets[1] - offsets[0] < N_NUCLEI or names[0] != "Astrocyte":
        raise ValueError("Declared first24 Astro nucleus set unavailable")
    nucleus_rows = np.arange(offsets[0], offsets[0] + N_NUCLEI)
    eligible = np.flatnonzero(np.diff(offsets) >= 12)[:4]
    if len(eligible) != 4:
        raise ValueError("Four original12-nucleus sets unavailable")
    grouped_rows = np.concatenate([np.arange(offsets[i], offsets[i] + 12) for i in eligible])
    if len(np.unique(grouped_rows)) != 48:
        raise ValueError("Nucleus source rows are duplicated")
    excitatory = [i for i, name in enumerate(names)
                  if any(word in name for word in ("intratelencephalic", "corticothalamic", "near-projecting"))
                  and offsets[i + 1] - offsets[i] >= 12]
    inhibitory = [i for i, name in enumerate(names)
                  if ("interneuron" in name or "Chandelier" in name)
                  and offsets[i + 1] - offsets[i] >= 12]
    if not excitatory or not inhibitory:
        raise ValueError("Declared excitatory/inhibitory source groups unavailable")
    balanced_groups = sorted([names.index("Astrocyte"), names.index("Microglia"),
                              excitatory[0], inhibitory[0]])
    if any(offsets[i + 1] - offsets[i] < 12 for i in balanced_groups):
        raise ValueError("Declared balanced source groups have fewer than12 cached nuclei")
    balanced_rows = np.concatenate([np.arange(offsets[i], offsets[i] + 12) for i in balanced_groups])
    if len(np.unique(balanced_rows)) != 48:
        raise ValueError("Balanced nucleus source rows are duplicated")
    prevalence = np.count_nonzero(cell > 0, axis=0)
    variance = np.var(pb[present].astype(np.float64), axis=0, ddof=0)
    scores = {"prevalence32": prevalence, "variance32": variance}
    explanations = {
        "prevalence32": "32 largest nonzero counts across all cached nucleus input rows; ties by original gene index",
        "variance32": "32 largest unweighted variances across present population-mean rows; ddof0; ties by original gene index",
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "figure1-expression20261005", "font.size": 8})
    private = {"source": str(SOURCE.relative_to(ROOT)), "subject_id": SOURCE.stem,
               "source_sha256": SOURCE_SHA, "nucleus_rows_24": nucleus_rows.tolist(),
               "grouped48": [{"population_index": int(i), "population": names[i],
                              "source_rows": list(range(int(offsets[i]), int(offsets[i] + 12)))} for i in eligible],
               "balanced48": [{"population_index": int(i), "population": names[i],
                               "source_rows": list(range(int(offsets[i]), int(offsets[i] + 12)))} for i in balanced_groups],
               "population_counts": counts.tolist(), "population_offsets": offsets.tolist()}
    manifest = {"role": "One illustrative input donor; outcome-independent display selection",
                "source_sha256": SOURCE_SHA, "gene_axis_sha256": sha(GENES),
                "private_selection": "private_source_selection.json", "colormap": "cividis",
                "units": "Stored natural-log1p expression; per-nucleus total normalized to10000 over retained4785-gene panel",
                "population_values": "Mean of stored per-nucleus log1p expression; not log1p of a count sum",
                "display_transform": "Identity; common linear scale per variant, vmin0, vmax actual maximum across all displayed matrices",
                "absent_population_display": "Original zero rows retained in payload; no assigned nuclei in sample rendered as grey hatching",
                "nucleus_values": "Unmodified cached nucleus input rows; no resampling, row repetition or learned latent features",
                "n_cached_nuclei": len(cell), "n_present_population_profiles": int(present.sum()),
                "n_nonempty_nucleus_sets": int(np.count_nonzero(np.diff(offsets))), "variants": {}}
    for variant, score in scores.items():
        selected = np.array(sorted(sorted(range(len(genes)), key=lambda i: (-float(score[i]), i))[:N_GENES]))
        gene_names = genes[selected]
        population = pb[:, selected].copy()
        nucleus = cell[nucleus_rows][:, selected].copy()
        grouped = cell[grouped_rows][:, selected].copy()
        balanced = cell[balanced_rows][:, selected].copy()
        population_slice = population[present].copy()
        vmax = float(max(population.max(), nucleus.max(), grouped.max(), balanced.max()))
        norm = Normalize(vmin=0, vmax=vmax, clip=False)
        title = "Prevalence-selected genes" if variant == "prevalence32" else "Population-variance-selected genes"
        crop(population, out / f"{variant}_population_matrix", norm, present)
        crop(population_slice, out / f"{variant}_present_population_matrix", norm)
        crop(nucleus, out / f"{variant}_nucleus_matrix", norm)
        crop(grouped, out / f"{variant}_nucleus_grouped48_matrix", norm, groups=[0, 12, 24, 36])
        crop(balanced, out / f"{variant}_nucleus_balanced48_matrix", norm, groups=[0, 12, 24, 36])
        overview(out / f"{variant}_overview", population, nucleus, gene_names, names, present, norm, title)
        grouped_overview(out / f"{variant}_grouped48_overview", grouped, gene_names,
                         [names[i] for i in eligible], norm, title)
        grouped_overview(out / f"{variant}_balanced48_overview", balanced, gene_names,
                         [names[i] for i in balanced_groups], norm, title)
        payload = out / f"{variant}_source_values.npz"
        np.savez_compressed(payload, population=population, population_present=present,
                            present_population_slice=population_slice,
                            present_population_indices=np.flatnonzero(present),
                            nucleus=nucleus, grouped48=grouped, gene_indices=selected,
                            gene_names=gene_names, nucleus_rows=nucleus_rows,
                            grouped_nucleus_rows=grouped_rows, balanced48=balanced,
                            balanced_nucleus_rows=balanced_rows)
        with np.load(payload) as saved:
            for key, wanted in [("population", population), ("nucleus", nucleus),
                                ("grouped48", grouped), ("balanced48", balanced),
                                ("present_population_slice", population_slice)]:
                if not np.array_equal(saved[key], wanted):
                    raise ValueError("Source-value payload readback changed")
        private[variant] = {"gene_indices": selected.tolist(), "gene_names": gene_names.tolist(),
                            "selection_scores": score[selected].tolist()}
        manifest["variants"][variant] = {
            "selection": explanations[variant], "gene_indices": selected.tolist(),
            "gene_names": gene_names.tolist(), "source_column_order_restored": True,
            "vmin": 0, "vmax": vmax, "norm_clip": False,
            "shapes": {"population": list(population.shape), "nucleus": list(nucleus.shape), "grouped48": list(grouped.shape)},
            "present_population_indices": np.flatnonzero(present).tolist(),
            "present_population_slice_shape": list(population_slice.shape),
            "balanced48_shape": list(balanced.shape),
            "zero_counts": {"present_population": int((population[present] == 0).sum()),
                            "nucleus": int((nucleus == 0).sum()), "grouped48": int((grouped == 0).sum()),
                            "balanced48": int((balanced == 0).sum())},
            "unique_selected_nucleus_rows": len(np.unique(nucleus, axis=0)),
            "unique_grouped_nucleus_rows": len(np.unique(grouped, axis=0)),
            "unique_balanced_nucleus_rows": len(np.unique(balanced, axis=0)),
            "source_values_sha256": sha(payload),
        }
    inverse_totals = np.expm1(cell.astype(np.float64)).sum(axis=1)
    manifest["normalization_readback"] = {
        "operation": "Read-only inverse natural-log1p check of all cached nucleus rows",
        "min": float(inverse_totals.min()), "max": float(inverse_totals.max()),
        "max_abs_difference_from10000": float(np.max(abs(inverse_totals - 10000))),
        "interpretation": "Consistent with stored float32 log1p of total-normalized counts; no normalization applied here",
    }
    protected_after = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    if protected_after != protected_before or sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Protected input/document changed during build")
    manifest["protected_files_before_after"] = protected_before
    manifest["source_code_sha256"] = sha(Path(__file__))
    manifest["files"] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".svg", ".npz")}
    (out / "private_source_selection.json").write_text(json.dumps(private, indent=2) + "\n")
    (out / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "STAGED", "out": str(out), "variants": list(scores),
                      "files": len(manifest["files"]), "protected_documents": "unchanged"}))


if __name__ == "__main__":
    main()
