"""Staged biological RNA/timing displays from the original saved analyses.

The RNA reconstruction invokes the original donor/gene/adjustment/correlation
functions, never their permutation or prediction branches. Timing reads saved
estimates and original visit observations; it does not score or fit a model.
Canonical manuscript figures and scientific results are never destinations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from scripts.manuscript.figures import style as S

DEFAULT_OUT = ROOT / ".scratchpad/six_figure_revision_20261006/figures_f4_f6"
RNA_ARTIFACT = ROOT / "outputs/canonical/modalities_snapshot/peripheral_vs_central_myeloid.json"
TIME_ARTIFACT = ROOT / "outputs/canonical/brain_signal_in_time.json"
SERUM_TIME = ROOT / "outputs/canonical/blood_signal_in_time.json"
STACK_TIME = ROOT / "outputs/canonical/blood_stacked_signal_in_time.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load(path: Path):
    return json.loads(path.read_text())


def pin(paths: list[Path]) -> dict:
    return {str(p): {"sha256": digest(p), "bytes": p.stat().st_size} for p in paths}


def transcript_contributions(mono_gene_z, micro_gene_z, genes, pairing_matrix):
    """Decompose the original Pearson profile gap into additive gene terms.

    The reference's corrcoef centres each donor row across genes and divides by
    its Euclidean norm. The same-minus-other mean is linear in those normalized
    products, so summing these terms returns that existing correlation gap.
    """
    n, g = mono_gene_z.shape
    if micro_gene_z.shape != (n, g) or len(genes) != g or len(set(genes)) != g:
        raise ValueError("Transcript decomposition axes differ from observed profiles")
    u = mono_gene_z - mono_gene_z.mean(1, keepdims=True)
    v = micro_gene_z - micro_gene_z.mean(1, keepdims=True)
    un = np.sqrt(np.sum(u * u, axis=1, keepdims=True))
    vn = np.sqrt(np.sum(v * v, axis=1, keepdims=True))
    if not (np.isfinite(un).all() and np.isfinite(vn).all() and (un > 0).all() and (vn > 0).all()):
        raise ValueError("Observed Pearson profiles have undefined row norms")
    u, v = u / un, v / vn
    if not np.allclose(u @ v.T, pairing_matrix, atol=2e-14, rtol=0):
        raise ValueError("Normalized gene products differ from original Pearson matrix")
    products = u * v
    same = products.mean(0)
    other = (u.sum(0) * v.sum(0) - products.sum(0)) / (n * (n - 1))
    terms = same - other
    original_gap = np.diag(pairing_matrix).mean() - pairing_matrix[~np.eye(n, dtype=bool)].mean()
    if not np.isclose(terms.sum(), original_gap, atol=2e-14, rtol=0):
        raise ValueError("Gene terms do not reproduce the original profile gap")
    return {"quantity": "Exact per-gene decomposition of original mean own-minus-other Pearson profile correlation",
        "n_donors": n, "n_genes": g, "sum": float(terms.sum()),
        "rows": [{"gene": gene, "contribution": float(value)} for gene, value in zip(genes, terms)],
        "new_hypothesis_test": False,
        "interpretation": "Additive descriptive terms of the observed profile statistic; no gene-wise effect fit or hypothesis test"}


def reconstruction(out: Path) -> None:
    """Recover only the original fully adjusted gene-profile matrices."""
    from scripts.connection.monocyte import peripheral_vs_central_myeloid as original

    inputs = [Path(original.__file__), original.MANIFEST, original.COVERAGE,
              original.MATRIX / "sample_qc.csv", original.MATRIX / "gene_tpm.parquet",
              original.MATRIX / "gene_id_to_symbol.csv", original.PSEUDOBULK,
              original.PANEL, ROOT / "data/metadata_ROSMAP/metadata.csv", RNA_ARTIFACT,
              ROOT / "scripts/connection/monocyte/run_resilience_arm.py",
              Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical/ROSMAP_clinical.csv")]
    out.mkdir(parents=True, exist_ok=True)
    before = pin(inputs)
    dump(out / "rna_input_before.json", before)
    arm_all, coverage = original.load_donors()
    arm = arm_all[arm_all["batch"] == "B_hiseq_76bp"].copy()
    print("Reading original TPM and pseudobulk inputs", flush=True)
    tpm = pd.read_parquet(original.MATRIX / "gene_tpm.parquet")
    with np.load(original.PSEUDOBULK, allow_pickle=True) as z:
        pb = z["pseudobulk"]
        positions = {str(s): i for i, s in enumerate(z["subject_ids"])}
    panel = [str(g) for g in np.load(original.PANEL, allow_pickle=True)]
    cw = pd.read_csv(original.MATRIX / "gene_id_to_symbol.csv")
    id2sym = dict(zip(cw["gene_id"].astype(str), cw["gene_symbol"].astype(str)))
    ids, _, mono, mono_columns, brain_columns, expressed, brain = original.build(
        arm, tpm, pb, positions, panel, id2sym)
    del pb, tpm
    if len(ids) != 136 or len(mono_columns) != 1714 or int(expressed.sum()) != 1633:
        raise ValueError("Original donor/gene contract changed; stop reconstruction")
    mono = mono[:, mono_columns][:, expressed]
    microglia = brain[:, original.MICROGLIA, :][:, brain_columns][:, expressed]
    oligodendrocytes = brain[:, original.OLIGODENDROCYTE, :][:, brain_columns][:, expressed]
    md = original.load_metadata(ids).reindex(ids)
    sex = pd.to_numeric(md["msex"], errors="coerce").to_numpy(float)
    age = pd.to_numeric(md["age_death"], errors="coerce").to_numpy(float)
    if not (np.isfinite(sex).all() and np.isfinite(age).all()):
        raise ValueError("Original age/sex completeness contract failed")
    nuisance = np.column_stack([sex, age, coverage.loc[ids, "mg_cells"].to_numpy(float),
                               arm["num_processed"].to_numpy(float)])
    mr = original.residualize(mono, nuisance)
    gr = original.residualize(microglia, nuisance)
    obr = original.residualize(oligodendrocytes, nuisance)
    cross, observed = original.match_statistics(mr, gr)
    reference, ref_observed = original.match_statistics(obr, gr)
    stored = load(RNA_ARTIFACT)["arm_a_donor_identity"]["stages"]["demographics_and_technical_removed"]
    checks = []
    for name, calculated, expected in [
            ("monocyte_microglia", observed, stored["observed"]),
            ("oligodendrocyte_microglia", ref_observed, stored["brain_to_brain_reference"]["observed"])]:
        for field, value in calculated.items():
            passed = round(value, 4) == expected[field]
            checks.append({"contrast": name, "field": field, "recovered": value,
                           "stored": expected[field], "rounded_four_decimals_match": passed})
    if not all(c["rounded_four_decimals_match"] for c in checks):
        dump(out / "rna_reconstruction_refused.json", checks)
        raise ValueError("Reconstruction disagrees with the original stored observed fields")
    # This decomposition is descriptive arithmetic on the original C matrices.
    n = len(ids)
    def descriptors(c):
        ranks = np.array([1 + int((c[i] > c[i, i]).sum()) for i in range(n)])
        same = np.diag(c)
        unmatched_mean = (c.sum(1) - same) / (n - 1)
        return same, unmatched_mean, same - unmatched_mean, ranks
    cd, co, cg, cr = descriptors(cross)
    rd, ro, rg, rr = descriptors(reference)
    mono_gene_z = original.zscore_genes(mr)
    micro_gene_z = original.zscore_genes(gr)
    np.savez_compressed(out / "rna_adjusted_observations.npz",
        monocyte_microglia=cross, oligodendrocyte_microglia=reference,
        monocyte_same=cd, monocyte_unmatched_mean=co, monocyte_gap=cg, monocyte_rank=cr,
        brain_same=rd, brain_unmatched_mean=ro, brain_gap=rg, brain_rank=rr,
        monocyte_adjusted_gene_z=mono_gene_z,
        microglia_adjusted_gene_z=micro_gene_z)
    selected_genes = [panel[j] for j, keep in zip(brain_columns, expressed) if keep]
    dump(out / "private_rna_roster.json", {"donor_ids": ids, "sample_ids": arm["sample"].tolist(),
          "genes_in_source_order": selected_genes, "nuisance_columns": ["sex", "age_at_death",
          "microglial_nucleus_count", "processed_monocyte_reads"], "nuisance_values": nuisance.tolist()})
    after = pin(inputs)
    if before != after:
        raise ValueError("An original scientific input changed during reconstruction")
    dump(out / "rna_all_transcript_contributions.json",
         transcript_contributions(mono_gene_z, micro_gene_z, selected_genes, cross))
    dump(out / "rna_reconstruction.json", {
        "status": "PASS", "n_donors": n, "n_shared_genes": 1714, "n_profile_genes": 1633,
        "original_functions": ["load_donors", "build", "load_metadata", "residualize", "match_statistics", "zscore_genes"],
        "adjustment": "Both sides: intercept and standardized raw sex/age/microglial-nucleus-count/processed-read-depth",
        "order": "Original descending processed-read-depth order after sample deduplication",
        "observed_checks": checks, "input_before_equals_after": True, "source_inputs": before,
        "matrix_sha256": digest(out / "rna_adjusted_observations.npz"),
        "executed_scope": "Original observed matrices and descriptive row decomposition; no null, prediction, or new hypothesis test",
        "reference_role": "Oligodendrocyte–microglia profiles from the same cached brain expression inputs"})
    print("RNA reconstruction PASS: all ten observed fields recover original precision", flush=True)


def start() -> None:
    S.start()
    plt.rcParams.update({"font.size": 8.2, "axes.labelsize": 8.2, "xtick.labelsize": 8.1,
                        "ytick.labelsize": 8.1, "legend.fontsize": 8.1})


def header(fig, letter, x, y, title):
    w, h = fig.get_size_inches()
    fig.text(x/w, 1-y/h, letter, fontsize=11.3, weight="bold", va="top")


def ecdf(ax, values, **kwargs):
    x = np.sort(np.asarray(values))
    ax.step(x, np.arange(1, len(x)+1)/len(x), where="post", **kwargs)


def save(fig, out: Path, stem: str, caption: str, panels: dict, sources: list[Path], display: dict):
    if len(caption.split()) > 260:
        raise ValueError(f"Caption over 260 words: {len(caption.split())}")
    old = S.OUT
    S.OUT = out
    try:
        fig.canvas.draw()
        fonts = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_visible()]
        geometry = {"source_inches": fig.get_size_inches().tolist(), "word_width_inches": 6.5,
                    "minimum_source_font_pt": min(fonts),
                    "minimum_word_font_pt": min(fonts)*6.5/float(fig.get_size_inches()[0])}
        if geometry["minimum_word_font_pt"] < 7:
            raise ValueError("Text below 7pt at Word width")
        paths = S.write(fig, stem)
    finally:
        S.OUT = old
    (out / f"{stem}_caption.txt").write_text(caption + "\n")
    dump(out / f"{stem}_display_data.json", display)
    contract = {"stable_family": stem, "panels": panels, "caption": caption,
        "caption_words": len(caption.split()), "source_inputs": pin(sources), "geometry": geometry,
        "assets": {str(p): digest(p) for p in paths}, "new_scientific_inference": False,
        "original_observed_rna_analysis_reconstructed": stem == "figure4_rna",
        "implementation": pin([Path(__file__)])}
    dump(out / f"{stem}_contract.json", contract)
    return contract


def render_rna(out: Path):
    report = load(out / "rna_reconstruction.json")
    if report["status"] != "PASS" or report["matrix_sha256"] != digest(out / "rna_adjusted_observations.npz"):
        raise ValueError("Missing or changed approved RNA reconstruction")
    for path, meta in report["source_inputs"].items():
        if digest(Path(path)) != meta["sha256"]:
            raise ValueError(f"RNA reconstruction source changed: {path}")
    a = np.load(out / "rna_adjusted_observations.npz")
    data = load(RNA_ARTIFACT)
    specificity = data["arm_a_donor_identity"]["specificity_gap_per_cell_type"]
    filtered = specificity["microglia_expressed_genes"]["gap"]
    all_shared = specificity["every_shared_gene"]["gap"]
    names = list(filtered)
    contribution_path = out / "rna_all_transcript_contributions.json"
    if not contribution_path.exists():
        raise ValueError("Missing transcript cache beside observed RNA arrays; explicit --reconstruct-rna creates it")
    contribution = load(contribution_path)
    genes = load(out / "private_rna_roster.json")["genes_in_source_order"]
    if contribution["n_donors"] != 136 or contribution["n_genes"] != 1633:
        raise ValueError("Transcript decomposition roster differs from the original RNA analysis")
    if [r["gene"] for r in contribution["rows"]] != genes:
        raise ValueError("Transcript decomposition gene order differs from the original inputs")
    original_gap = float(np.mean(a["monocyte_gap"]))
    if not np.isclose(sum(r["contribution"] for r in contribution["rows"]), original_gap,
                      atol=2e-14, rtol=0):
        raise ValueError("Transcript terms do not recover the original profile gap")
    selected_terms = sorted(contribution["rows"], key=lambda r: -abs(r["contribution"]))[:16]
    start()
    fig = plt.figure(figsize=(7.25, 9.0))
    h = S.place(fig, .65, .57, 2.55, 2.55)
    c = a["monocyte_microglia"]
    bound = float(np.max(np.abs(c)))
    im = h.imshow(c, cmap="cividis", vmin=-bound, vmax=bound, origin="upper", interpolation="none")
    h.set_xticks([0, 67, 135], [1, 68, 136]); h.set_yticks([0, 67, 135], [1, 68, 136])
    h.set_xlabel("Brain donor order"); h.set_ylabel("Monocyte donor order")
    h.plot([-0.5, 135.5], [-0.5, 135.5], color=S.C["ink"], lw=.5, ls="--")
    cb = fig.colorbar(im, cax=S.place(fig, .70, 3.55, 2.45, .09), orientation="horizontal")
    cb.set_label("Adjusted profile correlation", labelpad=2)
    b = S.place(fig, 4.29, .58, 2.61, .98)
    ecdf(b, a["monocyte_gap"], color=S.C["assay"], lw=1.4)
    ecdf(b, a["brain_gap"], color=S.C["glia"], ls="--", lw=1.4)
    b.axvline(0, color=S.C["field"], lw=.7)
    b.set_ylabel("Donor fraction"); b.set_xlabel("Same−unmatched similarity")
    b.set_ylim(0, 1.05); S.grid(b)
    r = S.place(fig, 4.80, 2.77, 2.10, 2.18)
    shares = np.array([t["contribution"] / contribution["sum"] * 100 for t in selected_terms])
    r.barh(np.arange(16), shares, color=S.C["assay"], height=.57)
    r.set_yticks(range(16), [t["gene"] for t in selected_terms], fontstyle="italic")
    r.set_ylim(15.7, -.7); r.axvline(0, color=S.C["field"], lw=.7)
    r.set_xlabel("Share of profile gap (%)"); S.grid(r, "x")
    fig.legend(handles=[Line2D([], [], color=S.C["assay"], lw=1.4, label="Monocyte–microglia"),
                       Line2D([], [], color=S.C["glia"], ls="--", lw=1.4, label="Brain reference")],
               loc="upper right", bbox_to_anchor=(.969, 1-2.06/9), ncol=1, handlelength=2)
    fv = np.array([filtered[k] for k in names]); av = np.array([all_shared[k] for k in names])
    for indices, x, width in [(np.arange(15), 2.06, 1.26), (np.arange(15, 31), 5.65, 1.24)]:
        d = S.place(fig, x, 5.84, width, 2.71)
        y = np.arange(len(indices))
        for yy, i in zip(y, indices):
            d.plot([fv[i], av[i]], [yy, yy], color=S.C["field"], lw=.7)
        d.scatter(fv[indices], y, color=S.C["assay"], marker="o", s=17, zorder=4)
        d.scatter(av[indices], y, facecolor="white", edgecolor=S.C["assay"], marker="s", s=17, zorder=5)
        d.axvline(0, color=S.C["field"], lw=.7)
        d.set_yticks(y, [S.short(names[i]) for i in indices]); d.set_ylim(len(indices)-.3, -.7)
        d.set_xlim(-.006, .023); d.set_xticks([-.005, 0, .02], ["−5", "0", "20"]); S.grid(d, "x")
    fig.text(.5, 1-8.88/9, "Same−unmatched correlation (×10⁻³)", ha="center", fontsize=8.2)
    fig.legend(handles=[Line2D([], [], color=S.C["assay"], marker="o", lw=0,
                              label="1,633 genes"),
                        Line2D([], [], color=S.C["assay"], marker="s", mfc="white", lw=0,
                              label="1,714 genes")],
               loc="upper left", bbox_to_anchor=(.44, 1-5.47/9), ncol=2, handletextpad=.5)
    header(fig, "A", .16, .20, "")
    header(fig, "B", 3.84, .20, "")
    header(fig, "C", 3.84, 2.45, "")
    header(fig, "D", .16, 5.31, "")
    caption = (
        "Figure 4 | Matched peripheral and central RNA profiles. A) All 136×136 candidate "
        "pairings across 136 matched monocyte–microglia donors and 1,633 shared microglia-expressed genes. "
        "The signed colour scale gives "
        "across-gene Pearson correlation after each gene is adjusted for sex, age at death, "
        "microglial nucleus count and monocyte sequencing depth, then standardized across donors. "
        "Both axes retain the original sample order; the dashed diagonal identifies same-donor pairs. "
        "B) Empirical distributions of each donor's same-partner correlation minus its mean correlation "
        "with the other 135 donors. Black solid lines denote monocyte–microglia, purple dashed lines "
        "oligodendrocyte–microglia from the same cached brain expression inputs. C) The 16 transcripts with largest "
        "absolute contributions to the paired-profile gap, retaining their actual signs. Bars show each "
        "term as a signed percentage of the original total gap. All 1,633 terms sum to the original "
        "paired-profile correlation gap. Gene-standardized donor rows are centred across genes and divided by their row norm; "
        "each term averages across donors the product of the monocyte entry and the own-minus-other microglial entry. "
        "These are descriptive contributions, without gene-wise tests. D) Mean same-minus-unmatched "
        "correlation across all 31 populations using 1,633 microglia-expressed genes (filled circles) "
        "or all 1,714 shared genes (open squares). Connecting segments pair the two gene sets; columns "
        "continue the original population order on the same quantitative scale. "
        "IT, intratelencephalic; CT, corticothalamic; NP, near-projecting; OPC, oligodendrocyte precursor; "
        "CGE/MGE, caudal/medial ganglionic eminence; SST/NPY/NOS1 identifies the stored sparse population. "
        ""
    )
    return save(fig, out, "figure4_rna", caption,
        {"A": "adjusted136×136 donor-pair profile matrix", "B": "all136 donor-level correspondence gaps",
         "C": "16 largest-absolute signed transcript contributions to the original paired-profile gap",
         "D": "31 populations × two original gene sets"},
        [RNA_ARTIFACT, out / "rna_reconstruction.json", out / "rna_adjusted_observations.npz", contribution_path],
        {"matrix_range": [-bound, bound], "population_order": names,
         "filtered_gene_gap": fv.tolist(), "all_shared_gap": av.tolist(),
         "monocyte_donor_gaps": a["monocyte_gap"].tolist(), "brain_reference_gaps": a["brain_gap"].tolist(),
         "monocyte_partner_ranks": a["monocyte_rank"].tolist(), "brain_reference_ranks": a["brain_rank"].tolist(),
         "transcript_contributions": contribution, "displayed_transcript_terms": selected_terms,
         "displayed_transcript_percentages": shares.tolist(),
         "transcript_selection": "16 largest absolute terms; actual signs retained; no exclusions",
         "population_axis_tick_display_scale": 1000,
         "row_unit": "donor", "gene_sets": [1633, 1714], "n_donors": 136})


def read_visits(out: Path):
    from scripts.connection.temporal import brain_signal_in_time as original
    pred, _ = original.oof_predictions()
    if len(pred) != 516:
        raise ValueError("Original temporal prediction roster changed")
    vis = original.visits(set(pred))
    bins = [original.bin_pick(vis, lo, hi) for lo, hi in original.BINS]
    expected = load(TIME_ARTIFACT)
    if [len(b) for b in bins] != [b["n_donors"] for b in expected["bins"]]:
        raise ValueError("Original temporal visit-bin rosters changed")
    fixed = set.intersection(*[set(b["ID"]) for b in bins])
    if len(fixed) != expected["fixed_donor_curve"]["n_donors"]:
        raise ValueError("Original fixed-donor temporal intersection changed")
    v = vis[vis["ID"].isin(fixed) & vis["lag"].ge(0) & vis["lag"].lt(22)].copy()
    v.to_csv(out / "private_temporal_fixed_donor_visits.csv", index=False)
    np.savez_compressed(out / "temporal_fixed_donor_observations.npz",
                        lag=v["lag"].to_numpy(), cognition=v["composite"].to_numpy(),
                        donor_position=pd.Categorical(v["ID"], categories=sorted(fixed)).codes,
                        stored_tissue_prediction=np.array([pred[i] for i in sorted(fixed)]))
    dump(out / "temporal_visit_readback.json", {
        "n_prediction_donors": len(pred), "n_original_visits": len(vis),
        "n_donors_all_eight_bins": len(fixed), "n_displayed_actual_visits": len(v),
        "bin_counts": [len(b) for b in bins], "no_new_prediction_or_score": True,
        "selection": "Donors present in every original lag bin; actual visits at 0≤lag<22 years",
        "observation_sha256": digest(out / "temporal_fixed_donor_observations.npz"),
        "source_inputs": pin([Path(original.__file__), original.LONG, original.CLIN, original.META] +
            [original.NESTED / seed / f"fold{f}" / "val_predictions_best.npz"
             for seed in original.SEEDS for f in range(original.N_FOLDS)])})


def temporal_lines(ax, rows, field, colour, marker, label, interval=None, linestyle="-"):
    x = np.array([b["median_lag"] for b in rows])
    y = np.array([b[field] for b in rows])
    if interval:
        ci = np.array([b[interval]["ci95"] for b in rows])
        ax.errorbar(x, y, yerr=np.stack([y-ci[:, 0], ci[:, 1]-y]), fmt="none",
                    color=colour, lw=.7, capsize=1.5)
    ax.plot(x, y, color=colour, marker=marker, ls=linestyle, ms=4, lw=1.1, label=label)


def render_time(out: Path):
    if not (out / "temporal_fixed_donor_observations.npz").exists():
        read_visits(out)
    visit_meta = load(out / "temporal_visit_readback.json")
    if visit_meta["observation_sha256"] != digest(out / "temporal_fixed_donor_observations.npz"):
        raise ValueError("Cached temporal observations changed")
    for path, meta in visit_meta["source_inputs"].items():
        if digest(Path(path)) != meta["sha256"]:
            raise ValueError(f"Original temporal observation source changed: {path}")
    brain = load(TIME_ARTIFACT)
    serum = load(SERUM_TIME)
    rows = brain["bins"]
    sr = serum["arms"]["blood"]["bins"]
    tr = serum["arms"]["brain_on_the_blood_donors"]["bins"]
    if [(b["n_donors"], b["median_lag"]) for b in sr] != [(b["n_donors"], b["median_lag"]) for b in tr]:
        raise ValueError("Matched temporal arm counts/times differ")
    prospective_path = ROOT / "outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json"
    adjusted_path = ROOT / "outputs/canonical/cogn_residual/prognostic_cognitive_slope.json"
    draw_path = ROOT / "outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json"
    prospective = load(prospective_path); adjusted = load(adjusted_path); draw = load(draw_path)
    estimates = [prospective["pred_vs_slope_r"], adjusted["sig"]["partial_r"]]
    ns = [prospective["n"], adjusted["n"]]
    start()
    fig = plt.figure(figsize=(7.25, 8.95))
    a = S.place(fig, .67, .63, 2.48, 1.72)
    visit = np.load(out / "temporal_fixed_donor_observations.npz")
    scores = visit["stored_tissue_prediction"]
    norm = matplotlib.colors.Normalize(float(scores.min()), float(scores.max()))
    cmap = plt.get_cmap("cividis")
    for donor in np.unique(visit["donor_position"]):
        ix = np.flatnonzero(visit["donor_position"] == donor)
        ix = ix[np.argsort(visit["lag"][ix])]
        a.plot(visit["lag"][ix], visit["cognition"][ix], color=cmap(norm(scores[donor])), alpha=.85,
               marker=".", ms=2.0, lw=.7)
    a.set_xlim(0, 22); a.invert_xaxis(); a.set_xticks([0, 5, 10, 15, 20])
    a.set_xlabel("Years before death"); a.set_ylabel("Global cognition")
    S.grid(a)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                     cax=S.place(fig, .72, 2.88, 2.39, .09), orientation="horizontal")
    cb.set_label("Recorded tissue prediction", labelpad=2)
    b = S.place(fig, 4.08, .63, 2.83, 1.72)
    temporal_lines(b, rows, "r_prediction_vs_composite_at_this_lag", S.C["model"], "D",
                   "Tissue score vs earlier cognition")
    temporal_lines(b, rows, "partial_r_holding_the_death_composite_fixed", S.C["model"], "o",
                   "After endpoint adjustment", "partial_r_interval", "--")
    b.axhline(0, color=S.C["field"], lw=.7); b.set_xlim(0, 22); b.invert_xaxis(); b.set_ylim(-.29, .82)
    b.set_xticks([0, 5, 10, 15, 20])
    b.set_xlabel("Years before death"); b.set_ylabel("Within-fold correlation")
    S.grid(b)
    fig.legend(handles=b.get_legend_handles_labels()[0], labels=b.get_legend_handles_labels()[1],
               loc="upper left", bbox_to_anchor=(.54, .704), ncol=1, handlelength=2)
    c = S.place(fig, .83, 3.94, 6.0, 1.13)
    thirds = list(draw["by_tercile_for_reading_only"].values())
    capped = list(draw["terciles_within_a_capped_window"]["under_10y"]["terciles"].values())
    for values, marker, line, label in [(thirds, "o", "-", "All intervals; n=441"),
                                       (capped, "s", "--", "Below 10 years; n=426")]:
        c.plot([v["median_interval_y"] for v in values], [v["r"] for v in values],
               color=S.C["assay"], marker=marker, mfc=S.C["assay"] if marker == "o" else "white",
               ls=line, lw=1.1, ms=4, label=label)
    c.set_xlim(1, 7); c.set_ylim(.15, .5)
    c.set_xlabel("Draw-to-death interval (years)"); c.set_ylabel("Serum–residual correlation")
    S.grid(c)
    fig.legend(handles=c.get_legend_handles_labels()[0], labels=c.get_legend_handles_labels()[1],
               loc="upper left", bbox_to_anchor=(.12, .614), ncol=2, handlelength=2)
    d = S.place(fig, .83, 6.12, 6.0, .98)
    temporal_lines(d, sr, "partial_r_holding_the_death_composite_fixed", S.C["assay"], "s",
                   "Serum metabolome", "partial_r_interval")
    temporal_lines(d, tr, "partial_r_holding_the_death_composite_fixed", S.C["model"], "D",
                   "Tissue score, same donors", "partial_r_interval", "--")
    all_ci = np.array([r["partial_r_interval"]["ci95"] for r in sr + tr])
    d.axhline(0, color=S.C["field"], lw=.7); d.set_xlim(0, 22); d.invert_xaxis()
    d.set_ylim(float(all_ci[:, 0].min())-.06, float(all_ci[:, 1].max())+.06)
    d.set_xticks([0, 5, 10, 15, 20]); d.set_xlabel("Years before death")
    d.set_ylabel("Endpoint-adjusted correlation"); S.grid(d)
    fig.legend(handles=d.get_legend_handles_labels()[0], labels=d.get_legend_handles_labels()[1],
               loc="upper left", bbox_to_anchor=(.12, .357), ncol=2, handlelength=2)
    e = S.place(fig, 3.20, 8.20, 3.64, .36)
    ypos = np.arange(2)[::-1]
    labels = ["Serum; endpoint excluded", "Serum; covariate adjusted"]
    markers = ["o", "s"]
    for y, value, n, marker in zip(ypos, estimates, ns, markers):
        e.plot([0, value], [y, y], color=S.C["field"], lw=.8)
        e.scatter([value], [y], marker=marker, s=27, color=S.C["assay"], zorder=4)
        e.text(.365, y, f"n={n}", fontsize=8.1, va="center", ha="right")
    e.set_yticks(ypos, labels); e.set_ylim(-.55, 1.55); e.set_xlim(-.03, .39)
    e.set_xlabel("Correlation with subsequent slope"); e.axvline(0, color=S.C["field"], lw=.7); S.grid(e, "x")
    header(fig, "A", .16, .19, "")
    header(fig, "B", 3.64, .19, "")
    header(fig, "C", .16, 3.37, "")
    header(fig, "D", .16, 5.61, "")
    header(fig, "E", .16, 7.72, "")
    caption = (
        "Figure 6 | Molecular scores across cognitive history and after blood collection. "
        "A) Actual visits of the 21 donors represented in all eight tissue lag bins, coloured by "
        "their cached tissue prediction on a linear scale. B) Tissue-score correlation with earlier "
        "cognition (solid diamonds) and partial correlation controlling endpoint cognition (dashed circles). "
        "C) Separately constructed serum predictions versus fold-specific pathology-adjusted cognition "
        "in distinct draw-interval thirds: all 441 donors "
        "(filled circles; 147/third) or intervals below ten years (426; open squares; 142/third). "
        "With prediction and interval standardized, product-term coefficients are −0.1198 (ordinary-least-squares 95% interval "
        "−0.2114 to −0.0283) "
        "and −0.0736 (−0.1608 to 0.0136), respectively. D) Endpoint-adjusted correlations for serum "
        "(black squares, solid) and tissue (blue diamonds, dashed) on the same historical donors. "
        "B/D use recorded median lags and the nearest visit inside each original bin. Ascending-lag bin "
        "rosters are 365/408/400/439/358/278/161/46 (B) and 179/198/204/239/198/155/94/24 (D). "
        "Deepest partials score 42 donors in four eligible folds (B) and 14 in two (D). "
        "B/D bars are stored within-fold Fisher 95% intervals; available within-fold correlations are Fisher-z "
        "averaged. Tissue scores average two nested raw-cognition technical runs; D serum scores are "
        "out-of-fold co-pathology-residual ridge predictions on 253 donors. Connecting lines guide the eye. "
        "E) Subsequent-slope associations from two separate serum evaluations: endpoint-excluded, unadjusted "
        "Pearson correlation (circle; 86 donors) and partial correlation (square; 175). The latter adjusts "
        "cognition at draw, age, sex, education and visit count and uses a different roster/window. "
        "Stems connect zero to estimates; prospective intervals are unavailable."
    )
    return save(fig, out, "figure6_timing", caption,
        {"A": "actual visits of21 donors present in all eight original bins", "B": "full tissue temporal raw/endpoint-adjusted",
         "C": "stored441/426 draw-interval thirds and product-term estimates", "D": "serum/tissue matched temporal partials",
         "E": "distinct86/175 prospective serum evaluations"},
        [TIME_ARTIFACT, SERUM_TIME, STACK_TIME, prospective_path, adjusted_path, draw_path,
         out / "temporal_visit_readback.json", out / "temporal_fixed_donor_observations.npz"],
        {"brain_bins": [{key: row[key] for key in ["years_before_death", "median_lag", "n_donors",
            "r_prediction_vs_composite_at_this_lag", "partial_r_holding_the_death_composite_fixed", "partial_r_interval"]}
            for row in rows],
         "serum_matched_bins": [{key: row[key] for key in ["years_before_death", "median_lag", "n_donors",
            "partial_r_holding_the_death_composite_fixed", "partial_r_interval"]} for row in sr],
         "tissue_matched_bins": [{key: row[key] for key in ["years_before_death", "median_lag", "n_donors",
            "partial_r_holding_the_death_composite_fixed", "partial_r_interval"]} for row in tr],
         "prospective_estimates": estimates, "prospective_counts": ns, "draw_interval_source": draw,
         "matched_partial_interval_limits": [float(all_ci[:, 0].min()), float(all_ci[:, 1].max())],
         "visit_display": load(out / "temporal_visit_readback.json"),
         "stack346_alternative_source": str(STACK_TIME),
         "omitted_main_evaluations": ["plasma528/cognition527 prospective", "multiassay-stack346 historical", "Cox213 conversion"],
         "omission_rationale": "Main timing plate concentrates on serum plus matched tissue history; separate platform/endpoint protocols remain in research records"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reconstruct-rna", action="store_true")
    parser.add_argument("--rna", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / ".scratchpad"):
        raise ValueError("This builder only writes inside project scratch staging")
    out.mkdir(parents=True, exist_ok=True)
    if args.reconstruct_rna:
        reconstruction(out)
    contracts = {}
    if args.rna:
        contracts["rna"] = render_rna(out)
    if args.timing:
        contracts["timing"] = render_time(out)
    if contracts:
        for name, stem in [("rna", "figure4_rna"), ("timing", "figure6_timing")]:
            if name not in contracts and (out / f"{stem}_contract.json").exists():
                contracts[name] = load(out / f"{stem}_contract.json")
        dump(out / "figure_contracts.json", contracts)


if __name__ == "__main__":
    main()
