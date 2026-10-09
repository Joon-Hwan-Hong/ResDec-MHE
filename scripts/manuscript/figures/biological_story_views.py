"""Biological-question plates rendered from recorded results and their saved controls.

The caller supplies the established portfolio/style helpers and output directory. All
contrasts and five-fold means here are display arithmetic on saved estimates; this module
does not fit an estimator, generate a null, or extract a checkpoint representation.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import empirical_views as E
import matplotlib.pyplot as plt
import numpy as np
import style as S
from matplotlib.colors import TwoSlopeNorm
from portfolio_captions import MAIN_CAPTIONS, MAIN_PANELS, SUPP_CAPTIONS, SUPP_PANELS
from portfolio_numbering import supplementary_number, supplementary_stem

RUN_COLOURS = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE"]
RUN_MARKERS = ["o", "s", "^", "D", "v"]
RUN_NAMES = [f"Run {letter}" for letter in "ABCDE"]
TOKEN_SEEDS = [42, 21, 67, 2000]
TOKEN_RUN_INDICES = [0, 1, 2, 4]
TOKEN_RUN_NAMES = ["A", "B", "C", "E"]
DISPLAY = {}
CONTRACTS = {}
SUPP_CONTRACTS = {}
B = None
PANEL_DISPOSITIONS = {
    "former_main2_predictive_nuisance": "Predictive/nuisance inventory omitted; native annotation mixtures S2; historical outcomes main6",
    "former_main3_population_identity_planting": f"Dependence main2; identity/transport main3; planting S{supplementary_number(3)}",
    "former_main4_association_regional": f"Association/control main2; external signs main3; full regionalIG S{supplementary_number(3)}; gene-method evidence S{supplementary_number(4)}",
    "former_main5_assay_protein_vgf": "Assay level main6A; proteins main4B; VGF context in text; matched historical profiles main6C",
    "former_main6_clinical_inputs": f"Postdraw main6D; clinical references S{supplementary_number(7)}; neural functional controls S{supplementary_number(8)}; jointblood main5A",
    "omitted_low_priority_displays": ["22method benchmark forest/learning/domain plots (baseline table retained)",
        "PCdimension/enrichment null plots", "mitochondrial leading-gene rank example",
        "operating-point inventory", "score/latent integration null-screen plots",
        "whole-history five-assay line and direct serum-slope null plot", "same-protein plasma null rank profile",
        "predictive-validation plate", "timing-reference plate", "rate-window plate",
        "full attention-run variation plate", "technical/composition/RNA-quality inventory",
        "encoder/base increment plot row (result retained in prose)"],
    "omission_scope": "Scientific artifacts stay unchanged in the lab archive; this is a selective paper portfolio, not an experiment inventory",
}


def read(path):
    return B.load(path)


def remember(key, paths, fields, values, scope):
    DISPLAY[key] = {"sources": paths, "fields": fields, "values": values, "scope": scope}


def section(fig, letter, x, top, label):
    width, height = fig.get_size_inches()
    fig.text(x / width, 1 - top / height, letter, fontsize=10, weight="bold", va="bottom")


def key(fig, x, top, width, handles, ncol=2):
    height = 0.18 * int(np.ceil(len(handles) / ncol)) + 0.03
    return E.key(fig, x, top, width, height, handles, ncol=ncol, fontsize=8)


def line_handle(label, colour, marker, linestyle="-"):
    handle = E.handle(label, colour, marker)
    handle.set_linewidth(1)
    handle.set_linestyle(linestyle)
    return handle


def finish(fig, number, caption, panels, sources, family=None):
    # The reviewed publication contract owns caption decoding and current labels.
    # Stable family numbers continue to index the scientific render functions.
    caption = (SUPP_CAPTIONS if family else MAIN_CAPTIONS)[number]
    panels = (SUPP_PANELS if family else MAIN_PANELS)[number]
    assert len(caption.split()) <= 260
    assert all((S.ROOT / path).is_file() for path in sources), sources
    for ax in fig.axes:
        B.model_names(ax)
        B.compact_counts(ax)
    stem = supplementary_stem(number) if family else f"figure{number}"
    paths = S.write(fig, stem)
    B.RENDERS[stem] = {
        "stem_at_render": stem, "source_sha256_at_read": dict(B.INPUTS)
    }
    record = {
        "number": number, "caption": caption, "panels": panels, "sources": sources,
        "path": str(paths[0].relative_to(S.ROOT)),
        "svg_path": str(paths[1].relative_to(S.ROOT)),
        "sha256": hashlib.sha256(paths[0].read_bytes()).hexdigest(),
        "width_inches": float(fig.get_figwidth()), "height_inches": float(fig.get_figheight()),
        "embedding_width_inches": 6.5,
    }
    if family:
        record["scientific_family_id"] = family
        record["display_number"] = supplementary_number(number)
        SUPP_CONTRACTS[number] = record
    else:
        CONTRACTS[number] = record


def population_information():
    src = "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json"
    ref = "outputs/canonical/interpretability/loco_reporting_table.json"
    assoc = "outputs/canonical/interpretability/moderation_abundance_floor_report.json"
    d = read(src)["strata"]["all_donors"]
    reported = {row["cell_type"]: row for row in read(ref)["per_cell_type"]}
    a = read(assoc)
    pc = dict(a["floor"]["n_sig_rra_q"]["per_cell_type"])
    pc.update(a["floor"]["n_sig_rra_q"].get("deep_projection_populations", {}))
    cells = sorted(pc, key=lambda c: -reported[c]["loco_mean_5seeds"])
    assert len(cells) == 16
    values = np.array([[d["delta_r2_canonical_minus_occluded"][seed][c]
                        for seed in E.SEED_KEYS] for c in cells])
    means = np.array([reported[c]["loco_mean_5seeds"] for c in cells])
    assert np.allclose(values.mean(1), means, atol=1e-12, rtol=0)
    counts = np.array([pc[c]["observed"] for c in cells])
    supported = set(a["floor"]["clears_its_own_floor"]["cell_types"])
    assert len(supported) == 7
    fig = plt.figure(figsize=(S.WIDTH, 7.3))
    effect = S.place(fig, 2.08, 0.72, 2.05, 4.95)
    count = S.place(fig, 4.61, 0.72, 1.34, 4.95)
    status = S.place(fig, 6.43, 0.72, 0.39, 4.95)
    ys = np.arange(len(cells))
    for i, (colour, marker) in enumerate(zip(RUN_COLOURS, RUN_MARKERS)):
        effect.scatter(values[:, i], ys + (i - 2) * .12, s=17, marker=marker,
                       color=colour, edgecolors="white", linewidths=.3, zorder=3)
    effect.plot(means, ys, "|", color=S.C["ink"], ms=9, mew=1.3)
    effect.set_yticks(ys, [S.short(c) for c in cells]); effect.invert_yaxis()
    effect.set_xlabel(r"Expression-zeroing $R^2$ loss")
    effect.axvline(0, color=S.C["field"], lw=.7)
    span = float(np.ptp(values))
    effect.set_xlim(float(values.min()) - .07 * span, float(values.max()) + .07 * span)
    assert effect.get_xlim()[0] < values.min() and effect.get_xlim()[1] > values.max()
    S.grid(effect, "x")
    count.barh(ys, counts, height=.53, color=S.C["field"], edgecolor="none")
    count.set_xlabel("Consensus genes")
    count.set_xticks([0, 100, 200]); count.set_xlim(0, 245)
    status.scatter(np.zeros(len(cells)), ys, s=27,
                   facecolors=[S.C["ink"] if c in supported else "white" for c in cells],
                   edgecolors=S.C["ink"], linewidths=.8)
    status.set_xticks([]); status.set_xlabel("Control")
    for ax in (count, status):
        ax.set_ylim(effect.get_ylim()); ax.set_yticks(ys, []); ax.tick_params(axis="y", length=0)
    for ax in (effect, count, status): ax.set_ylim(15.6, -.6)
    key(fig, 1.1, 6.24, 5.8, [E.handle(n, c, m) for n, c, m in
        zip(RUN_NAMES, RUN_COLOURS, RUN_MARKERS)] + [E.handle("Stored run mean", S.C["ink"], "|")], 3)
    key(fig, 1.1, 6.74, 5.8, [E.handle("Reference exceeded", S.C["ink"]),
                              E.handle("Other population", S.C["ink"], open_marker=True)], 2)
    section(fig, "A", .20, .33, "")
    section(fig, "B", 4.43, .33, "")
    section(fig, "C", 6.23, .33, "")
    fig.texts[-1].set_x(6.74/S.WIDTH)
    fig.texts[-1].set_y(1-.64/7.3)
    fig.texts[-1].set_horizontalalignment("center")
    remember("population_information", [src, ref, assoc],
             ["strata.all_donors.delta_r2_canonical_minus_occluded", "per_cell_type.loco_mean_5seeds",
              "floor.n_sig_rra_q", "floor.clears_its_own_floor"],
             {"cells": cells, "seed_keys": E.SEED_KEYS, "run_names": RUN_NAMES,
              "effects": values.tolist(), "stored_means": means.tolist(),
              "gene_counts": counts.tolist(), "reference_exceeded": [c in supported for c in cells]},
             "516 donors; five technical initializations on the same frozen folds; separate estimands")
    finish(fig, 2,
        "Figure 2 | Cell-population prediction dependence and expression associations. "
        "A) Sixteen median-present populations ordered by the stored five-run mean raw-cognition "
        "composite R² loss after prediction-time expression zeroing. TabPFN is fixed; pooled and "
        "regional encoder expression changes while nucleus, presence and communication inputs remain. "
        "Five colours, shapes and within-row offsets identify technical Runs A–E; black ticks show "
        "their stored mean. All runs use the same 516 donors and frozen folds. B) Gene counts at "
        "robust-rank-aggregation Storey q below 0.10 from partial association, mediation and two "
        "interaction procedures. C) Filled circles identify populations whose observed values exceed "
        "every sampling-depth-preserving donor-reassignment draw separately for gene count below "
        "the fixed observed-consensus raw RRA p threshold and minus log10 tenth-smallest raw RRA p; "
        "open circles identify the other populations. This control status uses twenty draws and "
        "distinct statistics from the q-threshold count. Rows align across A–C; prediction dependence, "
        "association counts and control status retain their separate definitions. Negative A values "
        "mean expression zeroing increased R². IT, intratelencephalic; NP, near-projecting; CT, "
        "corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence.",
        {"A": "80 recorded five-run expression-zeroing costs", "B": "16 Storey-q gene counts",
         "C": "separate two-statistic sampling-reference status"}, [src, ref, assoc])


def molecular_identity():
    src = "outputs/canonical/interpretability/splatter_marker_identity_deployed_by_component.json"
    d = read(src)
    fig = plt.figure(figsize=(S.WIDTH, 8.6))
    ax = S.place(fig, .78, .70, 6.03, 1.78)
    genes = ["SST", "NPY", "NOS1", "CHODL", "PVALB", "VIP", "LAMP5"]
    components = ["dlpfc_only", "multiregion_only", "both"]
    colours = [S.C["lead"]] * 3
    marks = ["o", "s", "^"]
    records = []
    for j, (component, colour, marker) in enumerate(zip(components, colours, marks)):
        row = d["by_component"][component]
        for i, gene in enumerate(genes):
            v = row["target_markers" if gene in row["target_markers"] else "negative_markers"][gene]
            x, y = i + (j - 1) * .16, v["share_rank_1"] * 100
            ci = v.get("share_rank_1_ci95_wilson")
            if ci is not None: ax.plot([x, x], np.array(ci) * 100, color=colour, lw=1)
            ax.plot(x, y, marker, color=colour, ms=4)
            records.append({"component": component, "gene": gene, **v})
    ax.set_xticks(range(len(genes)), genes, fontstyle="italic")
    ax.set_ylabel("Donors with leading expression, %")
    ax.set_ylim(-4, 104); S.grid(ax, "y")
    key(fig, .84, 2.90, 6, [E.handle("DLPFC only; n=327", colours[0], marks[0]),
        E.handle("Multiregion only; n=70", colours[1], marks[1]),
        E.handle("Both; n=40", colours[2], marks[2])], 2)
    ext = S.place(fig, 1.88, 3.81, 2.13, 3.42)
    B.external_markers(ext)
    ext.set_yticklabels([t.get_text().replace("prefrontal", "dorsolateral frontal")
                        for t in ext.get_yticklabels()])
    ext.set_xlabel("Marker-leading donors, %")
    ordering = S.place(fig, 5.42, 3.82, 1.48, 1.07)
    B.OLD[4].panel_b(ordering)
    transport_source="outputs/canonical/interpretability/loco_ordering_transport_seaad.json"
    transport=read(transport_source)
    external=transport["by_field"]["delta_r2_vs_canonical"]["mean_spearman"]
    old=read("outputs/canonical/interpretability/row_content_transport_restriction.json")[
        "precondition_unrestricted_reproduces_registered"]["residual_delta_spearman"]["recomputed"]
    changed=0
    for line in ordering.lines:
        xx=np.asarray(line.get_xdata())
        if xx.size==1 and abs(float(xx[0])-old)<1e-12:
            line.set_xdata([external]);changed+=1
    assert changed==1
    remember("ordering_metric_selection",[transport_source],
        ["by_field.delta_r2_vs_canonical.mean_spearman","benchmarks"],
        {"external_r2_order_correlation":external,"internal_r2_references":transport["benchmarks"],
         "delta_spearman_alternative_not_plotted":old},
        "Common expression-zeroing R2-effect metric; between-ordering agreement is Spearman")
    ordering.set_yticklabels(["Resampling", "Retraining", "SEA-AD"])
    ordering.set_xlabel("Ordering correlation")
    signs = S.place(fig, 5.42, 6.06, 1.48, 1.14)
    B.OLD[5].panel_d(signs)
    B.recolor(signs, S.C["model"], S.C["assay"])
    signs.set_yticklabels(["DFC; n=77", "MEC; n=78", "MTG; n=81"])
    signs.set_xlabel("Interaction sign agreement")
    key(fig, 4.63, 5.33, 2.4, [E.handle("Random ordering ± SD", S.C["null"], band=True)], 1)
    key(fig, .8, 7.74, 6.12, [E.handle("SST", S.C["lead"], "D"),
        E.handle("CSF1R", S.C["glia"], "s"), E.handle("Wilson interval", S.C["ink"], line=True),
        E.handle("Observed signs", S.C["assay"], "D"), E.handle("Null median", S.C["field"], "|"),
        E.handle("Null median–percentile", S.C["null"], band=True)], 3)
    section(fig, "A", .18, .32, "")
    section(fig, "B", .18, 3.48, "")
    section(fig, "C", 4.58, 3.48, "")
    section(fig, "D", 4.58, 5.68, "")
    remember("source_marker_identity", [src], ["by_component.*.target_markers/negative_markers"],
             records, "Marker-specific scored donor counts; source component is not anatomical region")
    finish(fig, 3,
        "Figure 3 | Molecular identity, input-source differences and independent tissue evidence. "
        "A) Within-person leadership of marker expression in the SST/NPY/NOS1 population across "
        "DLPFC-only, multiregion-only and overlapping RNA-input components. Shapes "
        "identify sources; orange consistently identifies the sparse population. Bars are stored "
        "Wilson intervals where recorded. Counts are eligible "
        "donors, not nuclei. B) SST leadership in that population and CSF1R leadership in microglia "
        "across ten SEA-AD regions. Row counts give SST/CSF1R scored donors; bars are Wilson "
        "intervals. Regions share donors. C) Spearman agreement of population orderings based on "
        "expression-zeroing R² effects with the foundation prediction fixed, under "
        "internal resampling, retraining and external transport. The random-order reference is "
        "stored mean plus or minus one SD. D) Concordance of fitted pathology-by-expression "
        "product-term signs in SEA-AD DFC, MEC and MTG. Diamonds show observed agreement; grey "
        "ticks mark stratum-permutation medians, and bands span median to the recorded 95th "
        "percentile. These external signs are a separate analysis from the mixed association "
        "consensus. DFC, dorsolateral frontal cortex; MEC, medial entorhinal cortex; MTG, middle "
        "temporal gyrus. Local labels name B's other regions.",
        {"A": "source-specific marker leadership", "B": "ten-region marker identity",
         "C": "R2-effect ordering transport; agreement measured by Spearman", "D": "external product-term signs"},
        [src, "outputs/canonical/interpretability/marker_identity_across_cohorts.json",
         "outputs/canonical/interpretability/row_content_transport_restriction.json",transport_source,
         "outputs/replication/seaad_copath/reporting_decision.json"])


def protein_scan(ax):
    src = "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"
    d = read(src); rows = d["rows"]
    assert len(rows) == 67 and d["n_heldout"] == 195 and d["n_train"] == 250
    assert (min(r["n_train"] for r in rows), max(r["n_train"] for r in rows)) == (240,250)
    assert (min(r["n_heldout"] for r in rows), max(r["n_heldout"] for r in rows)) == (162,195)
    hits = sorted([r for r in rows if r["q_BH"] < .05], key=lambda r: -np.log10(r["q_BH"]))
    assert len(hits) == d["n_surviving_BH"] == 10
    for r in rows:
        ax.plot(r["r"], -np.log10(r["q_BH"]), "o", ms=4,
                mfc=S.C["assay"] if r in hits else "white",
                mec=S.C["assay"] if r in hits else S.C["field"], mew=.7)
    for r, y in zip(hits, np.linspace(1.52, .35, len(hits))):
        ax.plot([r["r"], .28], [-np.log10(r["q_BH"]), y], color=S.C["field"], lw=.45)
        ax.text(.285, y, r["protein"], va="center", fontsize=8)
    ax.axhline(-np.log10(.05), color=S.C["field"], ls="--", lw=.7)
    ax.set_xlim(-.05, .40); ax.set_ylim(-.08, 1.88)
    ax.set_xticks([0, .1, .2]); ax.set_xlabel("Held-out protein prediction r")
    ax.set_ylabel(r"$-\log_{10}$ BH q"); S.grid(ax)
    remember("serum_brain_proteins", [src], ["rows", "n_train", "n_heldout"], rows,
             "67 proteins; fitting/scoring pools250/195; individual counts240–250/162–195; ten BH-supported names")


def brain_blood_molecules():
    src = "outputs/canonical/modalities_snapshot/peripheral_vs_central_myeloid.json"
    molecular = read(src)
    assert molecular["n_donors"] == 136
    m = molecular["arm_a_donor_identity"]
    sets = ["microglia_expressed_genes", "every_shared_gene"]
    specs = m["specificity_gap_per_cell_type"]
    assert [specs[g]["n_genes"] for g in sets] == [1633,1714]
    assert all(specs[g]["null_of_the_max"]["n_perm"] == 1000 and
               specs[g]["null_of_the_max"]["p_for_microglia"] == .001 for g in sets)
    cells = sorted(specs[sets[1]]["gap"], key=lambda c: -specs[sets[1]]["gap"][c])
    arr = np.array([[specs[g]["gap"][c] for g in sets] for c in cells])
    assert arr.shape == (31, 2) and cells[0] == "Microglia"
    fig = plt.figure(figsize=(S.WIDTH, 7.65))
    heat = S.place(fig, 2.03, .82, 1.12, 5.38)
    im = heat.imshow(arr, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-.021,vcenter=0,vmax=.021))
    heat.set_yticks(range(31), [S.short(c) for c in cells])
    heat.set_xticks([0, 1], ["Microglia\nexpressed", "All\nshared"])
    heat.tick_params(axis="both", length=0); S.heatmap_frame(heat)
    for i in range(31):
        for j in range(2):
            v = arr[i,j]
            heat.text(j,i,"+" if v>0 else "−" if v<0 else "0",ha="center",va="center",
                      fontsize=8,color="white" if abs(v)>.012 else S.C["ink"])
    cax = S.place(fig, 2.03, 6.96, 1.12, .09)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-.02, 0, .02])
    cb.set_label("Same-donor correlation gap")
    protein = S.place(fig, 4.16, .84, 2.71, 5.36)
    protein_scan(protein)
    key(fig, 4.04, 6.85, 2.96, [E.handle("BH-supported", S.C["assay"]),
        E.handle("Other protein", S.C["field"], open_marker=True),
        E.handle("BH threshold",S.C["field"],line=True,linestyle="--")], 1)
    section(fig, "A", .16, .35, "")
    section(fig, "B", 3.85, .35, "")
    remember("myeloid_specificity", [src], ["arm_a_donor_identity.specificity_gap_per_cell_type.*.gap"],
        {"populations": cells, "gene_sets": sets, "genes": [1633, 1714], "gaps": arr.tolist()},
        "136 paired donors; both sides adjusted for sex, age, microglial nuclei/read counts; donor permutation")
    finish(fig, 4,
        "Figure 4 | Assay-specific relationships between blood and brain molecules. A) Monocyte "
        "RNA versus each of 31 brain populations in 136 paired donors, after sex, age, microglial "
        "nucleus count and monocyte read-depth adjustment. Shade shows mean own-donor minus "
        "other-donor cross-gene correlation after per-gene standardization. Columns use 1,633 "
        "microglia-expressed or all 1,714 shared genes. Microglia's gaps are 0.0209 and 0.0195; "
        "each has p 0.001 against the maximum-population gap across 1,000 donor permutations. "
        "Signs mark gap direction; zero identifies a stored rounded zero. Donors are the independent units. "
        "B) Serum prediction of all 67 targeted brain proteins, with fitting/scoring pools of "
        "250/195 donors. Individual proteins use 240–250 fitting and 162–195 outside-cohort "
        "scoring donors; the ten supported proteins use 194–195. Filled named points survive "
        "BH correction; open "
        "points are the other proteins; the dashed line marks BH q=0.05. RNA correspondence "
        "and protein prediction are separate measurements. Protein symbols name measured proteins. "
        "IT, intratelencephalic; NP, near-projecting; CT, corticothalamic; OPC, oligodendrocyte "
        "precursor; CGE/MGE, caudal/medial ganglionic eminence.",
        {"A": "31 populations by two myeloid gene sets", "B": "67 serum-to-brain proteins"},
        [src, "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"])


def attention_arrays():
    real, shuffled, gain = [], [], []
    paths = []
    for seed in TOKEN_SEEDS:
        rp = f"outputs/canonical/am_tokens_attention_mass_seed{seed}.json"
        sp = f"outputs/canonical/am_tokens_shuffled_attention_mass_seed{seed}.json"
        gp = f"outputs/canonical/am_tokens_vs_shuffled_seed{seed}.json"
        r, s, g = read(rp), read(sp), read(gp)
        assert len(r["per_fold"]) == len(s["per_fold"]) == len(g["per_fold"]) == 5
        for a, b in zip(r["per_fold"], s["per_fold"]):
            assert a["fold"] == b["fold"] and a["n_covered"] == b["n_covered"]
            assert a["hgt_from_ct"]["mass_uncovered_max"] == b["hgt_from_ct"]["mass_uncovered_max"] == 0
        assert [a["n_donors"] for a in r["per_fold"]] == [104,103,103,103,103]
        assert [a["n_covered"] for a in r["per_fold"]] == [69,67,65,68,77]
        real.append(r); shuffled.append(s); gain.append(g); paths += [rp, sp, gp]
    cells = list(real[0]["per_fold"][0]["hgt_from_ct"]["mass_covered_per_celltype"])
    queries = np.empty((31, 2, 4, 5, 2)); platforms = list(real[0]["per_fold"][0]["per_platform_mass_covered"])
    pvals = np.empty((5, 4, 5, 2))
    for j, (r, s) in enumerate(zip(real, shuffled)):
        for f in range(5):
            for k, a in enumerate((r, s)):
                for o, op in enumerate(("hgt_from_ct", "ct_from_hgt")):
                    v = a["per_fold"][f][op]["mass_covered_per_celltype"]
                    assert set(v) == set(cells)
                    queries[:, o, j, f, k] = [v[c] for c in cells]
                pvals[:, j, f, k] = [a["per_fold"][f]["per_platform_mass_covered"][p] for p in platforms]
    remember("blood_attention_marginals", paths,
        ["per_fold.*.hgt_from_ct/ct_from_hgt.mass_covered_per_celltype", "per_fold.*.per_platform_mass_covered"],
        {"cells": cells, "token_seeds": TOKEN_SEEDS, "query_axes": ["cell", "operation", "run", "fold", "real/control"],
         "query_values": queries.tolist(), "platforms": platforms, "platform_values": pvals.tolist(),
         "n_covered": [69, 67, 65, 68, 77]},
        "Marginals only; covered-donor mean, not population-present mean; platform missingness contributes zeros")
    return cells, queries, platforms, pvals, real, gain, paths


def blood_models():
    """Saved alternative-input effects and separate run-level routing marginals."""
    cells, queries, platforms, pvals, real, gains, paths = attention_arrays()
    with plt.rc_context({"font.size":10.5,"axes.labelsize":10.1,"xtick.labelsize":10.1,
                         "ytick.labelsize":10.1,"legend.fontsize":10.1}):
        fig=plt.figure(figsize=(S.WIDTH,8.95))
        perf=S.place(fig,1.86,.56,1.72,1.25)
        sources=["outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json",
                 "outputs/canonical/blood_encoder_residual/arm_vs_null.json"]
        records=[read(path) for path in sources]
        rows=[(label,d["paired_difference"],d["interval"],S.C["model"],"D")
              for label,d in zip(["Raw cognition","Pathology-\nadjusted level"],records)]
        B.forest(perf,rows,"Spearman difference",(-.26,.60))
        perf.set_xticks([-.2,0,.2,.4,.6])
        for j,d in enumerate(records):
            perf.plot(list(d["per_fold_difference"].values()),[1-j]*5,"o",
                      mfc="white",mec=S.C["model"],ms=4,mew=.8)
        # The adjacent aggregate uses its recorded t interval on four technical-run means.
        gain_source="outputs/canonical/am_tokens_attention_vs_gain.json"
        aggregate=read(gain_source)["accuracy_across_seeds"]
        net_value=aggregate["four_seed_mean"]
        net_ci=aggregate["constructions"]["t3_on_the_four_seed_means"]["ci95"]
        gain_ax=S.place(fig,4.72,.56,2.21,1.25)
        scatter_values=[]
        for op,filled in [("hgt_from_ct",True),("ct_from_hgt",False)]:
            for j,(r,g) in enumerate(zip(real,gains)):
                xx=[a[op]["mass_covered_mean"] for a in r["per_fold"]]
                yy=[a["delta_r2"] for a in g["per_fold"]]
                colour=RUN_COLOURS[TOKEN_RUN_INDICES[j]]
                gain_ax.scatter(xx,yy,s=25,marker=RUN_MARKERS[TOKEN_RUN_INDICES[j]],
                                facecolors=colour if filled else "white",edgecolors=colour,linewidths=.8)
                scatter_values.append({"operation":op,"run":TOKEN_RUN_NAMES[j],"seed":TOKEN_SEEDS[j],
                                       "attention":xx,"raw_cognition_delta_r2":yy})
        gain_ax.axhline(0,color=S.C["field"],lw=.7)
        gain_ax.set_xlabel("Signature-key attention")
        gain_ax.text(.5,1.04,r"Raw-cognition $\Delta R^2$",transform=gain_ax.transAxes,
                     ha="center",va="bottom",fontsize=10.1)
        gain_ax.tick_params(axis="y",labelleft=False)
        S.grid(gain_ax)
        net=S.place(fig,4.22,.56,.32,1.25)
        net.sharey(gain_ax)
        net.plot([.5,.5],net_ci,color=S.C["ink"],lw=1.3)
        net.plot(.5,net_value,"o",color=S.C["ink"],ms=4.5)
        net.axhline(0,color=S.C["field"],lw=.7)
        net.set_xlim(0,1);net.set_xticks([])
        net.text(.5,1.04,"Net",transform=net.transAxes,ha="center",va="bottom",fontsize=10.1)
        E.key(fig,.66,2.31,3.24,.22,[E.handle("Mean / interval",S.C["model"],"D",line=True),
            E.handle("Fold mean",S.C["model"],open_marker=True)],2,10.1)
        E.key(fig,4.19,2.31,2.73,.22,[E.handle("Net: 95% t interval",S.C["ink"],line=True)],1,10.1)
        E.key(fig,.66,2.61,6.30,.22,[E.handle("Gene/communication queries; filled",S.C["ink"]),
            E.handle("Nucleus queries; hollow",S.C["ink"],open_marker=True)],2,10.1)
        E.key(fig,.66,2.92,6.30,.22,[E.handle(f"Run {letter}",RUN_COLOURS[index],RUN_MARKERS[index])
            for letter,index in zip(TOKEN_RUN_NAMES,TOKEN_RUN_INDICES)],4,10.1)
        # Same five-fold display means, preserving both operations and all four runs.
        fold_means=queries.mean(axis=3)
        contrast=fold_means[...,0]-fold_means[...,1]
        table=read("outputs/canonical/interpretability/loco_reporting_table.json")["per_cell_type"]
        present=[r["cell_type"] for r in sorted(table,key=lambda r:-r["loco_mean_5seeds"])]
        if len(present)!=16 or len(set(present))!=16:raise ValueError("Expected sixteen retained query positions")
        selected=[cells.index(c) for c in present]
        maps=contrast[selected]
        platform_contrast=pvals.mean(axis=2)[...,0]-pvals.mean(axis=2)[...,1]
        if np.max(np.abs(maps))>.12 or np.max(np.abs(platform_contrast))>.03:
            raise ValueError("Source extrema exceed the approved signed display scale")
        def signed(ax,values,bound,compact_runs=False):
            im=ax.imshow(values,aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound))
            ax.set_xticks(range(4),TOKEN_RUN_NAMES if compact_runs else [f"Run {r}" for r in TOKEN_RUN_NAMES])
            ax.xaxis.tick_top();ax.tick_params(axis="both",length=0,pad=3)
            if compact_runs:
                ax.text(-.04,1.016,"Run",transform=ax.transAxes,ha="right",va="bottom",fontsize=10.1)
            S.heatmap_frame(ax)
            for row,col in np.ndindex(values.shape):
                v=values[row,col]
                ax.text(col,row,"+" if v>0 else "−" if v<0 else "0",ha="center",va="center",
                        fontsize=10.5,color="white" if abs(v)>.5*bound else S.C["ink"])
            return im
        axes=[S.place(fig,3.40,3.98,1.56,2.88),S.place(fig,5.31,3.98,1.56,2.88)]
        for o,ax in enumerate(axes):
            im=signed(ax,maps[:,o,:],.12,compact_runs=True)
            ax.set_yticks(range(16),[S.short(c) for c in present] if o==0 else [])
            if o==0:
                for t,c in zip(ax.get_yticklabels(),present):
                    t.set_color(S.C["ink"])
                    if c in (S.LEAD,"Deep-layer near-projecting"):
                        t.set_fontweight("bold")
        for x,label in [(4.18,"Gene/communication\nqueries"),(6.09,"Nucleus\nqueries")]:
            fig.text(x/S.WIDTH,1-3.46/8.95,label,ha="center",va="top",fontsize=10.1)
        cax=S.place(fig,3.40,7.20,3.47,.09)
        cb=fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[-.12,0,.12])
        cb.ax.set_xticklabels(["−.12","0","+.12"])
        cb.set_label("Signature-key attention contrast",fontsize=10.1,labelpad=4)
        cb.ax.xaxis.set_label_position("top")
        # Platform fields already marginalize the gene/communication query operation.
        platform_order=["metabolon","baker","leiden","somascan","monocyte"]
        order=[platforms.index(p) for p in platform_order]
        dmap=platform_contrast[order]
        dh=S.place(fig,3.40,7.91,3.10,.90)
        dim=signed(dh,dmap,.03)
        dh.set_yticks(range(5),["Serum metabolome","Serum lipidome","Serum oxylipins","Plasma proteins","Monocyte RNA"])
        for t in dh.get_yticklabels():t.set_color(S.C["ink"])
        dc=S.place(fig,6.70,7.91,.09,.90)
        dcb=fig.colorbar(dim,cax=dc,ticks=[-.03,0,.03])
        dcb.ax.set_yticklabels(["−.03","0","+.03"])
        dcb.ax.text(.5,1.04,"Δ",transform=dcb.ax.transAxes,ha="center",va="bottom",fontsize=10.5)
        for letter,x,y,label in [("A",.16,.31,"Blood-input encoders"),
            ("B",4.19,.31,"Exploratory routing–content relation"),
            ("C",.16,3.25,"Signature routing at population positions"),
            ("D",.16,7.52,"Assay-key allocation contrast")]:
            fig.text(x/S.WIDTH,1-y/8.95,letter,fontsize=12,weight="bold",va="bottom")
            fig.text((x+.25)/S.WIDTH,1-y/8.95,label,fontsize=10.5,va="bottom")
        remember("blood_encoder_readouts",sources,["paired_difference","interval","per_fold_difference"],records,
                 "Two neural-only blood targets;272donors>=two assays;autopsy pathology/donor context retained;four runs/five folds")
        remember("attention_display_means",paths+[gain_source],["saved fold marginals","accuracy_across_seeds"],
            {"present_populations":present,"operation_order":["hgt_from_ct","ct_from_hgt"],
             "run_names":TOKEN_RUN_NAMES,"run_seeds":TOKEN_SEEDS,"population_per_run":maps.tolist(),
             "population_matrix":maps.mean(axis=2).tolist(),"full31x8":contrast.reshape(31,8).tolist(),
             "platform_order":platform_order,"platform_per_run":dmap.tolist(),
             "platform_matrix":platform_contrast.tolist(),"net_delta_r2":net_value,"net_ci95_t3":net_ci,
             "scatter_values":scatter_values,"C_norm":[-.12,.12],"D_norm":[-.03,.03],
             "arithmetic":"Unweighted mean of five stored fold summaries within run; real minus matched content shuffle"},
            "Two independent operations;four technical runs on frozen folds;covered-donor query means;absent-platform zeros;separate marginals")
        finish(fig,5,MAIN_CAPTIONS[5],MAIN_PANELS[5],sources+paths+[gain_source])


def cognitive_time():
    read("outputs/canonical/brain_signal_in_time.json")
    hist = read("outputs/canonical/blood_stacked_signal_in_time.json")
    fig = plt.figure(figsize=(S.WIDTH, 9.0))
    level=S.place(fig,1.96,.64,4.90,1.36)
    B.assay_scores(level)
    for line in level.lines:
        if line.get_marker() in {"D","o"}:line.set_markersize(4.5)
    level.tick_params(axis="y",labelsize=8)
    level.set_xlabel("Held-out resilience r")
    key(fig,.82,2.47,6.04,[E.handle("Circulating assay",S.C["assay"],"D"),
        E.handle("Monocyte RNA",S.C["assay"]),E.handle("Monocyte detectable r",S.C["field"],"|")],3)
    a = S.place(fig, .77, 3.18, 6.12, .81)
    B.strata(a)
    if a.get_legend() is not None: a.get_legend().remove()
    a.set_xlabel("Lag bin, years / n high–low")
    a.set_ylabel("Residual-level correlation")
    key(fig, .86, 4.59, 5.9, [line_handle("High death-time pathology", S.C["model"], "o"),
        line_handle("Low death-time pathology", S.C["field"], "s", "--")], 2)
    b = S.place(fig, .77, 5.24, 6.12, .84)
    bb = hist["arms"]["blood"]["bins"]; bt = hist["arms"]["brain_on_the_blood_donors"]["bins"]
    assert [r["n_donors"] for r in bb] == [r["n_donors"] for r in bt]
    # The first bin overlaps the conditioning endpoint; the historical display starts later.
    for rows, colour, marker in [(bb[1:], S.C["assay"], "o"), (bt[1:], S.C["model"], "D")]:
        for i, r in enumerate(rows):
            lo, hi = r["partial_r_interval"]["ci95"]
            b.plot([i, i], [lo, hi], color=colour, lw=.85)
        b.plot(range(len(rows)), [r["partial_r_holding_the_death_composite_fixed"] for r in rows],
               marker=marker, color=colour, ms=4, lw=1)
    b.axhline(0, color=S.C["field"], lw=.7)
    b.set_xticks(range(len(bb)-1), B.lag_labels(bb[1:]))
    b.set_xlabel("Lag bin, years / paired n")
    b.set_ylabel("Endpoint-adjusted r"); S.grid(b, "y")
    key(fig, .9, 6.67, 5.85, [line_handle("Blood ridge stack", S.C["assay"], "o"),
        line_handle("ResDec-MHE", S.C["model"], "D")], 2)
    c = S.place(fig, 2.39, 7.35, 4.46, 1.10)
    B.forecasts(c); c.set_xlabel("Post-draw correlation"); c.set_xlim(-.06, .42)
    comparison = read("outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json")
    section(fig, "A", .17, .31, "")
    section(fig, "B", .17, 2.87, "")
    section(fig, "C", .17, 4.94, "")
    section(fig, "D", .17, 7.04, "")
    sources = ["outputs/canonical/brain_signal_in_time.json", "outputs/canonical/blood_stacked_signal_in_time.json",
        "outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json",
        "outputs/canonical/blood_only_student_outside_the_cohort.json",
        "outputs/canonical/cogn_residual/prognostic_cognitive_slope.json",
        "outputs/canonical/cogn_residual/matched_clinical_vs_composite.json",
        "outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json"]
    remember("clinical_time_source_contract", sources,
             ["bins.r_vs_residual_by_death_time_burden", "arms.*.bins.partial_r_holding_the_death_composite_fixed",
              "per_fold.r2_cognitive_score/r2_composite_donor_matched", "*.arms.*.r"],
             {"historical_matched_counts": [r["n_donors"] for r in bb[1:]],
              "two_stage_arms": comparison}, "Different targets, windows and donor sets remain separate")
    finish(fig, 6,
        "Figure 6 | Attained cognition, timing and clinical reference information. A) Standalone "
        "ridge prediction of pathology-adjusted cognitive level outside the modelling cohort. "
        "Serum/lipidome/oxylipins/plasma/monocyte score 194/155/192/710/107 donors and fit "
        "253/214/252/173/136. Fixed-size marks identify labelled assays; stems connect zero to each "
        "estimate. The grey tick is the monocyte design's detectable correlation. Each assay has "
        "its own donor roster; the monocyte predictor additionally uses age and sex. "
        "B) Earlier pathology-adjusted cognitive level in high/low "
        "death-time-pathology groups. C) Blood-stack "
        "and tissue-score partial correlations on the same donors in each lag bin, holding cognition "
        "at death. B/C use categorical lag-bin spacing; counts are scored donors. C starts at the "
        "one-to-two-year interval to keep the conditioning endpoint separate; bars are stored "
        "within-fold Fisher 95% intervals. D) Distinct post-draw estimates: unadjusted endpoint-excluded "
        "serum n=86, adjusted serum n=175, plasma n=528 and cognition-at-draw n=527. The adjusted "
        "serum point controls cognition at draw, age, sex, education and visit count; the other "
        "rows are unadjusted Pearson estimates.",
        {"A":"five heldout level-assay results","B":"earlier cognitive level by death-time pathology",
         "C":"matched blood/tissue historical partials","D":"distinct postdraw estimands"},sources+
        ["outputs/canonical/modalities_snapshot/serum_heldout_corrected.json","outputs/monocyte_quant/resilience_arm.json"])


def validation_support():
    fig = plt.figure(figsize=(S.WIDTH, 8.45))
    a = S.place(fig, .8, .68, 2.72, 1.14); B.nested(a)
    b = S.place(fig, 5.29, .68, 1.58, 1.14); B.psychad(b)
    key(fig, .84, 2.36, 6, [E.handle("TabPFN", S.C["tabpfn"], open_marker=True),
        E.handle("Nested ResDec-MHE", S.C["model"], open_marker=True),
        E.handle("Matched fold", S.C["field"], line=True),
        E.handle("CDR pairing", S.C["tabpfn"]), E.handle("Residual pairing", S.C["tabpfn"], "s")], 3)
    data = E.seaad_data(B.track)
    limits = (min(x["y_tabpfn"].min() for x in data)-.2, max(x["y_tabpfn"].max() for x in data)+.2)
    axes = []
    for j, (d, name, colour) in enumerate(zip(data,["TabPFN","ResDec-MHE","Shuffled base"],
                                            [S.C["tabpfn"],S.C["model"],S.C["field"]])):
        x = .78 + 2.17*j; ax = S.place(fig,x,3.19,1.89,1.36)
        ax.scatter(d["y_true"],d["y_tabpfn"],s=12,color=colour,edgecolors="white",linewidths=.25)
        ax.set_ylim(*limits); ax.set_xlabel("SEA-AD cognition")
        if j==0:ax.set_ylabel("ROSMAP prediction")
        else:ax.set_yticklabels([])
        fig.text((x+.94)/S.WIDTH,1-3.02/8.45,name,ha="center",fontsize=8,color=colour)
        S.grid(ax); axes.append(ax)
    joint=S.place(fig,.78,5.71,1.89,1.65)
    ecdf=S.place(fig,3.23,5.71,1.64,1.65)
    summary=S.place(fig,5.70,5.71,1.13,1.65)
    E.draw_donor_support(joint,ecdf,summary,B.track)
    key(fig,.82,7.88,6.03,[E.handle("TabPFN",S.C["tabpfn"]),E.handle("ResDec-MHE",S.C["model"]),
        E.handle("Shuffled base",S.C["field"]),E.handle("Identity line",S.C["field"],line=True,linestyle="--")],2)
    for letter,x,top,label in [("A",.16,.34,"Nested cognitive prediction"),("B",4.5,.34,"PsychAD targets"),
                              ("C",.16,2.82,"Matched SEA-AD donors; n=77"),
                              ("D",.16,5.28,"Cross-cohort score relationship and rank agreement")]:section(fig,letter,x,top,label)
    finish(fig,1,"Supplementary Figure 1 | Predictive foundation and transport. A) Five matched "
        "nested raw-cognition validation folds, TabPFN and ResDec-MHE; connectors identify folds and "
        "horizontal marks their means. B) PsychAD transport in 762 donors, cognition to negated CDR and "
        "pathology-adjusted cognition to negated CDR residual. Points are recorded rank estimates. "
        "C) Three predictions on the same 77 SEA-AD donors, with common axes and "
        "targets: tabular base, full predictor and context-label-shuffled base. D) The same donors' "
        "joint base/full scores, empirical cumulative distributions of raw prediction-minus-outcome "
        "differences and stored Spearman donor-bootstrap 95% intervals. Predictions retain ROSMAP "
        "cognition units; SEA-AD supplies its separately standardized cognitive outcome. The joint "
        "identity line compares two predictions. Local keys name models and comparators. CDR, "
        "clinical dementia rating. These predictive summaries establish the instruments used for "
        "the main cell-population analyses.",
        {"A":"nested paired folds","B":"PsychAD target transport","C":"SEA77donor facets","D":"joint scores/differences/rank intervals"},
        ["docs/manuscript/derived_numbers.json","outputs/canonical/psychad_transport.json",
         *E.DISPLAY_DATA["seaad_donor_predictions"]["sources"]],family="predictive_validation")


def quality_support():
    fig=plt.figure(figsize=(S.WIDTH,5.65))
    ternary=S.place(fig,.68,1.31,3.12,3.40); profile=S.place(fig,5.43,1.31,1.40,3.40)
    E.draw_native(ternary,profile)
    for text in list(profile.get_yticklabels())+list(ternary.texts):
        text.set_color(S.C["ink"])
    for ax in (ternary,profile):
        for text in ax.texts:
            text.set_fontsize(max(8,text.get_fontsize()))
    key(fig,.82,.72,6.05,[E.handle(label,S.C[cls],band=True) for cls,label in
        [("lead","SST/NPY/NOS1"),("neuron","Other neurons"),("glia","Glia"),("other","Other populations")]],4)
    key(fig,.82,5.07,6.05,[E.handle("DLPFC resource",S.C["ink"],"o",open_marker=True),
        E.handle("Multiregion resource",S.C["ink"],"s"),E.handle("Same assigned population",S.C["field"],line=True)],3)
    section(fig,"A",.16,.31,"")
    finish(fig,2,"Supplementary Figure 2 | Native annotations across brain-input resources. A) Existing nuclear-class "
        "shares for sixteen assigned populations in each of two RNA-input components, aggregated "
        "into neuronal, glial/immune and vascular groups. Points are population-by-source components; "
        "circles identify DLPFC and squares multiregion, with connectors pairing the same assigned "
        "population. All nuclei in each resource enter the shares. Vertices and local colours "
        "identify groups and population classes. IT, intratelencephalic; NP, near-projecting; CT, "
        "corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence.",
        {"A":"native population-by-source mixtures and paired neuronal shares"},
        ["outputs/canonical/interpretability/native_class_crosswalk.json"],family="source_quality")


def attribution_support():
    """Preserved IG/recovery arrays with their actual target and ordering units."""
    fig=plt.figure(figsize=(S.WIDTH,8.7))
    a=S.place(fig,.79,.68,2.53,1.50);B.OLD[3].panel_e(a)
    a.set_xticklabels(["Zero\nreference","Donor mean + √\nRaw-cognition arm"],fontsize=8.5)
    a.set_xlabel("IG construction",fontsize=9)
    a.set_ylabel("IG–expression Spearman",fontsize=9)
    for t in a.texts:
        if t.get_text().startswith("n ="):t.set_text("3 targets")
        t.set_fontsize(8)
    b=S.place(fig,4.64,.68,2.23,1.50);B.OLD[2].panel_d(b)
    b.set_xlabel("Mean gene–latent Spearman",fontsize=8.5)
    b.text(.5,-.36,"Nonzero donor support",transform=b.transAxes,ha="center",va="top",fontsize=8)
    b.set_ylabel("Standardized\nrecovery contrast",fontsize=8.5)
    for t in b.texts:
        if "nuclei per donor" in t.get_text():t.set_text("Focal mapped group" if "SST" in t.get_text() else "Astrocyte")
        t.set_fontsize(8)
    key(fig,.83,2.92,6.05,[E.handle("Zero reference",S.C["model"]),E.handle("Donor mean + √rescale",S.C["alt"]),
        E.handle("Three-target mean",S.C["model"],line=True),E.handle("Focal mapped group",S.C["lead"],"D"),
        E.handle("Astrocyte",S.C["glia"],"s")],3)
    source="outputs/canonical/manuscript_figures/display_data/empirical_display_contracts.json"
    d=read(source)["regional_ig_contributions"]
    from fig4_alt_c import draw_matrix
    heat=S.place(fig,2.03,4.08,3.10,3.40);mean=S.place(fig,5.93,4.08,.88,3.40)
    cb=S.place(fig,5.31,4.08,.09,3.40)
    values=np.array(d["values"])
    cells={c:{r:float(values[i,j]) for j,r in enumerate(d["regions"])} for i,c in enumerate(d["rows"])}
    original="outputs/audit_ig_baseline/transport_per_celltype_contribution_donor_mean.json"
    stored={r["cell_type"]:r for r in read(original)["per_cell_type"]}
    assert np.allclose(values.mean(axis=1),[stored[c]["mean_contribution"] for c in d["rows"]],atol=1e-9,rtol=0)
    draw_matrix(heat,mean,cb,cells,d["regions"],stored)
    heat.set_yticks(heat.get_yticks(), ["Focal mapped group" if t.get_text() in
                     {"SST/NPY/NOS1", "SST/NPY/NOS1 population", "SST/NPY"}
                     else t.get_text() for t in heat.get_yticklabels()])
    for t in heat.get_yticklabels():
        t.set_color(S.C["ink"])
    for t in heat.texts:t.set_fontsize(8)
    heat.set_xlabel("SEA-AD region",fontsize=9)
    mean.set_xlabel("Mean order\ncontribution",fontsize=8.5)
    class_handles = E.class_handles()
    for handle in class_handles:
        if handle.get_label() in {"SST/NPY/NOS1", "SST/NPY/NOS1 population", "SST/NPY"}:
            handle.set_label("Focal mapped group")
    key(fig,.8,8.13,6.12,class_handles,4)
    section(fig,"A",.16,.34,"")
    section(fig,"B",4.26,.34,"")
    section(fig,"C",.16,3.70,"")
    zero_source="outputs/canonical/interpretability/track2_direction_recovery.json"
    donor_source="outputs/audit_ig_baseline/gene_lists_by_baseline.json"
    planting_source="outputs/canonical/interpretability/plant_signal_readout.json"
    remember("attribution_support_display",[source,original,zero_source,donor_source,planting_source],
        ["regional_ig_contributions","per_cell_type","expression_confound.spearman_meanabs_vs_meanexpr","donor_mean_sqrt.measured_coupling"],
        {"regional_rows":d["rows"],"regions":d["regions"],"regional_values":values.tolist(),
         "regional_means":[stored[c]["mean_contribution"] for c in d["rows"]],
         "normalization_C":"Unrescaled donor-mean IG","unit_C":"Contribution to population-order Spearman observed-minus-gene-axis-control margin",
         "A":"Zero reference:three correction targets and descriptive mean; donor mean+sqrt:raw-cognition correction only",
         "B":"Achieved gene-latent Spearman on nonzero donor support after pooled rank reassignment; standardized recovery contrast"},
        "Display values/signs/order unchanged; C population ordering, not gene agreement; A changes target/reference/rescaling together")
    finish(fig,3,SUPP_CAPTIONS[3],SUPP_PANELS[3],
        [source,original,zero_source,donor_source,planting_source],family="attribution_reference")


def gene_support():
    fig=plt.figure(figsize=(S.WIDTH,6.7))
    heat=S.place(fig,2.83,.80,2.57,4.45);q=S.place(fig,5.69,.80,.55,4.45);cb=S.place(fig,6.43,.80,.10,4.45)
    E.draw_gene_evidence(heat,q,cb,B.track)
    key(fig,.82,6.08,6.04,[E.handle("Consensus threshold met",S.C["ink"]),
        E.handle("Other consensus pair",S.C["ink"],open_marker=True)],2)
    section(fig,"A",.16,.34,"")
    finish(fig,4,"Supplementary Figure 4 | Gene-level evidence across the four association "
        "procedures. Sixteen gene–population pairs: the two lowest stored robust-rank-aggregation "
        "p-values within each of seven supported populations, with gene-name tie breaking, plus "
        "two sparse-population comparator pairs. Shade shows minus log10 stored p for partial "
        "association, mediation, product-term interaction and inter-quantile regression on one "
        "sequential scale. The separate consensus column shows Storey q; filled symbols are below "
        "0.10 and hollow symbols otherwise. Tests use 516 modelling donors. Gene symbols name "
        "expression features; the displayed measures concern statistical support. Full "
        "148,335 gene–population results and prefill method-coverage fields are in Table S9; the "
        "historical producer used p=0.5 for unavailable method entries before serialization. "
        "IT, intratelencephalic; NP, near-projecting; CT, corticothalamic; CGE/MGE, caudal/medial "
        "ganglionic eminence.",{"A":"16 selected pairs, four raw method p and separateRRAq"},
        [E.GENE_SOURCE],family="gene_methods")


def timing_support():
    fig=plt.figure(figsize=(S.WIDTH,5.2));d=read("outputs/canonical/brain_signal_in_time.json")
    a=S.place(fig,.8,.68,6.05,1.35)
    for field,colour,ls in [("r_prediction_vs_composite_at_this_lag",S.C["model"],"-"),
                            ("cognition_autocorrelation_death_vs_this_lag",S.C["field"],"--")]:
        a.plot(range(8),[r[field] for r in d["bins"]],ls+"o",color=colour,ms=4)
    a.set_xticks(range(8),B.lag_labels(d["bins"]));a.set_xlabel("Lag bin, years / scored n");a.set_ylabel("Correlation");S.grid(a,"y")
    key(fig,.84,2.56,6,[line_handle("ResDec-MHE",S.C["model"],"o"),
                      line_handle("Cognition autocorrelation",S.C["field"],"o","--")],2)
    s=read("outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json")["by_tercile_for_reading_only"]
    b=S.place(fig,.8,3.26,6.05,1.24);rs=list(s.values())
    b.plot([r["median_interval_y"] for r in rs],[r["r"] for r in rs],"-o",color=S.C["assay"],ms=4)
    b.set_xlabel("Draw-to-death interval, years");b.set_ylabel("Serum residual correlation");S.grid(b)
    section(fig,"A",.16,.34,"")
    section(fig,"B",.16,2.94,"")
    finish(fig,5,"Supplementary Figure 5 | Timing references for cognitive level. A) "
        "ResDec-MHE raw correlation with earlier cognition and cognition's autocorrelation with "
        "the death composite. Lag bins use categorical spacing; counts identify scored donors "
        "per bin. These are aggregate visit-window comparisons. B) Serum prediction of "
        "pathology-adjusted cognitive level across thirds of the recorded draw-to-death interval, "
        "147 donors per third among 441 with resolved timing. Points occur at each third's actual "
        "median interval. They describe the continuous interaction analysis, with no new interval "
        "estimated for the terciles. Connecting lines show ordered groups, not individual "
        "cognitive trajectories. The source retains age/pathology and capped-window sensitivities.",
        {"A":"raw earlier-cognition/autocorrelation","B":"441donor draw-time thirds"},
        ["outputs/canonical/brain_signal_in_time.json","outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json"],
        family="timing_controls")


def slope_support():
    d=read("outputs/canonical/decline_arm_two_seed_score.json");fig=plt.figure(figsize=(S.WIDTH,6.9))
    a=S.place(fig,.78,.67,2.67,1.70)
    for j,seed in enumerate([42,21]):
        r=d["per_seed"][str(seed)];a.plot([j]*5,r["per_fold_r2"],RUN_MARKERS[j],color=RUN_COLOURS[j],ms=4)
        a.plot([j-.16,j+.16],[r["mean_r2"]]*2,color=S.C["ink"],lw=1.7)
    for x,y in zip(d["per_seed"]["42"]["per_fold_r2"],d["per_seed"]["21"]["per_fold_r2"]):a.plot([0,1],[x,y],color=S.C["field"],lw=.6,zorder=0)
    a.set_xticks([0,1],["Run A","Run B"]);a.set_ylabel("Historical-slope target $R^2$");S.grid(a)
    serum=read("outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json")
    others=read("outputs/canonical/modalities_snapshot/all_arms_vs_decline.json")
    b=S.place(fig,5.04,.67,1.8,1.70)
    B.forest(b,[("Serum; n=86",serum["pred_vs_slope_r"],None,S.C["assay"],"D"),
        ("Plasma; n=423",others["plasma"]["r"],None,S.C["assay"],"o"),
        ("Lipidome; n=66",others["lipidome"]["r"],None,S.C["assay"],"s")],"Endpoint-excluded slope r",(-.1,.4))
    key(fig,.8,2.93,6.08,[E.handle("Run A",RUN_COLOURS[0],RUN_MARKERS[0]),E.handle("Run B",RUN_COLOURS[1],RUN_MARKERS[1]),
        E.handle("Paired fold",S.C["field"],line=True),E.handle("Stored run mean",S.C["ink"],line=True)],2)
    c=S.place(fig,2.1,4.08,4.76,1.54)
    co=read("outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json")
    B.forest(c,[("Serum signature",co["hr"]["sig"]["hr"],co["hr"]["sig"]["ci95"],S.C["assay"],"D"),
        ("Cognition at draw",co["hr"]["cogn_draw"]["hr"],co["hr"]["cogn_draw"]["ci95"],S.C["field"],"s")],
        "Dementia-conversion hazard ratio",(.2,1.4),zero=1)
    key(fig,.84,6.24,6,[E.handle("Serum signature",S.C["assay"],"D"),E.handle("Cognition at draw",S.C["field"],"s"),
        E.handle("Stored Wald interval",S.C["ink"],line=True)],3)
    section(fig,"A",.16,.33,"")
    section(fig,"B",4.21,.33,"")
    section(fig,"C",.16,3.72,"")
    finish(fig,6,"Supplementary Figure 6 | Rate targets and post-draw outcomes. A) "
        "Pathology-adjusted historical-slope prediction in 468 donors with at least three dated "
        "visits, five frozen folds and two technical initializations. Points are folds, connectors "
        "pair them, and black ticks show stored run means. Checkpoints are selected on the scored "
        "fold. B) Level-trained assay scores versus endpoint-excluded draw-onward slopes: serum "
        "86, plasma 423 and lipidome 66 held-out donors. Points are stored unadjusted Pearson "
        "estimates. C) Dementia conversion from a cognitively normal serum-draw baseline, 213 "
        "donors and 45 events. The serum level-target signature fits 253 donors, with 124 "
        "cross-fitted overlaps and 89 outside that fitting set. Signature and cognition-at-draw "
        "hazard ratios come from the same Cox model adjusted for age, sex and education; bars "
        "are stored 95% Wald intervals per SD. Dated windows, targets and rosters differ among "
        "A–C. Local symbols identify runs, assays and clinical comparators.",
        {"A":"selected-epoch direct historical rate","B":"three endpoint-excluded assay arms","C":"serum Cox conversion"},
        ["outputs/canonical/decline_arm_two_seed_score.json","outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json",
         "outputs/canonical/modalities_snapshot/all_arms_vs_decline.json","outputs/canonical/cogn_residual/prognostic_resilience_signature_cox.json"],
        family="rate_windows")


def clinical_support():
    fig=plt.figure(figsize=(S.WIDTH,8.5))
    a=S.place(fig,2.23,.70,4.60,1.52);B.matched_auc(a)
    key(fig,.83,2.82,6.03,[E.handle("Nested tissue cognition",S.C["model"],"D"),
        E.handle("Matched serum",S.C["assay"],"o"),E.handle("Wider serum",S.C["assay"],"s")],3)
    b=S.place(fig,.84,3.61,5.99,1.53);B.cognitive_benchmark(b)
    key(fig,.84,5.60,6,[E.handle("Earlier cognitive composite",S.C["field"],"s"),
        E.handle("Tissue level predictor",S.C["model"],"D"),E.handle("Matched fold",S.C["field"],line=True)],3)
    section(fig,"A",.16,.35,"")
    section(fig,"B",.16,3.23,"")
    c=S.place(fig,.84,6.32,5.99,1.31)
    two=read("outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json")
    ms=["cognition_alone","panel_alone","naive_concat","two_stage"]
    for arm,marker,ls in [("serum_metabolome","o","-"),("srm_brain_panel","s","--")]:
        c.plot(range(4),[two[arm]["arms"][m]["r"] for m in ms],color=S.C["assay"],marker=marker,ls=ls,ms=4,lw=.85)
    c.set_xticks(range(4),["Cognitive assessment","Panel alone","Concatenation","Two stage"])
    c.set_ylabel("Held-out resilience r");S.grid(c,"y")
    key(fig,.84,8.13,6,[line_handle("Serum; n=186",S.C["assay"],"o"),
        line_handle("Brain SRM; n=333",S.C["assay"],"s","--")],2)
    section(fig,"C",.16,5.98,"")
    finish(fig,7,"Supplementary Figure 7 | Clinical reference comparisons. A) Braak IV–VI "
        "donors, cognitively normal versus dementia. Cached nested tissue raw-cognition scores "
        "and a diagnosis-trained serum logistic classifier are scored on the same 113 donors; "
        "a separate serum classifier uses the wider 209-donor roster. Bars are stored "
        "donor-bootstrap AUC 95% intervals. The tissue score is used without a diagnosis refit. "
        "B) Five paired folds compare the earlier global cognitive composite with a "
        "scoring-fold-selected tissue predictor of pathology-adjusted level. The visit is "
        "closest to three years before death and retained at lag at least one year. Scoring "
        "counts are 52/56/55/53/55, totalling 271. Connectors pair fold estimates; the tissue "
        "arm uses the same donors as the cognitive arm. The target/selection procedure differs "
        "from A's nested raw-cognition score. C) Four stored pathology-adjusted-level prediction "
        "arms. Serum fits 238/scores 186; SRM fits 256/scores 333. The two-stage increases in r "
        "over cognitive assessment are 0.0002 and 0.0111, respectively. Lines join recorded "
        "analysis conditions. Local shapes and colours identify the comparators. SRM, selected "
        "reaction monitoring.",
        {"A":"matched113 plus wider209 diagnosis","B":"five paired earlier-assessment folds","C":"four cognitive/molecular arms"},
        ["outputs/canonical/cogn_residual/clinical_discrimination_model_vs_blood.json",
         "outputs/canonical/cogn_residual/clinical_discrimination_resilient.json",
         "outputs/canonical/cogn_residual/matched_clinical_vs_composite.json",
         "outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json"],family="clinical_reference")


def input_support():
    fig=plt.figure(figsize=(S.WIDTH,7.1));a=S.place(fig,3.54,.67,3.30,5.37)
    B.forest(a,B.integration_rows(True),r"Content/control $\Delta R^2$",(-.11,.25))
    key(fig,.83,6.61,6,[E.handle("Measured input",S.C["assay"]),
        E.handle("Outcome-bearing control",S.C["field"],"D"),E.handle("Stored interval",S.C["ink"],line=True)],3)
    section(fig,"A",.16,.33,"")
    sources=list(B.INPUTS)
    finish(fig,8,"Supplementary Figure 8 | Molecular-input functional comparisons. Blood "
        "and SRM column contrasts use content-shuffled comparators; conditioning uses cached "
        "scoring-fold-selected ResDec-MHE. Platform/full-panel tokens compare matched content "
        "shuffle; alignment compares permuted donor pairings. The synthetic target-containing "
        "positive control tests response of the input channel. All arms score the 516-donor "
        "pool, with 346 blood-covered or 487 SRM-covered donors. Column, conditioning and "
        "synthetic-control bars are stored fold-and-donor bootstrap 95% intervals. The platform-token "
        "95% interval uses four technical-run means and its recorded t procedure. Alignment and "
        "full-panel bars are two-stage fold-and-donor cluster-bootstrap 95% intervals. Row labels identify the "
        "actual comparator. These comparisons support interpretation of the model-input routes "
        "shown in the main framework; they do not assign a joint cell-population/platform "
        "biological effect.",{"A":"complete relevant content/cached/pairing/synthetic controls"},
        [p for p in sources if any(x in p for x in ["fused_arms","film_vs","am_tokens_attention_vs_gain","am_align_vs","am_panels_vs","seam_plumbing"])],
        family="input_controls")


def attention_support():
    cells,queries,_platforms,_pvals,_real,_gains,paths=attention_arrays()
    matrix=(queries.mean(axis=3)[...,0]-queries.mean(axis=3)[...,1]).reshape(31,8)
    fig=plt.figure(figsize=(S.WIDTH,7.6))
    a=S.place(fig,2.16,.88,4.67,5.55)
    bound=float(np.max(np.abs(matrix)))
    im=a.imshow(matrix,aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound))
    a.set_yticks(range(31),[S.short(c) for c in cells]);a.set_xticks(range(8),TOKEN_RUN_NAMES*2)
    a.axvline(3.5,color="white",lw=2);a.tick_params(axis="both",length=0);S.heatmap_frame(a)
    for i in range(31):
        for j in range(8):
            v=matrix[i,j];a.text(j,i,"+" if v>0 else "−" if v<0 else "0",ha="center",va="center",fontsize=8,
                               color="white" if abs(v)>.07 else S.C["ink"])
    fig.text(3.30/S.WIDTH,1-.64/7.6,"Gene/graph branch",ha="center",fontsize=8)
    fig.text(5.62/S.WIDTH,1-.64/7.6,"Nucleus branch",ha="center",fontsize=8)
    cb=S.place(fig,2.17,6.94,4.65,.10);fig.colorbar(im,cax=cb,orientation="horizontal").set_label("Real–control attention")
    section(fig,"A",.16,.33,"")
    finish(fig,9,"Supplementary Figure 9 | Complete blood-allocation query summaries. "
        "Thirty-one learned population query positions, two model operations and four technical "
        "runs. Each cell shows the mean of five recorded fold summaries within one run, real "
        "minus its matched content-shuffled control. The gene/graph branch queries nucleus/blood "
        "keys; the nucleus branch queries gene-graph/blood keys. Runs A/B/C/E identify seeds "
        "42/21/67/2000, retaining the portfolio dictionary. Shade shows the signed difference; "
        "glyphs show its direction. Each fold summary averages blood-covered donors, numbering "
        "69/67/65/68/77 among validation folds of 104/103/103/103/103. No condition on the "
        "physical presence of each query population is applied. The saved sidecar retains all "
        "individual real/control fold summaries. These are population-query marginals, "
        "and do not supply a joint population-by-platform tensor. IT, intratelencephalic; NP, "
        "near-projecting; CT, corticothalamic; OPC, oligodendrocyte precursor; CGE/MGE, "
        "caudal/medial ganglionic eminence.",{"A":"31x8 exact fold-mean routing contrasts"},paths,
        family="attention_variation")


def myeloid_support():
    src="outputs/canonical/modalities_snapshot/peripheral_vs_central_myeloid.json";d=read(src)["arm_a_donor_identity"]
    stages=list(d["stages"].values());all_d=d["all_141_donors_with_batch_conditioned_on"]
    fig=plt.figure(figsize=(S.WIDTH,5.7))
    a=S.place(fig,2.38,.70,1.50,2.97);b=S.place(fig,5.19,.70,1.64,2.97)
    labels=["Raw; n=136","Sex/age; n=136","Plus counts; n=136","Plus batch; n=141"]
    for i,r in enumerate(stages+[all_d]):
        obs=r["observed"]["gap"];mu=r["null"]["gap_null_mean"];sd=r["null"]["gap_null_sd"]
        a.plot([mu-sd,mu+sd],[3-i]*2,color=S.C["null"],lw=5,zorder=0)
        a.plot(mu,3-i,"|",color=S.C["field"],ms=8);a.plot(obs,3-i,"D",color=S.C["assay"],ms=4)
        ref=r["brain_to_brain_reference"]["observed"]["gap"] if i<3 else r["brain_to_brain_reference_gap"]
        b.plot(ref,3-i,"s",color=S.C["glia"],ms=4)
    a.set_yticks(range(4),labels[::-1]);b.set_yticks(range(4),[])
    for ax in [a,b]:ax.set_ylim(-.6,3.6);ax.axvline(0,color=S.C["field"],lw=.7);S.grid(ax,"x")
    a.set_xlabel("Monocyte–microglia gap");b.set_xlabel("Within-brain reference gap")
    key(fig,.84,4.31,6.02,[E.handle("Observed RNA gap",S.C["assay"],"D"),E.handle("Null mean",S.C["field"],"|"),
        E.handle("Null mean ± SD",S.C["null"],band=True),E.handle("Oligodendrocyte–microglia",S.C["glia"],"s")],2)
    section(fig,"A",.16,.34,"")
    section(fig,"B",4.38,.34,"")
    finish(fig,10,"Supplementary Figure 10 | Controls on same-donor RNA correspondence. "
        "A) Own-donor minus other-donor cross-gene correlation between monocytes and microglia "
        "after raw, sex/age and additional nucleus/read-count adjustments in 136 paired donors. "
        "The fourth row includes all 141 donors, with batch also adjusted and its gene filter "
        "recomputed. Diamonds are observed gaps; ticks and bands show the saved donor-permutation "
        "mean and plus/minus one SD, not confidence intervals. Each uses 1,000 permutations and "
        "has add-one p rounded to 0.001. B) Corresponding oligodendrocyte–microglia gaps within "
        "the same cached pooled brain expression inputs. The axes retain their different numerical scales. "
        "This reference shares brain-input depth/composition and measures a different "
        "relationship from two tissues sampled at different times. Independent units are donors; "
        "genes and pairwise matrix entries are features and dependent comparisons.",
        {"A":"three136 stages plus141 sensitivity","B":"paired cached brain-input reference"},[src],family="myeloid_sensitivity")


def supporting_functions():
    """Current paper selection; omitted render functions remain archived in source."""
    return {4: gene_support, 2: quality_support, 3: attribution_support,
            10: myeloid_support, 8: input_support, 7: clinical_support}


def refresh_current_sources(output_dir):
    """Refresh the known current-at-write catalogue while retaining render-time identities."""
    path=Path(output_dir)/"biological_story_candidate_contract.json"
    data=json.loads(path.read_text())
    data["supplementary"]=[r for r in data["supplementary"] if r["number"] in supporting_functions()]
    # Captions and panel jobs are literal source contracts for the saved marks.
    tree=ast.parse(Path(__file__).read_text())
    display_path=Path(output_dir)/"biological_story_display_data.json"
    display=json.loads(display_path.read_text())
    for node in ast.walk(tree):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="remember"
                and isinstance(node.args[0],ast.Constant) and isinstance(node.args[-1],ast.Constant)
                and node.args[0].value in display):
            display[node.args[0].value]["scope"]=node.args[-1].value
    for supplementary,records in [(False,data["main"]),(True,data["supplementary"])]:
        for record in records:
            number=record["number"]
            record["caption"]=(SUPP_CAPTIONS if supplementary else MAIN_CAPTIONS)[number]
            record["panels"]=(SUPP_PANELS if supplementary else MAIN_PANELS)[number]
            if supplementary:record["display_number"]=supplementary_number(number)
    for item in data["main"]+data["supplementary"]:
        png=S.ROOT/item["path"]
        if hashlib.sha256(png.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"Candidate plate changed: {png}")
    data["source_sha256"]={name:hashlib.sha256((S.ROOT/name).read_bytes()).hexdigest()
                           for name in data["source_sha256"]}
    data["panel_dispositions"]=PANEL_DISPOSITIONS
    display_path.write_text(json.dumps(display,indent=2,ensure_ascii=False)+"\n")
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    return data


def render(builder, output_dir, mains=None, supplement=True, supplements=None):
    """Current biological sequence; retain the previous renderer as history."""
    from framework_portfolio import render as render_current

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "supplementary").mkdir(exist_ok=True)
    requested = list(supporting_functions()) if supplements is None else list(supplements)
    if any(n not in supporting_functions() for n in requested):
        raise ValueError("Requested scientific family is excluded from the six-figure Supplement")
    return render_current(builder, destination, list(range(2, 7)) if mains is None else list(mains),
                          requested if supplement else [])


def _previous_render(builder, output_dir, mains=None, supplement=True, supplements=None):
    global B
    B = builder
    DISPLAY.clear(); CONTRACTS.clear(); SUPP_CONTRACTS.clear()
    S.OUT = Path(output_dir).resolve(); S.OUT.mkdir(parents=True, exist_ok=True)
    contract_path=S.OUT / "biological_story_candidate_contract.json"
    previous=json.loads(contract_path.read_text()) if contract_path.exists() else {}
    for row in previous.get("main",[]): CONTRACTS[row["number"]]=row
    for row in previous.get("supplementary",[]):
        if row["number"] in supporting_functions():SUPP_CONTRACTS[row["number"]]=row
    prior_display=S.OUT / "biological_story_display_data.json"
    if prior_display.exists(): DISPLAY.update(json.loads(prior_display.read_text()))
    (S.OUT / "supplementary").mkdir(exist_ok=True)
    B.start()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8})
    B.track(Path(__file__))
    B.track(Path(__file__).with_name("publication_contract.json"))
    functions = {2: population_information, 3: molecular_identity, 4: brain_blood_molecules,
                 5: blood_models, 6: cognitive_time}
    for n in (list(functions) if mains is None else mains): functions[n]()
    if supplement:
        supporting=supporting_functions()
        requested=list(supporting) if supplements is None else list(supplements)
        if any(n not in supporting for n in requested):
            raise ValueError("Requested scientific family is excluded from the six-figure Supplement")
        for n in requested:supporting[n]()
    supplementary = [SUPP_CONTRACTS[n] for n in sorted(SUPP_CONTRACTS)]
    assert len(supplementary)<=6
    E.save_display_data(S.OUT)
    p = S.OUT / "biological_story_display_data.json"
    p.write_text(json.dumps(DISPLAY, indent=2, ensure_ascii=False) + "\n")
    for row in supplementary:
        path = S.ROOT / row["path"]
        assert path.exists(), path
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    from PIL import Image
    for row in list(CONTRACTS.values()) + supplementary:
        with Image.open(S.ROOT / row["path"]) as im: row["pixels"] = list(im.size)
    result = {"status": "CANDIDATE; independent source/visual review required",
        "main": [CONTRACTS[n] for n in sorted(CONTRACTS)], "supplementary": sorted(supplementary,key=lambda r:r['number']),
        "figure1": "Owned by the framework builder; not rendered here",
        "source_sha256": {path:hashlib.sha256((S.ROOT/path).read_bytes()).hexdigest()
                          for path in sorted(set(previous.get("source_sha256",{}))|set(B.INPUTS))},
        "render_provenance": {**previous.get("render_provenance",{}),**B.RENDERS},
        "run_palette": {"colours":RUN_COLOURS,"shapes":RUN_MARKERS,"tissue_seeds":E.SEED_NAMES,
                        "blood_token_seeds":TOKEN_SEEDS},
        "display_data": str(p.relative_to(S.ROOT)),
        "panel_dispositions": PANEL_DISPOSITIONS,
        "new_numeric_contexts": {"myeloid": {"n":136,"gene_sets":[1633,1714],"gap":[.0209,.0195],
                                    "n_permutations":1000,"p":.001,"n_populations":31},
                                 "serum_brain_protein": {"n_train":250,"n_scoring":195,"tested":67,"supported":10}},
    }
    contract_path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result
