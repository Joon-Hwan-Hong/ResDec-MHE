"""Collect meta-review values that live in CSV or list positions into one JSON for the number ledger.

Each value is recomputed here from its primary artifact; the output records every source path and
sha256. The ledger then binds prose numbers to keys of this file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
from meta_review_rna_identity_exclusions import GTF, read_gtf_genes  # noqa: E402
MR = ROOT / "outputs/canonical/meta_review_20261008"
OUT = MR / "manuscript_number_extract.json"
DISPLAYED = {"SHISA6/MGE": ("SHISA6", "MGE interneuron"), "GRM8/CGE": ("GRM8", "CGE interneuron"),
             "HES4/CT6b": ("HES4", "Deep-layer corticothalamic and 6b")}


def main() -> None:
    src, val = {}, {}
    pairs = MR / "gene_covariates/pairs21_original_vs_adjusted.csv"
    rows = list(csv.DictReader(pairs.open()))
    src["pairs21"] = pairs
    for label, (g, c) in DISPLAYED.items():
        r = next(r for r in rows if r["gene"] == g and r["cell_type"] == c)
        for col in r:
            if col.startswith("interaction_term_de__est__"):
                val[f"{label}.interaction_{col.rsplit('__', 1)[1]}"] = float(r[col])
    hes4 = [r for r in rows if r["gene"] == "HES4"]
    val["HES4.score_orig_min"] = min(float(r["gcm_independence__score__orig"]) for r in hes4)
    val["HES4.score_orig_max"] = max(float(r["gcm_independence__score__orig"]) for r in hes4)
    val["HES4.score_adj_min"] = min(float(r["gcm_independence__score__adj"]) for r in hes4)
    val["HES4.score_adj_max"] = max(float(r["gcm_independence__score__adj"]) for r in hes4)
    s3 = ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S3_complete_gene_consensus.csv"
    src["S3"] = s3
    for r in csv.DictReader(s3.open()):
        for label, (g, c) in DISPLAYED.items():
            if r["gene"] == g and r["cell_type"] == c:
                val[f"{label}.consensus_q_orig"] = float(r["rra_q_storey"])
    contrib = ROOT / "outputs/canonical/manuscript_figures/six_figure_display/rna_timing/rna_all_transcript_contributions.json"
    src["rna_contributions"] = contrib
    d = json.loads(contrib.read_text())
    genes = read_gtf_genes()
    chroms = genes.groupby("gene_name")["chrom"].agg(set)
    ylinked = {name for name, where in chroms.items() if where == {"chrY"}}  # pseudoautosomal names also sit on chrX
    src["gtf"] = GTF
    hla = [r for r in d["rows"] if r["gene"].startswith("HLA-")]
    yl = [r for r in d["rows"] if r["gene"] in ylinked]
    val["rna.n_hla_genes"] = len(hla)
    val["rna.ylinked_genes_in_set"] = sorted(r["gene"] for r in yl)
    val["rna.hla_ylinked_share_percent"] = 100 * sum(r["contribution"] for r in hla + yl) / d["sum"]
    cov = ROOT / "outputs/canonical/coverage_selection_by_platform.json"
    src["coverage"] = cov
    for row in json.loads(cov.read_text())["per_platform"]:
        if "soma" in row["platform"].lower() or "plasma" in row["platform"].lower():
            val["plasma.cognition_gap_sd_abs"] = abs(row["gap_in_sd_of_cohort"])
    for name in ("quantile_diagnosis", "quantile_diagnosis_sparse"):
        f = MR / f"gene_covariates/{name}/bootstrap_30_pairs.csv"
        src[name] = f
        by = {}
        for r in csv.DictReader(f.open()):
            by.setdefault(r["config"], []).append(float(r["se_ratio_analytic_over_boot"]))
        for cfg, xs in by.items():
            val[f"{name}.median_se_ratio_{cfg}"] = statistics.median(xs)
    for tag in ("original", "adjusted"):
        f = MR / f"consensus_enrichment_{tag}.json"
        src[f"enrichment_{tag}"] = f
        e = json.loads(f.read_text())["populations"]
        for pop, entry in e.items():
            for lab in ("all", "positive_partial_association", "negative_partial_association"):
                terms = entry.get(lab, {}).get("terms_q_lt_0p10", [])
                if terms:
                    val[f"enrichment_{tag}.{pop}.{lab}.min_q"] = min(t["q_bh"] for t in terms)
        versions = {re.search(r"v(\d+\.\d+)\.Hs", path).group(1)
                    for path in json.loads(f.read_text())["provenance"]["libraries"].values()}
        if len(versions) != 1:
            raise ValueError(f"Enrichment libraries mix MSigDB releases: {versions}")
        val[f"enrichment_{tag}.msigdb_release"] = versions.pop()
    rna_identity = MR / "rna_identity/rna_identity_exclusions.json"
    src["rna_identity"] = rna_identity
    text = json.loads(rna_identity.read_text())["exclusion_rules"]["mhc_xy"]
    lo, hi = (int(x.replace(",", "")) for x in re.search(r"chr6 overlapping ([\d,]+)-([\d,]+)", text).groups())
    val["rna.mhc_start_mb"], val["rna.mhc_end_mb"] = lo / 1e6, hi / 1e6
    planting = ROOT / "outputs/canonical/interpretability/plant_signal_readout.json"
    src["planting"] = planting
    strengths = sorted({float(m) for m in re.findall(r"__a(\d\.\d+)", " ".join(json.loads(planting.read_text())["per_arm"]))})
    for i, value in enumerate(strengths):
        val[f"planting.requested_correlation_{i}"] = value
    manifest = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
    src["monocyte_manifest"] = manifest
    analysed = {r["batch"] for r in csv.DictReader(manifest.open()) if r["analysis_role"].startswith("primary_")}
    if len(analysed) != 1:
        raise ValueError(f"Monocyte analysis rows span batches {analysed}")
    val["monocyte.analysis_batch_read_length_bp"] = int(re.search(r"_(\d+)bp$", analysed.pop()).group(1))
    rarity = ROOT / ".scratchpad/figure1_refinement_20261007/rarity_reader_audit.json"
    src["rarity"] = rarity
    audit = json.loads(rarity.read_text())
    carriers = sum(v["n_carriers"] for v in audit["deployed_donor_strata"].values())
    val["sst_group.carrying_donors_below_50"] = carriers - audit["nuclei_branch_scope"]["eligible_donors"]
    others = [float(r["rra_q_storey"]) for r in csv.DictReader(s3.open()) if r["gene"] == "HES4" and r["cell_type"] in
              ("Deep-layer intratelencephalic", "Upper-layer intratelencephalic", "MGE interneuron", "LAMP5-LHX6 and Chandelier")]
    if len(others) != 4 or len({round(q, 4) for q in others}) != 1:
        raise ValueError(f"HES4 consensus q in the other four populations differ: {others}")
    val["HES4.consensus_q_other_four"] = others[0]
    reference = MR / "reference_readouts/reference_readouts.json"
    src["reference_readouts"] = reference
    ref = json.loads(reference.read_text())
    braak = [r["staging"]["braak"]["spearman_negated_vs_outcome"] for r in ref["seaad_staging"]["regions"].values()]
    val["seaad.braak_min"], val["seaad.braak_max"] = min(braak), max(braak)
    val["earlier.gpath_partial_max"] = max(b["predictors"]["negative_gpath"]["partial_r_holding_death_composite"]
                                           for b in ref["earlier_cognition"]["bins"])
    loco = ROOT / "outputs/canonical/interpretability/loco_ordering_by_cohort_component.json"
    derived = ROOT / "docs/manuscript/derived_numbers.json"
    src["loco_ordering"], src["derived_numbers"] = loco, derived
    seeds = json.loads(loco.read_text())["strata"]["all_donors"]["canonical_composite_r2"]
    efficacy = json.loads(derived.read_text())["efficacy"]
    base = efficacy["tabular_base_fold_mean"]["value"]
    val["encoder.scored_fold_five_seed_mean"] = statistics.mean(s["mean"] for s in seeds.values())
    val["encoder.gain_scored_fold_five_seed"] = val["encoder.scored_fold_five_seed_mean"] - base
    val["encoder.gain_nested"] = efficacy["nested_fold_mean"]["value"] - base
    OUT.write_text(json.dumps({"values": val, "sources": {k: {"path": str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p),
                               "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for k, p in src.items()},
                               "script": str(Path(__file__).relative_to(ROOT))}, indent=1))
    for k, v in val.items():
        print(k, round(v, 4) if isinstance(v, float) else v)


if __name__ == "__main__":
    main()
