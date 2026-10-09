"""Apply the reviewed meta-review stage after the reader-relabel stage.

The stage reads one pinned edit/insert bundle, worksheet XML and saved meta-review artifacts.
It adds covariate-adjusted and three-method consensus columns to the complete gene evidence
(worksheet and full-precision CSV companion), appends PsychAD specificity/scale and SEA-AD
pathology-input blocks to the annotation table, appends identity-exclusion, serum-to-brain-protein
conditioning and Fisher-interval blocks to the assay table, and replaces internal codes in label
cells, each anchored on its exact incoming value. Source/path/hash columns keep their identifiers.

Every new value is copied from a saved artifact whose SHA256 the bundle pins; at apply time each
appended number is re-resolved from its artifact by key path and must be equal. Nothing is fitted,
scored or tested here. Every other cell, style, ZIP part and every original gene-evidence column is
retained value-exact; the readback recomputes the expected cells independently of the edit path
and streams the gene worksheet against its incoming copy.

Two documented slots wait for later data: count-matched zeroing arms for the expression-zeroing
table (renderer present, rendered once both arms carry all five seeds) and SEA-AD zero-pathology
readings for the annotation table (no renderer until that artifact's schema exists). Re-composing
the bundle (--write-bundle) and updating its review pin is the step that brings a slot in.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import re
import shutil
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enrich_reader_clinical_tables_20261007 import (  # noqa: E402
    M, NS, cell_value, column, part_sha, resolve_sheets, sha,
)
from enrich_reader_relabel_tables_20261008 import (  # noqa: E402
    apply_cells, cells_of, col_index, merges_of, needed_height, non_data_c14n, print_area,
    serialize, split, widths_of,
)

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO  # scratch-destination root; tests may point it elsewhere
BUNDLE = REPO / "docs/manuscript/meta_review_table_edits_20261008.json"
BUNDLE_SHA256 = "58236323ed6b624a01ca039f1386727e6563024d9c4388ed543b19ee1aa0f287"
PROTECTED_WORKBOOK_SHA256 = "b41f32d525908ed17ac50f579919611d394195e4045a54f87ff6cf239ef19c68"
GENE_CSV = REPO / "docs/manuscript/supplementary_tables/supplementary_table_S3_complete_gene_consensus.csv"
PROTECTED_GENE_CSV_SHA256 = "959fc98906679e9fec4c9f52f4381c632996c54230f0fa80e087aa0b128fb57a"
SCHEMA = "meta-review-table-edits/v1"
MR = "outputs/canonical/meta_review_20261008"
FAMILIES = {"cohort_characteristics": "S1", "expression_zeroing": "S2", "gene_consensus": "S3",
            "annotation_purity": "S4", "assay_rosters": "S5", "alternative_targets": "S6",
            "tissue_benchmarks": "S7", "tissue_accuracy": "S8", "software_seeds": "S9"}
SMALL = ("cohort_characteristics", "expression_zeroing", "annotation_purity", "assay_rosters",
         "alternative_targets", "tissue_benchmarks")
STYLE = {"title": "1", "header": "2", "text": "3", "count": "4", "estimate": "6", "p": "8", "note": "3"}
NOT_DEFINED = "Not defined"
GENE_DATA_START = 13
GENE_ORIGINAL_COLUMNS = 30

# ---------------------------------------------------------------------------------------------
# Gene evidence: thirteen added fields, each copied as its stored string.
# ---------------------------------------------------------------------------------------------
GENE_SOURCES = {
    "adjusted_consensus": f"{MR}/gene_covariates/per_gene_consensus_adjusted.csv",
    "adjusted_gcm": f"{MR}/gene_covariates/adjusted/gcm_independence/per_ct_gene.csv",
    "adjusted_interaction": f"{MR}/gene_covariates/adjusted/interaction_term_de/per_ct_gene.csv",
    "three_original": f"{MR}/gene_covariates/three_method_consensus/three_method_consensus_original.csv",
    "three_adjusted": f"{MR}/gene_covariates/three_method_consensus/three_method_consensus_adjusted.csv",
}
# Read only to bind the stated 515-donor adjusted population and the three-method inputs.
GENE_CHECK_SOURCES = {
    "adjusted_mediation": f"{MR}/gene_covariates/adjusted/formal_mediation/per_ct_gene.csv",
    "adjusted_quantile": f"{MR}/gene_covariates/adjusted/quantile_regression/per_ct_gene.csv",
    "three_summary": f"{MR}/gene_covariates/three_method_consensus/summary.json",
    "covariate_provenance": f"{MR}/gene_covariates/provenance.json",
    "report": f"{MR}/gene_covariates/REPORT.md",
}
GENE_COLUMNS = [
    # (CSV/header code, reader header, source, field, kind)
    ("adjusted__n_methods_used", "Adjusted available methods before filling", "adjusted_consensus", "n_methods_used", "count"),
    ("adjusted__p_gcm_independence", "Adjusted partial association p", "adjusted_consensus", "p_gcm_independence", "p"),
    ("adjusted__p_formal_mediation", "Adjusted mediation p", "adjusted_consensus", "p_formal_mediation", "p"),
    ("adjusted__p_interaction_term_de", "Adjusted product-term interaction p", "adjusted_consensus", "p_interaction_term_de", "p"),
    ("adjusted__p_quantile_regression", "Adjusted inter-quantile regression p", "adjusted_consensus", "p_quantile_regression", "p"),
    ("adjusted__rra_p", "Adjusted robust rank aggregation p", "adjusted_consensus", "rra_p", "p"),
    ("adjusted__rra_q_storey", "Adjusted RRA Storey q", "adjusted_consensus", "rra_q_storey", "q"),
    ("adjusted__gcm_independence__T_stat", "Adjusted partial-association T", "adjusted_gcm", "T_stat", "estimate"),
    ("adjusted__interaction_term_de__beta_interaction", "Adjusted product-term beta", "adjusted_interaction", "beta_interaction", "estimate"),
    ("adjusted__interaction_term_de__beta_interaction_ci_lo_95", "Adjusted product-term beta CI95 low", "adjusted_interaction", "beta_interaction_ci_lo_95", "estimate"),
    ("adjusted__interaction_term_de__beta_interaction_ci_hi_95", "Adjusted product-term beta CI95 high", "adjusted_interaction", "beta_interaction_ci_hi_95", "estimate"),
    ("three_method__rra_q_storey__original", "Three-method RRA Storey q, original", "three_original", "rra3_q_storey", "q"),
    ("three_method__rra_q_storey__adjusted", "Three-method RRA Storey q, adjusted", "three_adjusted", "rra3_q_storey", "q"),
]
GENE_NOTE_A3_OLD = ("Original method p and consensus columns are retained. Added fields give signed original-fit "
                    "estimates, 95% intervals, method-specific Storey q and fitted donor counts.")
GENE_NOTE_A3_NEW = GENE_NOTE_A3_OLD + (" The final thirteen columns give covariate-adjusted refits and a "
                                       "three-method consensus (definitions in the next note).")
GENE_NOTE_ROW11 = (
    "Adjusted columns (adjusted__) refit the four procedures with main-effect covariates for age at death, sex, "
    "education, post-mortem interval, input source (multiregion-only and both-source indicators; DLPFC-only "
    "reference) and log1p of the population's nucleus count, continuous covariates standardized; eligibility "
    "rules, value filling, RRA and Storey q are otherwise unchanged. Batch is not a covariate because it is "
    "undefined for multiregion-only donors. One donor lacks post-mortem interval and is excluded, so every "
    "adjusted fit uses 515 donors. Three-method columns (three_method__) apply the same RRA and Storey q to the "
    "partial-association, mediation and product-term interaction p values, without the inter-quantile channel: "
    "its reference analytic iid-sparsity standard error understates the donor-bootstrap spread of the "
    "inter-quantile difference, most in sparsely sampled populations "
    f"({MR}/gene_covariates/REPORT.md). The original variant uses the unadjusted p values in this table and the "
    "adjusted variant the covariate-adjusted p values.")

FLOOR_PRIMARY_REL = "outputs/canonical/interpretability/moderation_abundance_floor_report.json"
FLOOR_ADJUSTED_REL = f"{MR}/gene_covariates/abundance_floor_report.json"
FLOOR_STATS = ("n_rra_p_below_arm_threshold", "neglog10_rra_p_10th_smallest")
FLOOR_STAT_TEXT = {"n_rra_p_below_arm_threshold": "fixed-threshold count",
                   "neglog10_rra_p_10th_smallest": "tenth-smallest RRA strength"}


def floor_note(artifact_root):
    """Sentence on the covariate-adjusted donor reassignment, read from both reports."""
    primary, adjusted = (load_json(artifact_root / rel) for rel in (FLOOR_PRIMARY_REL, FLOOR_ADJUSTED_REL))
    for report in (primary, adjusted):
        clears = report["floor"]["clears_its_own_floor"]
        if list(clears["statistics_used"]) != list(FLOOR_STATS) or report["floor"]["n_draws"] != 20:
            raise ValueError("Reassignment report no longer uses the two graded statistics over twenty draws")
    identity = adjusted["identity_reproduction"]
    if identity["n_sig_rra_q_exact_matches"] != identity["n_cell_types_compared"]:
        raise ValueError("Adjusted identity draw does not reproduce the adjusted consensus")
    kept = primary["floor"]["clears_its_own_floor"]["cell_types"]
    again = adjusted["floor"]["clears_its_own_floor"]["cell_types"]
    if not set(again) <= set(kept):
        raise ValueError("A population clears only in the adjusted comparison; the reviewed sentence does not cover it")
    floor_p = adjusted["floor"]["empirical_p_floor"]
    lost = []
    for ct in (c for c in kept if c not in again):
        reached, held = [], []
        for stat in FLOOR_STATS:
            p_add_one = adjusted["floor"][stat]["per_cell_type"][ct]["p_add_one"]
            if p_add_one > floor_p:
                reached.append(f"{round(p_add_one * 21) - 1} of 20 draws reached its {FLOOR_STAT_TEXT[stat]} "
                               f"(add-one p {p_add_one:.4f})")
            else:
                held.append(FLOOR_STAT_TEXT[stat])
        lost.append(f"{ct}: " + " and ".join(reached)
                    + (f", while no draw reached its {' or '.join(held)}" if held else ""))
    text = (f"Donor reassignment with these covariates ({FLOOR_ADJUSTED_REL}) reused the primary comparison's twenty "
            "permutations, fixed both decision rules on the adjusted consensus, and moved each population's "
            "nucleus-count covariate with its reassigned expression. Of the "
            f"{len(kept)} populations meeting the primary criterion, {len(again)} met it again: "
            f"{', '.join(again)}. " + " ".join(f"{x}." for x in lost))
    return text, {rel: sha(artifact_root / rel) for rel in (FLOOR_PRIMARY_REL, FLOOR_ADJUSTED_REL)}


# ---------------------------------------------------------------------------------------------
# Label edits: internal codes leave label cells. Each mapping names its evidence.
# ---------------------------------------------------------------------------------------------
COGDX = {  # src/data/constants.py:104-116 (ROSMAP data dictionary cogdx/dcfdx coding)
    "1": "1, no cognitive impairment",
    "2": "2, mild cognitive impairment, no other cause",
    "3": "3, mild cognitive impairment with another cause",
    "4": "4, Alzheimer's dementia, no other cause",
    "5": "5, Alzheimer's dementia with another cause",
    "6": "6, other dementia",
}
PSYCHAD_DX = {"AD": "Alzheimer's disease", "CTRL": "Control", "DLBD": "Diffuse Lewy body disease",
              "SCZ": "Schizophrenia", "FTD": "Frontotemporal dementia", "PD": "Parkinson's disease"}
PSYCHAD_DX_KEEP = {"Tauopathy", "Vascular"}
S1_FIELDS = {"cogdx": "Final consensus cognitive diagnosis",
             "dcfdx_lv": "Clinical cognitive diagnosis, last visit",
             "amyCerad": "CERAD score",
             "Tier1_crossDis_dx": "Primary diagnosis, cross-disorder Tier 1"}
S4_SLOT = {"PFC fallback": "PFC, region not sampled in ROSMAP"}
S4_SLOT_KEEP = {"PFC", "MTC", "EC", "AG", "HC"}
S4_A78_OLD = ("Full regional input roster and real communication edges. FI/V1C retain the PFC fallback. "
              "Older no-communication DFC77 prediction evaluation is separate.")
S4_A78_NEW = ("Full regional input roster and real communication edges. Anatomical slots name the ROSMAP regional "
              "input each SEA-AD region enters: PFC prefrontal, AG angular gyrus, MTC middle temporal, EC entorhinal "
              "and HC hippocampus. FI and V1C, which the ROSMAP resources did not sample, enter the prefrontal slot. "
              "An earlier dorsolateral prefrontal evaluation of 77 donors without communication inputs is not part "
              "of this block.")
S5_A46 = {"Tissue model + SRM": "Tissue model + targeted brain proteins (SRM)"}
S6_TARGET_IDS = ("gpath_only", "copath_all", "multi_axis", "copath_axis_tdp_st4", "panel_cts_mmse30_lv",
                 "panel_slope_cogn_global", "panel_slope_cogn_global")
FEATURE_SETS = {"[A]": "expression", "[C]": "composition",
                "[A+C+E]": "expression + composition + communication summaries"}
CLASSICAL = {"ElasticNet": "Elastic net", "PLS": "Partial least squares", "RandomForest": "Random forest",
             "Ridge": "Ridge regression", "XGBoost": "XGBoost"}
S7_NAMES = {
    "TabPFN-2.6 standalone (top-2K features)": "TabPFN-2.6 alone, top 2,000 features",
    "GPIO": "GPIO (Perceiver-IO reading the communication graph)",
    "Current encoder alone (mean-only reference)": "Encoder alone without the TabPFN base (mean-only reference)",
    "ResDec-MHE + FiLM with real metadata":
        "ResDec-MHE, earlier reference run for the ablations (real donor covariates)",
    "ResDec-MHE with DiffAttn": "ResDec-MHE with differential attention across donors",
    "Ablation: no TabPFN residual": "Ablation: no TabPFN base, encoder trained on raw cognition",
    "Ablation: one TabM ensemble member per stage (default eight)":
        "Ablation: one member instead of the eight-member weight-sharing ensemble",
    "Ablation: no HyperConn": "Ablation: plain residual connections instead of multi-stream hyper-connections",
    "Ablation: no FiLM": "Ablation: no covariate scaling and shifting of the donor embedding",
    "Ablation: no aug-U n=2": "Ablation: two stages without uncertainty weighting of auxiliary losses",
    "Ablation: top-k=1000": "Ablation: TabPFN reads the top 1,000 features (default 2,000)",
    "Ablation: top-k=4000": "Ablation: TabPFN reads the top 4,000 features (default 2,000)",
    "Ablation: per-feature z-score": "Ablation: per-feature standardized TabPFN input",
}
for _model, _reader in CLASSICAL.items():
    for _code, _features in FEATURE_SETS.items():
        S7_NAMES[f"{_model} {_code}"] = f"{_reader}, {_features}"
S7_KEEP = {"CloudPred", "CloudPred (per-type)", "MixMIL (Engelmann et al. 2024)", "Perceiver-IO",
           "scPhase (Wu et al. 2026)", "ResDec-MHE (canonical, seed 42)",
           "ResDec-MHE (canonical), nested selection, fold mean",
           "ResDec-MHE (canonical), nested selection, pooled out-of-fold",
           "ResDec-MHE, two boosting stages", "ResDec-MHE, three boosting stages"}
S7_A43_OLD_PHRASE = "Feature labels A, C and E denote expression, composition and communication respectively."
S7_A43_NEW_PHRASE = ("Classical reference inputs are expression, composition, or both with eighteen "
                     "communication-graph summaries.")
LABEL_PROVENANCE = {
    "S1 source fields": {"mapping": S1_FIELDS, "evidence": "RADC cogdx/dcfdx_lv codebook names; PsychAD "
                         "Tier1_crossDis_dx and amyCerad (Methods PsychAD paragraph: source Tier1 diagnostic "
                         "vocabulary; CERAD categories None/Sparse/Moderate/Frequent)"},
    "S1 cogdx/dcfdx categories": {"mapping": COGDX, "evidence": "src/data/constants.py:104-116 COGDX_LABEL"},
    "S1 PsychAD diagnosis categories": {"mapping": PSYCHAD_DX, "evidence": "PsychAD Tier 1 cross-disorder "
                                        "diagnosis codes (NPS-AD_neuropathology_and_diagnosis_metadata.csv)"},
    "S4 anatomical slot": {"mapping": S4_SLOT, "evidence": "Methods external-cohort paragraph: the regional input "
                           "mapping used the prefrontal slot for frontoinsular and primary visual cortex; "
                           "src/analysis/replication/seaad_model_inputs.py:45-53 REGION_ORDER"},
    "S5 SRM": {"mapping": S5_A46, "evidence": "Table protocol row: provider centered log2 SRM 67-protein "
               "abundance; Methods: targeted post-mortem brain proteins"},
    "S6 source target IDs": {"mapping": {f"(source target {t})": "removed" for t in S6_TARGET_IDS},
                             "evidence": "Target labels already name the target; estimate/permutation paths retain "
                             "the source directory names"},
    "S7 model names": {"mapping": S7_NAMES, "evidence": "Methods tissue-model and benchmark paragraphs; "
                       "configs/resdec_mhe/ablations/*.yaml headers; scripts/analysis/run_baselines.py:193-206 "
                       "(A pseudobulk expression, C composition, E 18 communication-graph summaries); "
                       "src/models/resdec_head/hyper_connections.py; src/training/resdec_lightning_module.py:242 "
                       "(use_sigma_weighting); scripts/resdec_mhe/interpretability/make_baseline_table.py:88-117"},
}


# ---------------------------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------------------------
def finite(value):
    return value is None or isinstance(value, (str, bool, int)) or (isinstance(value, float) and math.isfinite(value))


def normalize(value):
    """The value cell_value returns for a written cell."""
    if isinstance(value, bool) or isinstance(value, str):
        return value
    number = float(value)
    return int(number) if number.is_integer() else number


def resolve(data, path):
    for key in path:
        data = data[key]
    return data


def load_json(path):
    return json.loads(Path(path).read_text())


def rows_of(tree):
    return {int(r.get("r")): r for r in tree.find(M + "sheetData")}


def text_cells(tree):
    return {c.get("r"): cell_value(c) for c in tree.iter(M + "c")}


# ---------------------------------------------------------------------------------------------
# Bundle composition (reads the incoming workbook and the saved artifacts only)
# ---------------------------------------------------------------------------------------------
def _range(letters, first, last):
    return [f"{letters}{n}" for n in range(first, last + 1)]


def _mapped_cells(values, addresses, mapping, keep):
    edits = []
    for address in addresses:
        old = values.get(address)
        if old in mapping:
            edits.append({"cell": address, "old": old, "new": mapping[old]})
        elif old not in keep:
            raise ValueError(f"{address} holds an unreviewed label {old!r}")
    return edits


def label_edits(sheets):
    """Anchored label edits per family from the incoming worksheet values."""
    s1 = sheets["cohort_characteristics"]
    cogdx = {f"{k}.0": v for k, v in COGDX.items()} | COGDX
    edits = {"cohort_characteristics": (
        _mapped_cells(s1, _range("B", 68, 79) + _range("B", 98, 109), S1_FIELDS, set())
        + _mapped_cells(s1, _range("C", 68, 79), cogdx, set())
        + _mapped_cells(s1, _range("C", 102, 109), PSYCHAD_DX, PSYCHAD_DX_KEEP))}
    s4 = sheets["annotation_purity"]
    slot = _mapped_cells(s4, _range("H", 26, 75), S4_SLOT, S4_SLOT_KEEP)
    if s4.get("A78") != S4_A78_OLD:
        raise ValueError("Regional note anchor differs from its reviewed incoming value")
    edits["annotation_purity"] = slot + [{"cell": "A78", "old": S4_A78_OLD, "new": S4_A78_NEW}]
    edits["assay_rosters"] = _mapped_cells(sheets["assay_rosters"], ["A46"], S5_A46, set())
    s6, s6_edits = sheets["alternative_targets"], []
    for address, target in zip(_range("A", 23, 29), S6_TARGET_IDS):
        old = s6.get(address)
        phrase = f" (source target {target})"
        flag = re.findall(r"primary level-resilience target: (True|False)\.", old or "")
        if not isinstance(old, str) or old.count(phrase) != 1 or len(flag) != 1:
            raise ValueError(f"{address} differs from its reviewed source-scope anchor")
        new = old.replace(phrase, "").replace(f"primary level-resilience target: {flag[0]}.",
                                              f"primary level-resilience target: {'yes' if flag[0] == 'True' else 'no'}.")
        s6_edits.append({"cell": address, "old": old, "new": new})
    edits["alternative_targets"] = s6_edits
    s7 = sheets["tissue_benchmarks"]
    s7_edits = _mapped_cells(s7, _range("B", 4, 41), S7_NAMES, S7_KEEP)
    note = s7.get("A43")
    if not isinstance(note, str) or note.count(S7_A43_OLD_PHRASE) != 1:
        raise ValueError("Benchmark note anchor differs from its reviewed incoming value")
    s7_edits.append({"cell": "A43", "old": note, "new": note.replace(S7_A43_OLD_PHRASE, S7_A43_NEW_PHRASE)})
    edits["tissue_benchmarks"] = s7_edits
    return edits


def _row(kind, values, styles=None, sources=None):
    styles = styles or [STYLE[kind]] * len(values)
    sources = sources or [None] * len(values)
    if not (len(values) == len(styles) == len(sources)):
        raise ValueError("Block row values, styles and sources differ in length")
    return {"kind": kind, "values": values, "styles": styles, "sources": sources}


def _source_line(rel, digest, producer):
    return f"Original source: {rel} | SHA256 {digest}. Producer: {producer}."


def psychad_block(artifact_root):
    rel = f"{MR}/psychad_specificity.json"
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    routes = {"raw_route_composite": ("Raw-cognition models", "Staging composite"),
              "raw_route_zeros": ("Raw-cognition models", "Zero pathology"),
              "copath_route_composite": ("Co-pathology-trained models", "Staging composite"),
              "copath_route_zeros": ("Co-pathology-trained models", "Zero pathology")}
    outcomes = {"raw_negative_cdr": "Raw −CDR", "adjusted_negative_cdr": "Braak/CERAD-adjusted −CDR"}
    references = {"negative_braak": "−Braak stage", "negative_cerad": "−CERAD score"}
    dx_names = {**PSYCHAD_DX, "Tauopathy": "Tauopathy", "Vascular": "Vascular"}
    body_styles = ["text"] * 5 + ["count", "estimate", "estimate", "estimate", "text"]
    rows = [_row("title", ["PsychAD transport specificity and outcome scale"]),
            _row("header", ["Reading", "Model route or reference", "Pathology input", "Outcome",
                            "Diagnosis group", "Donors", "Spearman rho", "Bootstrap CI95 low",
                            "Bootstrap CI95 high", "Original source field"])]
    undefined = 0

    def body(reading, label, pathology, outcome, group, path):
        nonlocal undefined
        item = resolve(data, path)
        low, high = item["boot95"]
        cells = []
        for bound in (low, high):
            if isinstance(bound, float) and math.isnan(bound):
                cells.append(NOT_DEFINED)
                undefined += 1
            else:
                cells.append(bound)
        values = [reading, label, pathology, outcome, group, item["n"], item["spearman"], *cells, ".".join(path)]
        sources = [None] * 5 + [path + ["n"], path + ["spearman"], path + ["boot95", 0], path + ["boot95", 1], None]
        styles = [STYLE[s] for s in body_styles]
        styles[7:9] = [STYLE["text"] if v == NOT_DEFINED else STYLE["estimate"] for v in cells]
        rows.append(_row("body", values, styles, sources))

    for route, (label, pathology) in routes.items():
        for outcome, outcome_label in outcomes.items():
            body("Route by outcome", label, pathology, outcome_label, "All donors",
                 ["route_by_outcome", f"{route}__vs__{outcome}"])
    for outcome, outcome_label in outcomes.items():
        for ref, ref_label in references.items():
            body("Outcome scale reference", ref_label, "", outcome_label, "All donors",
                 ["scale_reference", f"{outcome}__vs__{ref}"])
    within = {"raw_route_composite__vs__raw_negative_cdr": ("Raw-cognition models", "Staging composite", "Raw −CDR"),
              "copath_route_composite__vs__adjusted_negative_cdr":
                  ("Co-pathology-trained models", "Staging composite", "Braak/CERAD-adjusted −CDR"),
              "negative_braak__vs__raw_negative_cdr": ("−Braak stage", "", "Raw −CDR")}
    for group in data["within_diagnosis"]:
        if set(data["within_diagnosis"][group]) != set(within):
            raise ValueError("PsychAD within-diagnosis readings differ from the reviewed schema")
        for key, (label, pathology, outcome_label) in within.items():
            body("Within diagnosis", label, pathology, outcome_label, dx_names[group],
                 ["within_diagnosis", group, key])
    boot = data["provenance"]["bootstrap"]
    notes = [
        ("Readings use the same 762 PsychAD donors as the full-framework block, or one source Tier 1 diagnosis "
         f"group with at least 30 donors; {data['diagnosis_missing']} donors lack a diagnosis label. Predictions are "
         "the five-model donor means for each route and pathology input. −Braak and −CERAD rows correlate negated "
         f"source staging with the same ratings. Intervals are percentile limits over {boot['resamples']:,} donor "
         f"bootstrap resamples (seed {boot['seed']}); no multiplicity correction is applied."),
        (f"{NOT_DEFINED}: at least one bootstrap resample had no rank variation in one variable, so its percentile "
         "interval is undefined."),
        _source_line(rel, digest, data["provenance"]["script"]),
    ]
    if undefined == 0:
        notes.pop(1)
    rows += [_row("note", [n]) for n in notes]
    return {"family": "annotation_purity", "identity": rows[0]["values"][0], "columns": 10,
            "source": {"path": rel, "sha256": digest}, "rows": rows}


def seaad_input_block(artifact_root):
    text = ("SEA-AD regional evaluations place SEA-AD's global-pathology mirror composite in the global-pathology "
            "slot on its own scale, without the matching to the ROSMAP global-pathology location and scale that "
            "PsychAD's staging composite receives; the amyloid and tangle slots are zero. Sources: "
            "src/analysis/replication/seaad_batch.py:297-336 (build_seaad_pathology_vector) and "
            "scripts/resdec_mhe/resilience_ops/run_psychad_fullstack.py:60 (PsychAD location and scale).")
    rows = [_row("title", ["SEA-AD regional pathology inputs"]), _row("note", [text])]
    return {"family": "annotation_purity", "identity": rows[0]["values"][0], "columns": 10,
            "source": {"path": "src/analysis/replication/seaad_batch.py",
                       "sha256": sha(artifact_root / "src/analysis/replication/seaad_batch.py")}, "rows": rows}


def identity_block(artifact_root):
    rel = f"{MR}/rna_identity/rna_identity_exclusions.json"
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    rules = {"none": "None", "hla": "HLA genes", "xy": "chrX and chrY genes",
             "hla_xy": "HLA and chrX/chrY genes", "mhc_xy": "MHC region and chrX/chrY genes"}
    sets = {"microglia_expressed_genes": "Microglia-expressed genes", "every_shared_gene": "Every shared gene"}
    kinds = ["text", "text", "count", "count", "estimate", "count", "text", "estimate", "p", "estimate",
             "estimate", "p", "estimate", "text"]
    rows = [_row("title", ["Monocyte–microglia same-person advantage after removing identity genes"]),
            _row("header", ["Genes removed", "Gene set", "Genes retained", "Genes removed, n",
                            "Microglia same-person advantage", "Microglia rank of 31", "Next population",
                            "Next population advantage", "Population-search p", "Null-of-maximum mean",
                            "Null-of-maximum SD", "Microglia own-null p",
                            "Removed share of the additive decomposition", "Original source field"])]
    for rule, rule_label in rules.items():
        for gset, set_label in sets.items():
            if rule == "none":
                path = ["default_identity", gset]
                item = resolve(data, path)
                values = [rule_label, set_label, item["n_genes"], 0, item["microglia_gap"], item["microglia_rank"],
                          "", "", item["p_for_microglia"], "", "", "", "", ".".join(path)]
                sources = [None, None, path + ["n_genes"], None, path + ["microglia_gap"],
                           path + ["microglia_rank"], None, None, path + ["p_for_microglia"], None, None, None,
                           None, None]
            else:
                path = ["exclusions", rule, gset]
                item = resolve(data, path)
                share = item.get("removed_share_of_published_additive_decomposition", "")
                values = [rule_label, set_label, item["n_genes"], item["n_removed"], item["microglia_gap"],
                          item["microglia_rank"], item["runner_up"][0], item["runner_up"][1],
                          item["population_search_p"], item["null_of_the_max_mean"], item["null_of_the_max_sd"],
                          item["microglia_own_null"]["p_gap"], share, ".".join(path)]
                sources = [None, None, path + ["n_genes"], path + ["n_removed"], path + ["microglia_gap"],
                           path + ["microglia_rank"], path + ["runner_up", 0], path + ["runner_up", 1],
                           path + ["population_search_p"], path + ["null_of_the_max_mean"],
                           path + ["null_of_the_max_sd"], path + ["microglia_own_null", "p_gap"],
                           path + ["removed_share_of_published_additive_decomposition"] if share != "" else None,
                           None]
                if item["n_populations"] != 31:
                    raise ValueError("Identity exclusion population count changed")
            styles = [STYLE["text"] if v == "" else STYLE[k] for v, k in zip(values, kinds)]
            rows.append(_row("body", values, styles, sources))
    for key, reviewed in IDENTITY_TEXT.items():
        if resolve(data, key.split(".")) != reviewed:
            raise ValueError(f"Identity-exclusion description changed after review: {key}")
    notes = [
        ("Population: 136 batch-B ROSMAP donors with both a monocyte RNA library and brain expression input. "
         "Statistic: the donor mean of same-person minus different-person across-gene Pearson correlation, with "
         "both sides residualized on standardized sex, age at death, microglial nucleus count and monocyte processed "
         "reads and each gene z-scored across donors. Inference: maximum over 31 populations under 1,000 "
         "donor-label permutations (seed 42), add-one p with floor 1/1001 = 0.001; microglia's own one-population "
         "null is given separately."),
        ("Exclusions use GENCODE v44 gene records: HLA genes have symbols starting HLA-; chrX and chrY genes have a "
         "record on either chromosome, pseudoautosomal genes included; the MHC region adds chr6 records overlapping "
         "28,510,120-33,480,577 (GRCh38) to the HLA and chrX/chrY genes. Symbols are cross-checked against the "
         "chromosome of each shared gene's own monocyte gene_id."),
        ("Removed share is the removed genes' part of the saved per-gene additive decomposition of the "
         "microglia-expressed advantage. Rows without exclusion reproduce the saved result, its advantage rounded "
         "as saved; their next-population and null summaries are not stored in this record."),
        _source_line(rel, digest, data["provenance"]["script"]),
    ]
    rows += [_row("note", [n]) for n in notes]
    return {"family": "assay_rosters", "identity": rows[0]["values"][0], "columns": 14,
            "source": {"path": rel, "sha256": digest}, "rows": rows}


def serum_block(artifact_root):
    rel = f"{MR}/serum_vgf/serum_vgf_conditioning.json"
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    for key, reviewed in SERUM_TEXT.items():
        if data[key] != reviewed:
            raise ValueError(f"Serum conditioning description changed after review: {key}")
    proteins = data["reproduction"]["supported_proteins"]
    kinds = ["text", "count", "estimate", "p", "count", "estimate", "estimate", "estimate", "count", "p",
             "estimate", "estimate", "estimate", "estimate"]
    rows = [_row("title", ["Serum-predicted brain protein abundance conditioned on cognition, pathology and age"]),
            _row("header", ["Protein", "Scoring donors", "Recorded r with measured abundance", "Recorded BH q",
                            "Complete-case donors", "Unconditioned r, same donors",
                            "Partial r given cognition, pathology and age", "Partial t", "Degrees of freedom",
                            "Two-sided p", "Serum-predicted r with cognition", "Measured r with cognition",
                            "Serum-predicted r with global pathology", "Measured r with global pathology"])]
    for protein in proteins:
        base = ["a_and_b_partial_correlations", protein]
        item = resolve(data, base)
        part, ctx = item["partial_given_cognition_pathology_age"], item["context_correlations_same_donors"]
        if part["k_covariates"] != 3 or part["n"] != item["n_complete_cases"]:
            raise ValueError("Serum conditioning design differs from its reviewed description")
        values = [protein, item["n_scoring_donors"], item["r_recorded"], item["q_BH_recorded"],
                  item["n_complete_cases"], item["r_unconditioned_same_donors"], part["r"], part["t"], part["df"],
                  part["p_two_sided"], ctx["r_serum_prediction_with_cogn_global"],
                  ctx["r_measured_with_cogn_global"], ctx["r_serum_prediction_with_gpath"],
                  ctx["r_measured_with_gpath"]]
        pp = base + ["partial_given_cognition_pathology_age"]
        cp = base + ["context_correlations_same_donors"]
        sources = [None, base + ["n_scoring_donors"], base + ["r_recorded"], base + ["q_BH_recorded"],
                   base + ["n_complete_cases"], base + ["r_unconditioned_same_donors"], pp + ["r"], pp + ["t"],
                   pp + ["df"], pp + ["p_two_sided"], cp + ["r_serum_prediction_with_cogn_global"],
                   cp + ["r_measured_with_cogn_global"], cp + ["r_serum_prediction_with_gpath"],
                   cp + ["r_measured_with_gpath"]]
        rows.append(_row("body", values, [STYLE[k] for k in kinds], sources))
    alt = ["c_alternative_heldout_pathology_adjusted_target"]
    item = resolve(data, alt)
    rec = item["reconstruction_check"]
    oof = data["c_oof_copath_target"]
    if oof["n_with_both"] != 0 or oof["r"] is not None:
        raise ValueError("Out-of-fold target overlap changed; the reviewed note no longer applies")
    rows.append(_row("header", ["Comparison", "Donors", "Pearson r", "Two-sided p", "Original source field"]))
    rows.append(_row("body", ["Serum-predicted VGF with outside-cohort pathology-adjusted cognition",
                              item["n_with_both"], item["r"], item["p"], ".".join(alt)],
                     [STYLE[k] for k in ("text", "count", "estimate", "p", "text")],
                     [None, alt + ["n_with_both"], alt + ["r"], alt + ["p"], None]))
    notes = [
        ("Scoring donors carry Metabolon serum and targeted brain protein (SRM round 1) measurements and lie outside "
         "the 516 tissue-modelling donors; the serum ridge was fitted on 250 donors inside the 516. Measured "
         "abundance is sex-residualized on a training-donor fit, the scale of the recorded r and Benjamini-Hochberg q."),
        ("Partial r residualizes serum-predicted and measured abundance on an intercept, terminal global cognition, "
         "global pathology and age at death by least squares, on complete cases (one donor lacks a covariate); p is "
         "the analytic two-sided t on n − 2 − 3 degrees of freedom and is not corrected across the ten proteins."),
        (f"The comparison target is cognition minus its least-squares fit on the co-pathology design, fitted on "
         f"{rec['recorded_n_train']} serum donors inside the 516 and applied outside, the target of the serum held-out "
         f"r {rec['recorded_r']}. The cross-fitted out-of-fold target exists only inside the 516, where no serum "
         "prediction is scored, so the two share no donor."),
        _source_line(rel, digest, data["provenance"]["script"]),
    ]
    rows += [_row("note", [n]) for n in notes]
    return {"family": "assay_rosters", "identity": rows[0]["values"][0], "columns": 14,
            "source": {"path": rel, "sha256": digest}, "rows": rows}


def assay_interval_block(artifact_root):
    rel = f"{MR}/assay_correlation_intervals.json"
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    names = {"monocyte RNA": "monocyte transcriptome"}
    rows = [_row("title", ["Fisher-z intervals for the five standalone assay correlations"]),
            _row("header", ["Assay", "Fitting donors", "Held-out scoring donors", "Pearson r",
                            "Fisher-z CI95 low", "Fisher-z CI95 high", "Original source field"])]
    for i, item in enumerate(data["rows"]):
        path = ["rows", i]
        rows.append(_row("body", [names.get(item["assay"], item["assay"]), item["n_fitting"], item["n_scoring"],
                                  item["r"], item["fisher_95"][0], item["fisher_95"][1], f"rows.{i}"],
                         [STYLE[k] for k in ("text", "count", "count", "estimate", "estimate", "estimate", "text")],
                         [None, path + ["n_fitting"], path + ["n_scoring"], path + ["r"],
                          path + ["fisher_95", 0], path + ["fisher_95", 1], None]))
    notes = [("Pearson r between each held-out assay prediction and pathology-adjusted cognitive level, as stored in "
              "the source record, with Fisher-z 95% intervals on the held-out scoring donors."),
             _source_line(rel, digest, data["provenance"]["script"])]
    rows += [_row("note", [n]) for n in notes]
    return {"family": "assay_rosters", "identity": rows[0]["values"][0], "columns": 14,
            "source": {"path": rel, "sha256": digest}, "rows": rows}


IDENTITY_TEXT = {  # artifact descriptions the reader notes paraphrase; drift is refused
    "population": "136 batch-B ROSMAP donors with a monocyte library and a brain tensor",
    "statistic": ("mean over donors of same-person minus different-person across-gene Pearson correlation, both "
                  "sides residualized on intercept + standardized sex, age at death, microglial nucleus count, "
                  "monocyte processed reads, then z-scored per gene across donors (producer functions, unchanged)"),
    "inference": ("maximum over 31 populations under 1,000 donor-label permutations, seed 42, add-one p (floor "
                  "1/1001 = 0.001); microglia's own one-population null also given"),
    "exclusion_rules.annotation": "/host/milan/tank/Joon/__datasets/reference/GENCODE/gencode.v44.annotation.gtf.gz",
    "exclusion_rules.hla": "gene_name starts with HLA-",
    "exclusion_rules.xy": "gene_name has a gene record on chrX or chrY (pseudoautosomal genes included)",
    "exclusion_rules.mhc_xy": "gene record on chr6 overlapping 28,510,120-33,480,577 (GRCh38), union hla, union xy",
}


SERUM_TEXT = {  # artifact descriptions the reader notes paraphrase; drift is refused
    "population": ("ROSMAP donors carrying Metabolon serum and SRM round-1 brain protein, outside the 516 "
                   "tissue-modelling donors (scoring donors of EXP-171); ridge fitted on 250 donors inside the 516"),
    "measured_scale": ("SRM abundance sex-residualised on a training-donor fit (ADJUST_SEX=1), the scale the "
                       "recorded r is computed on"),
    "method": ("partial Pearson: both variables residualised on intercept + covariates by least squares; analytic "
               "two-sided t on n-2-k df; complete cases; cross-checked against the OLS t of the prediction"),
}


COUNTMATCHED_REL = f"{MR}/countmatched/zeroing_summary.json"
SEAAD_ZERO_REL = f"{MR}/seaad_zero_pathology.json"
COUNTMATCHED_ARMS = {"MGE_interneuron": "MGE interneuron", "Astrocyte": "Astrocyte"}


def countmatched_ready(data):
    seeds = data.get("canonical", {}).get("seeds")
    arms = data.get("arms") or {}
    return bool(seeds) and set(arms) == set(COUNTMATCHED_ARMS) and all(
        arms[a]["table"]["seeds"] == seeds for a in COUNTMATCHED_ARMS)


def countmatched_block(artifact_root):
    """Expression-zeroing slot; schema from scripts/audit/meta_review_countmatched_zeroing.py:table/main."""
    rel = COUNTMATCHED_REL
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    if not countmatched_ready(data):
        raise ValueError("Count-matched arms are incomplete; the slot stays pending")
    rows = [_row("title", ["Count-matched sparse-row control: expression zeroing after thinning an abundant population"]),
            _row("header", ["Thinned population", "Scored population", "Models", "Mean cost, count-matched",
                            "Mean cost, canonical", "Rank of mean, count-matched", "Rank of mean, canonical",
                            "Count-matched models ranking it in the top three", "Detectable R2 drop, mean",
                            "Composite R2 fold mean, count-matched", "Composite R2 fold mean, canonical"])]
    kinds = ["text", "text", "count", "estimate", "estimate", "count", "count", "count", "estimate", "estimate",
             "estimate"]
    for arm, population in COUNTMATCHED_ARMS.items():
        for scored, scored_label in ((population, population), ("Splatter", "SST-enriched group")):
            ap, cp = ["arms", arm, "table", "per_population", scored], ["canonical", "per_population", scored]
            a, c = resolve(data, ap), resolve(data, cp)
            t = ["arms", arm, "table"]
            values = [population, scored_label, len(data["arms"][arm]["table"]["seeds"]), a["cost_mean"],
                      c["cost_mean"], a["rank_of_mean"], c["rank_of_mean"], a["n_seeds_top3"],
                      a["detectable_drop_mean"], resolve(data, t + ["composite_r2_fold_mean_mean"]),
                      data["canonical"]["composite_r2_fold_mean_mean"]]
            sources = [None, None, None, ap + ["cost_mean"], cp + ["cost_mean"], ap + ["rank_of_mean"],
                       cp + ["rank_of_mean"], ap + ["n_seeds_top3"], ap + ["detectable_drop_mean"],
                       t + ["composite_r2_fold_mean_mean"], ["canonical", "composite_r2_fold_mean_mean"]]
            rows.append(_row("body", values, [STYLE[k] for k in kinds], sources))
    notes = [("Each arm thins one abundant population to the SST-enriched group's per-donor nucleus count, rebuilds "
              "its communication edges, retrains the encoder on the frozen folds with the five canonical seeds and "
              "repeats expression zeroing as above. Canonical columns recompute the five canonical models with the "
              "same code; ranks are among the sixteen median-present populations. The criterion set before training "
              "attributes the SST-enriched group's leading rank to sparse sampling when a thinned population ranks in "
              "the top three in at least three of the five count-matched models."),
             _source_line(rel, digest, "scripts/audit/meta_review_countmatched_zeroing.py")]
    rows += [_row("note", [n]) for n in notes]
    return {"family": "expression_zeroing", "identity": rows[0]["values"][0], "columns": 11,
            "source": {"path": rel, "sha256": digest}, "rows": rows}


def seaad_zero_block(artifact_root):
    """SEA-AD zero-pathology slot; schema from scripts/audit/meta_review_seaad_zero_pathology_summary_20261008.py."""
    rel = SEAAD_ZERO_REL
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    rows = [_row("title", ["SEA-AD regional evaluation with all three pathology inputs set to zero"]),
            _row("header", ["Region", "ROSMAP model fold", "Scored donors", "Spearman rho, stored pathology input",
                            "Spearman rho, zero pathology", "Change in five-model mean rho", "R2, zero pathology",
                            "Original source field"])]
    fold_kinds = ["text", "count", "count", "estimate", "estimate", "text", "estimate", "text"]
    mean_kinds = ["text", "text", "count", "estimate", "estimate", "estimate", "text", "text"]
    for region, item in data["regions"].items():
        base = ["regions", region]
        for k in range(len(item["spearman"])):
            values = [region, k, item["n"][k], item["composite_spearman"][k], item["spearman"][k], "",
                      item["r2"][k], ".".join(base)]
            sources = [None, None, base + ["n", k], base + ["composite_spearman", k], base + ["spearman", k],
                       None, base + ["r2", k], None]
            rows.append(_row("body", values, [STYLE[s] for s in fold_kinds], sources))
        values = [region, "Mean of five", item["n"][0], item["composite_mean_spearman"], item["mean_spearman"],
                  item["mean_change"], "", ".".join(base)]
        sources = [None, None, base + ["n", 0], base + ["composite_mean_spearman"], base + ["mean_spearman"],
                   base + ["mean_change"], None, None]
        rows.append(_row("body", values, [STYLE[s] for s in mean_kinds], sources))
    notes = [("The same frozen ROSMAP-trained models and the same donors as the regional block above, with the "
              "global-pathology, amyloid and tangle slots all zero. Stored-input readings recompute the regional "
              "block's Spearman values from its saved predictions and reproduce them. Correlations use donors with "
              "a finite harmonized last-visit cognitive composite."),
             _source_line(rel, digest, data["provenance"]["script"])]
    rows += [_row("note", [n]) for n in notes]
    return {"family": "annotation_purity", "identity": rows[0]["values"][0], "columns": 8,
            "source": {"path": rel, "sha256": digest}, "rows": rows}


REFERENCE_REL = f"{MR}/reference_readouts/reference_readouts.json"
STAGING = {"braak": "−Braak stage", "cerad": "−CERAD score", "adnc": "−ADNC level"}


def reference_blocks(artifact_root):
    """SEA-AD staging references and PsychAD demographic references from the reference readouts."""
    rel = REFERENCE_REL
    data, digest = load_json(artifact_root / rel), sha(artifact_root / rel)
    source = _source_line(rel, digest, data["provenance"]["script"])
    rows = [_row("title", ["SEA-AD staging references for the regional transport, same scored donors"]),
            _row("header", ["Region", "Staging measure", "Scored donors", "Staging Spearman rho",
                            "Staging CI95 low", "Staging CI95 high", "Five-model mean rho",
                            "Five-model minus staging", "Difference CI95 low", "Difference CI95 high"])]
    kinds = ["text", "text", "count"] + ["estimate"] * 7
    for region, item in data["seaad_staging"]["regions"].items():
        for measure, label in STAGING.items():
            base = ["seaad_staging", "regions", region]
            s = base + ["staging", measure]
            values = [region, label, item["n_scored_donors"], item["staging"][measure]["spearman_negated_vs_outcome"],
                      *item["staging"][measure]["boot"]["ci95"], item["five_model_mean_spearman"],
                      item["staging"][measure]["paired_difference_five_model_minus_staging"],
                      *item["staging"][measure]["paired_difference_boot"]["ci95"]]
            sources = [None, None, base + ["n_scored_donors"], s + ["spearman_negated_vs_outcome"],
                       s + ["boot", "ci95", 0], s + ["boot", "ci95", 1], base + ["five_model_mean_spearman"],
                       s + ["paired_difference_five_model_minus_staging"], s + ["paired_difference_boot", "ci95", 0],
                       s + ["paired_difference_boot", "ci95", 1]]
            rows.append(_row("body", values, [STYLE[k] for k in kinds], sources))
    boot = data["seaad_staging"]["definition"]["bootstrap"]
    rows += [_row("note", [f"Staging measures are negated so higher means less pathology, from the SEA-AD donor metadata. "
                           f"Intervals are percentile limits over {boot['resamples']:,} donor resamples (seed {boot['seed']}), "
                           "shared within a region by the five models and every staging measure; the difference uses the "
                           "five-model mean in each resample. AnG, ITG, STG and V1C score the same 40 donors."]),
             _row("note", [source])]
    seaad = {"family": "annotation_purity", "identity": rows[0]["values"][0], "columns": 10,
             "source": {"path": rel, "sha256": digest}, "rows": rows}
    demo = data["psychad_demographics"]
    rows = [_row("title", ["PsychAD demographic references for the clinical rating"]),
            _row("header", ["Reading", "Outcome", "Donors", "Correlation", "CI95 low", "CI95 high"])]
    labels = {"negative_age_at_death__vs__raw_negative_cdr__spearman": ("−Age at death, Spearman", "Raw −CDR"),
              "negative_age_at_death__vs__adjusted_negative_cdr__spearman": ("−Age at death, Spearman", "Braak/CERAD-adjusted −CDR"),
              "sex_male1__vs__raw_negative_cdr__point_biserial_pearson": ("Male sex, point-biserial", "Raw −CDR"),
              "sex_male1__vs__adjusted_negative_cdr__point_biserial_pearson": ("Male sex, point-biserial", "Braak/CERAD-adjusted −CDR")}
    if set(labels) != set(demo["readings"]):
        raise ValueError("PsychAD demographic readings differ from the reviewed schema")
    for key, (reading, outcome) in labels.items():
        path = ["psychad_demographics", "readings", key]
        item = demo["readings"][key]
        rows.append(_row("body", [reading, outcome, item["n"], item["estimate"], *item["boot"]["ci95"]],
                         [STYLE[k] for k in ("text", "text", "count", "estimate", "estimate", "estimate")],
                         [None, None, path + ["n"], path + ["estimate"], path + ["boot", "ci95", 0], path + ["boot", "ci95", 1]]))
    censored = demo["definition"]["age_source"]["n_censored_90_plus"]
    rows += [_row("note", [f"The same 762 donors as the transport-specificity block. {censored} ages are recorded only as 90 or "
                           "older and share the top rank. Intervals are percentile limits over 2,000 donor resamples."]),
             _row("note", [source])]
    psychad = {"family": "annotation_purity", "identity": rows[0]["values"][0], "columns": 10,
               "source": {"path": rel, "sha256": digest}, "rows": rows}
    return [seaad, psychad]


def slot_records(artifact_root):
    """Documented slots for data that arrives after this review."""
    cm_path = artifact_root / COUNTMATCHED_REL
    cm_ready = cm_path.is_file() and countmatched_ready(load_json(cm_path))
    sz_ready = (artifact_root / SEAAD_ZERO_REL).is_file()
    return [
        {"id": "expression_zeroing_countmatched", "family": "expression_zeroing", "source": COUNTMATCHED_REL,
         "status": "rendered" if cm_ready else "pending", "renderer": "countmatched_block",
         "ready_when": "both arms (MGE_interneuron, Astrocyte) carry tables over the five canonical seeds",
         "placement": "appended after the existing expression-zeroing note"},
        {"id": "annotation_purity_seaad_zero_pathology", "family": "annotation_purity", "source": SEAAD_ZERO_REL,
         "status": "rendered" if sz_ready else "pending", "renderer": "seaad_zero_block",
         "ready_when": "the summary artifact exists",
         "placement": "appended after the SEA-AD regional pathology-input note"},
    ]


def gene_column_spec():
    return [{"name": n, "header": h, "source": s, "field": f, "kind": k} for n, h, s, f, k in GENE_COLUMNS]


def check_gene_sources(artifact_root, gene_csv):
    """Bind the stated 515-donor adjusted fits and the three-method inputs to their artifacts."""
    for key in ("adjusted_gcm", "adjusted_interaction", "adjusted_mediation", "adjusted_quantile"):
        path = artifact_root / {**GENE_SOURCES, **GENE_CHECK_SOURCES}[key]
        with path.open(newline="") as stream:
            used = {row["n_used"] for row in csv.DictReader(stream)}
        if used != {"515"}:
            raise ValueError(f"Adjusted fits do not all use 515 donors: {path}")
    summary = load_json(artifact_root / GENE_CHECK_SOURCES["three_summary"])
    if summary["methods"] != ["p_gcm_independence", "p_formal_mediation", "p_interaction_term_de"]:
        raise ValueError("Three-method consensus no longer omits only the inter-quantile channel")
    if summary["inputs"]["original"]["sha256"] != sha(gene_csv):
        raise ValueError("Three-method original consensus was computed from a different gene CSV")
    if summary["inputs"]["adjusted"]["sha256"] != sha(artifact_root / GENE_SOURCES["adjusted_consensus"]):
        raise ValueError("Three-method adjusted consensus was computed from a different adjusted table")
    prov = load_json(artifact_root / GENE_CHECK_SOURCES["covariate_provenance"])
    expected = ["cov_age_death_z", "cov_msex", "cov_educ_z", "cov_pmi_z", "cov_source_multiregion_only",
                "cov_source_both"]
    if prov["covariate_cols"] != expected or any(
            len(v) != 1 or not v[0].startswith("cov_log1p_nuclei_z__") for v in prov["ct_covariate_cols"].values()):
        raise ValueError("Covariate set differs from the reviewed note")
    return {"adjusted_n_used": 515, "three_method_methods": summary["methods"],
            "covariate_cols": prov["covariate_cols"], "per_population_covariate": "cov_log1p_nuclei_z"}


def read_small_sheets(workbook, families):
    with ZipFile(workbook) as book:
        paths = {s["name"]: s["part"] for s in resolve_sheets(book)}
        return {family: text_cells(etree.fromstring(book.read(paths[families[family]]))) for family in SMALL}


def compose_bundle(workbook, *, artifact_root=REPO, gene_csv=GENE_CSV):
    """Reviewed bundle from the incoming workbook and saved artifacts; nothing is computed."""
    artifact_root = Path(artifact_root)
    sheets = read_small_sheets(workbook, FAMILIES)
    edits = label_edits(sheets)
    blocks = [psychad_block(artifact_root), seaad_input_block(artifact_root), identity_block(artifact_root),
              serum_block(artifact_root), assay_interval_block(artifact_root)]
    slots = slot_records(artifact_root)
    if slots[0]["status"] == "rendered":
        blocks.insert(0, countmatched_block(artifact_root))
    if slots[1]["status"] == "rendered":
        blocks.insert(blocks.index(next(b for b in blocks if b["identity"] == "SEA-AD regional pathology inputs")) + 1,
                      seaad_zero_block(artifact_root))
    if (artifact_root / REFERENCE_REL).is_file():
        anchor = blocks.index(next(b for b in blocks if b["identity"] == "PsychAD transport specificity and outcome scale"))
        seaad_ref, psychad_ref = reference_blocks(artifact_root)
        blocks[anchor + 1:anchor + 1] = [psychad_ref]
        last_seaad = max(i for i, b in enumerate(blocks) if b["identity"].startswith("SEA-AD"))
        blocks.insert(last_seaad + 1, seaad_ref)
    checks = check_gene_sources(artifact_root, gene_csv)
    pins = {rel: sha(artifact_root / rel) for rel in (*GENE_SOURCES.values(), *GENE_CHECK_SOURCES.values())}
    gene_note = GENE_NOTE_ROW11
    if (artifact_root / FLOOR_ADJUSTED_REL).is_file():
        floor_text, floor_pins = floor_note(artifact_root)
        gene_note = f"{GENE_NOTE_ROW11} {floor_text}"
        pins.update(floor_pins)
    pins.update({b["source"]["path"]: b["source"]["sha256"] for b in blocks})
    families = {f: {"cells": edits.get(f, []), "appended_blocks": [b for b in blocks if b["family"] == f]}
                for f in SMALL}
    return {
        "schema": SCHEMA,
        "purpose": ("8 October 2026 meta-review table stage: covariate-adjusted and three-method gene consensus "
                    "columns, PsychAD specificity/scale and SEA-AD pathology-input blocks, identity-exclusion, "
                    "serum-to-brain-protein conditioning and Fisher-interval blocks, and internal codes out of "
                    "label cells (docs/plans/2026-10-08-meta-review-framing.md, Tables)."),
        "incoming_workbook_sha256": sha(workbook),
        "incoming_gene_csv_sha256": sha(gene_csv),
        "scientific_scores_models_or_statistics_executed": False,
        "source_pins_at_build": pins,
        "label_provenance": LABEL_PROVENANCE,
        "families": families,
        "gene_consensus": {"columns": gene_column_spec(), "sources": GENE_SOURCES,
                           "check_sources": GENE_CHECK_SOURCES, "checks": checks,
                           "note_edits": [{"cell": "A3", "old": GENE_NOTE_A3_OLD, "new": GENE_NOTE_A3_NEW}],
                           "inserted_note_row": {"row": 11, "text": gene_note}},
        "slots": slots,
    }


# ---------------------------------------------------------------------------------------------
# Bundle loading and verification against artifacts
# ---------------------------------------------------------------------------------------------
def load_bundle(path=BUNDLE, expected_sha256=BUNDLE_SHA256):
    path = Path(path).resolve()
    if sha(path) != expected_sha256:
        raise ValueError("Meta-review bundle differs from its review pin")
    value = json.loads(path.read_text())
    if value.get("schema") != SCHEMA:
        raise ValueError("Unexpected meta-review bundle schema")
    if value.get("scientific_scores_models_or_statistics_executed") is not False:
        raise ValueError("Meta-review bundle must contain stored reporting only")
    if set(value.get("families", {})) != set(SMALL):
        raise ValueError("Meta-review bundle must name exactly the six edited small-table families")
    for family, spec in value["families"].items():
        seen = set()
        for item in spec["cells"]:
            if set(item) != {"cell", "old", "new"} or item["cell"] in seen:
                raise ValueError("Each label edit names one cell once with old and new values")
            seen.add(item["cell"])
            split(item["cell"])
            if not (isinstance(item["old"], str) and isinstance(item["new"], str)) or item["old"] == item["new"]:
                raise ValueError("Label edits must replace text with different text")
        for block in spec["appended_blocks"]:
            if block["family"] != family or block["rows"][0]["values"] != [block["identity"]]:
                raise ValueError("Appended block identity/destination mismatch")
            for row in block["rows"]:
                if len(row["values"]) > block["columns"] or not all(finite(v) for v in row["values"]):
                    raise ValueError("Appended rows must be finite and fit their block width")
    names = [c["name"] for c in value["gene_consensus"]["columns"]]
    if len(names) != len(set(names)) or len(names) != len(GENE_COLUMNS):
        raise ValueError("Gene evidence must add exactly the reviewed thirteen distinct fields")
    return value


def verify_artifacts(bundle, artifact_root):
    """Pins unchanged and every appended number equal to its artifact value."""
    artifact_root = Path(artifact_root)
    for rel, digest in bundle["source_pins_at_build"].items():
        if sha(artifact_root / rel) != digest:
            raise ValueError(f"Meta-review source artifact changed after review: {rel}")
    checked = 0
    for spec in bundle["families"].values():
        for block in spec["appended_blocks"]:
            path = artifact_root / block["source"]["path"]
            data = load_json(path) if path.suffix == ".json" else None
            for row in block["rows"]:
                for value, source in zip(row["values"], row["sources"]):
                    if source is None:
                        continue
                    actual = resolve(data, source)
                    if value == NOT_DEFINED:
                        if not (isinstance(actual, float) and math.isnan(actual)):
                            raise ValueError(f"Undefined interval is defined in its artifact: {source}")
                    elif isinstance(actual, str):
                        if actual != value:
                            raise ValueError(f"Appended label differs from its artifact at {source}")
                    elif isinstance(actual, bool) or not isinstance(actual, (int, float)) or actual != value:
                        raise ValueError(f"Appended value differs from its artifact at {source}")
                    checked += 1
    return checked


def slot_status_now(bundle, artifact_root):
    status = []
    for slot in bundle["slots"]:
        path = Path(artifact_root) / slot["source"]
        present = path.is_file()
        ready = present and (slot["renderer"] != "countmatched_block" or countmatched_ready(load_json(path)))
        status.append({"id": slot["id"], "bundle_status": slot["status"], "source_present_now": present,
                       "source_ready_now": ready,
                       "needs_bundle_recompose": slot["status"] == "pending" and ready})
    return status


# ---------------------------------------------------------------------------------------------
# Small worksheets: anchored edits and appended blocks
# ---------------------------------------------------------------------------------------------
def block_cell(ref, value, style):
    cell = etree.Element(M + "c", nsmap={None: NS}, r=ref, s=style)
    if isinstance(value, bool):
        cell.set("t", "b")
        etree.SubElement(cell, M + "v").text = "1" if value else "0"
    elif isinstance(value, (int, float)):
        cell.set("t", "n")
        etree.SubElement(cell, M + "v").text = repr(value)
    else:
        cell.set("t", "inlineStr")
        t = etree.SubElement(etree.SubElement(cell, M + "is"), M + "t")
        t.text = value
        if value != value.strip():
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return cell


def plan_blocks(tree, blocks):
    """Row numbers, merges and heights for appended blocks after the sheet's last row."""
    widths = widths_of(tree)
    data = tree.find(M + "sheetData")
    last = max(int(r.get("r")) for r in data)
    present = [[cell_value(c) for c in r] for r in data]
    plan = []
    for block in blocks:
        if [block["identity"]] in present:
            raise ValueError(f"Block already present: {block['identity']}")
        last += 2
        span = sum(widths.get(i, 8.43) for i in range(1, block["columns"] + 1))
        for row in block["rows"]:
            last += 1
            merged = row["kind"] in ("title", "note")
            if merged:
                height = needed_height(row["values"][0], span)
            else:
                height = max(needed_height(v if isinstance(v, str) else repr(v), widths.get(i, 8.43))
                             for i, v in enumerate(row["values"], 1))
            plan.append({"row": last, "values": row["values"], "styles": row["styles"],
                         "merge": f"A{last}:{column(block['columns'])}{last}" if merged else None,
                         "height": max(20, height), "identity": block["identity"]})
    return plan


def append_planned(tree, plan):
    data = tree.find(M + "sheetData")
    for item in plan:
        row = etree.SubElement(data, M + "row", r=str(item["row"]), ht=str(item["height"]), customHeight="1")
        for j, (value, style) in enumerate(zip(item["values"], item["styles"]), 1):
            row.append(block_cell(f"{column(j)}{item['row']}", value, style))
    merges = [p["merge"] for p in plan if p["merge"]]
    if merges:
        container = tree.find(M + "mergeCells")
        if container is None:
            raise ValueError("Worksheet has no merged-cell container to extend")
        for ref in merges:
            etree.SubElement(container, M + "mergeCell", ref=ref)
        container.set("count", str(len(container)))
    if plan:
        dim = tree.find(M + "dimension")
        first, end = dim.get("ref").split(":")
        letters = split(end)[0]
        widest = max(col_index(letters), max(len(p["values"]) for p in plan))
        dim.set("ref", f"{first}:{column(widest)}{plan[-1]['row']}")
    return merges


def expected_small_cells(old_tree, edits, plan):
    expected = cells_of(old_tree)
    for item in edits:
        expected[item["cell"]] = (item["new"], expected[item["cell"]][1])
    for p in plan:
        for j, (value, style) in enumerate(zip(p["values"], p["styles"]), 1):
            expected[f"{column(j)}{p['row']}"] = (normalize(value), style)
    return expected


def verify_small_sheet(old_bytes, new_bytes, edits, plan, heights):
    old_tree, new_tree = etree.fromstring(old_bytes), etree.fromstring(new_bytes)
    if cells_of(new_tree) != expected_small_cells(old_tree, edits, plan):
        raise ValueError("Worksheet cells differ from the independent expectation")
    skip = ("dimension", "mergeCells") if plan else ()
    if non_data_c14n(old_tree, skip) != non_data_c14n(new_tree, skip):
        raise ValueError("Worksheet layout, columns, views or page setup changed")
    if merges_of(new_tree) != merges_of(old_tree) + [p["merge"] for p in plan if p["merge"]]:
        raise ValueError("Merged ranges differ from the original plus appended block ranges")
    changed = {h["row"]: h["after"] for h in heights}
    new_rows = {int(r.get("r")): dict(r.attrib) for r in new_tree.find(M + "sheetData")}
    for number, attrs in ((int(r.get("r")), dict(r.attrib)) for r in old_tree.find(M + "sheetData")):
        expect = {**attrs, **({"ht": changed[number]} if number in changed else {})}
        if new_rows.get(number) != expect:
            raise ValueError(f"Row attributes changed beyond the recorded height for row {number}")
    for p in plan:
        if new_rows.get(p["row"]) != {"r": str(p["row"]), "ht": str(p["height"]), "customHeight": "1"}:
            raise ValueError(f"Appended row {p['row']} attributes differ from the plan")
    return {"cells_checked": len(cells_of(new_tree)), "independent_expectation_exact": True}


# ---------------------------------------------------------------------------------------------
# Complete gene evidence (streamed)
# ---------------------------------------------------------------------------------------------
def gene_records(path, fields):
    """(cell_type, gene) -> tuple of field strings; keys must be unique."""
    result = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"cell_type", "gene", *fields} <= set(reader.fieldnames or []):
            raise ValueError(f"Gene source schema changed: {path}")
        for row in reader:
            key = row["cell_type"], row["gene"]
            if not all(key) or key in result:
                raise ValueError(f"Duplicate or empty gene-population key in {path}: {key}")
            result[key] = tuple(row[f] for f in fields)
    return result


def checked_value(value, kind, where):
    if value.lower() in ("nan", "inf", "-inf", ""):
        return ""
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Non-numeric gene field at {where}") from exc
    if not number.is_finite():
        raise ValueError(f"Non-finite gene field at {where}")
    if kind == "count" and (number != int(number) or not 0 <= number <= 4):
        raise ValueError(f"Invalid method count at {where}")
    if kind in ("p", "q") and not 0 <= number <= 1:
        raise ValueError(f"Probability outside [0, 1] at {where}")
    return value


def added_gene_values(spec, artifact_root, keys):
    """Per key, the added field strings in column order (blank where a fit is unavailable)."""
    artifact_root = Path(artifact_root)
    columns = spec["columns"]
    by_source = {}
    for col in columns:
        by_source.setdefault(col["source"], []).append(col["field"])
    tables = {s: gene_records(artifact_root / spec["sources"][s], fields) for s, fields in by_source.items()}
    for source, table in tables.items():
        if set(table) != set(keys) or len(table) != len(keys):
            raise ValueError(f"Gene source keys are not one-to-one with the evidence table: {source}")
    position = {s: {f: i for i, f in enumerate(fields)} for s, fields in by_source.items()}
    unavailable = {c["name"]: 0 for c in columns}
    values = {}
    for key in keys:
        row = []
        for col in columns:
            raw = tables[col["source"]][key][position[col["source"]][col["field"]]]
            value = checked_value(raw, col["kind"], f"{key}/{col['name']}")
            unavailable[col["name"]] += value == ""
            row.append(value)
        values[key] = row
    return values, unavailable


def gene_cell(ref, value, style, text=False):
    if value == "":
        return f'<c r="{ref}" s="{style}"/>'
    if text:
        return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(value)}</t></is></c>'
    return f'<c r="{ref}" s="{style}" t="n"><v>{escape(value)}</v></c>'


def gene_values(row):
    return [((c.findtext(M + "is/" + M + "t") or "") if c.get("t") == "inlineStr" else (c.findtext(M + "v") or ""))
            for c in row.findall(M + "c")]


def iter_rows(stream):
    for _, row in etree.iterparse(stream, tag=M + "row"):
        yield row
        row.clear()
        while row.getprevious() is not None:
            del row.getparent()[0]


def gene_widths(head):
    return {int(m[1]): float(m[3]) for m in re.finditer(rb'<col min="(\d+)" max="(\d+)" width="([0-9.]+)"', head)}


def stage_gene(raw, csv_in, csv_out, sheet_out, spec, artifact_root):
    """Write the extended gene worksheet and CSV; return the audit and the added values."""
    with Path(csv_in).open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        original = [row for row in reader]
    if len(header) != GENE_ORIGINAL_COLUMNS or header[:2] != ["cell_type", "gene"]:
        raise ValueError("Incoming gene CSV schema differs from the thirty-field evidence contract")
    keys = [(r[0], r[1]) for r in original]
    if len(set(keys)) != len(keys):
        raise ValueError("Incoming gene CSV keys are not unique")
    added, unavailable = added_gene_values(spec, artifact_root, keys)
    names = [c["name"] for c in spec["columns"]]
    n_cols = GENE_ORIGINAL_COLUMNS + len(names)
    last_col, old_last = column(n_cols), column(GENE_ORIGINAL_COLUMNS)
    last_row = GENE_DATA_START + len(keys) - 1
    with Path(csv_out).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header + names)
        for row, key in zip(original, keys):
            writer.writerow(row + added[key])
    head, remainder = raw.split(b"<sheetData>", 1)
    _, tail = remainder.rsplit(b"</sheetData>", 1)

    def replace_once(blob, old, new, what):
        if blob.count(old) != 1:
            raise ValueError(f"Gene worksheet {what} anchor is not unique")
        return blob.replace(old, new)

    head = replace_once(head, f'<dimension ref="A1:{old_last}{last_row}"/>'.encode(),
                        f'<dimension ref="A1:{last_col}{last_row}"/>'.encode(), "dimension")
    new_cols = "".join(f'<col min="{i}" max="{i}" width="23" customWidth="1"/>'
                       for i in range(GENE_ORIGINAL_COLUMNS + 1, n_cols + 1))
    head = replace_once(head, b"</cols>", new_cols.encode() + b"</cols>", "columns")
    tail = replace_once(tail, f'<autoFilter ref="A12:{old_last}{last_row}"/>'.encode(),
                        f'<autoFilter ref="A12:{last_col}{last_row}"/>'.encode(), "filter")
    for i in range(1, 11):
        tail = replace_once(tail, f'<mergeCell ref="A{i}:{old_last}{i}"/>'.encode(),
                            f'<mergeCell ref="A{i}:{last_col}{i}"/>'.encode(), f"merge {i}")
    tail = replace_once(tail, b'<mergeCells count="10">', b'<mergeCells count="11">', "merge count")
    tail = replace_once(tail, b"</mergeCells>", f'<mergeCell ref="A11:{last_col}11"/></mergeCells>'.encode(),
                        "merge end")
    widths = gene_widths(head)
    span = sum(widths.get(i, 8.43) for i in range(1, n_cols + 1))
    note = spec["inserted_note_row"]
    note_height = max(24, needed_height(note["text"], span))
    note_row = (f'<row xmlns="{NS}" r="11" ht="{note_height}" customHeight="1">'
                + gene_cell("A11", note["text"], STYLE["note"], True) + "</row>").encode()
    edit = {e["cell"]: e for e in spec["note_edits"]}
    styles, count, header_height = None, 0, None
    with Path(sheet_out).open("wb") as output:
        output.write(head + b"<sheetData>")
        for row in iter_rows(io.BytesIO(raw)):
            number = int(row.get("r"))
            if number == 12:
                output.write(note_row)
                cells = row.findall(M + "c")
                header_style = cells[0].get("s")
                if gene_values(row)[0] != "Cell type (source label)\ncell_type" or len(cells) != GENE_ORIGINAL_COLUMNS:
                    raise ValueError("Gene header row differs from its thirty-field contract")
                labels = [f"{c['header']}\n{c['name']}" for c in spec["columns"]]
                need = max(needed_height(t, 23) for t in labels)
                if need > float(row.get("ht")):
                    header_height = {"row": 12, "before": row.get("ht"), "after": str(need)}
                    row.set("ht", str(need))
                for i, text in enumerate(labels):
                    row.append(etree.fromstring(gene_cell(f"{column(GENE_ORIGINAL_COLUMNS + 1 + i)}12", text,
                                                          header_style, True).replace("<c ", f'<c xmlns="{NS}" ', 1)))
            elif f"A{number}" in edit:
                cell = row.find(M + "c")
                item = edit[f"A{number}"]
                if gene_values(row) != [item["old"]]:
                    raise ValueError(f"Gene note anchor A{number} differs from its reviewed incoming value")
                cell.find(M + "is/" + M + "t").text = item["new"]
                if needed_height(item["new"], span) > float(row.get("ht")):
                    raise ValueError("Edited gene note needs a taller row than reviewed")
            elif number >= GENE_DATA_START:
                cells = row.findall(M + "c")
                if styles is None:
                    styles = {"count": cells[2].get("s"), "number": cells[3].get("s")}
                old = gene_values(row)
                if count >= len(keys) or old != original[count] or (old[0], old[1]) != keys[count]:
                    raise ValueError("Gene worksheet values differ from the incoming complete CSV")
                serialized = etree.tostring(row, encoding="utf-8", with_tail=False)
                add = "".join(gene_cell(f"{column(GENE_ORIGINAL_COLUMNS + 1 + i)}{number}", value,
                                        styles["count"] if spec["columns"][i]["kind"] == "count" else styles["number"])
                              for i, value in enumerate(added[keys[count]]))
                output.write(serialized[:-6] + add.encode() + b"</row>")
                count += 1
                continue
            output.write(etree.tostring(row, encoding="utf-8", with_tail=False))
        output.write(b"</sheetData>" + tail)
    if count != len(keys):
        raise ValueError("Gene worksheet row count differs from the incoming complete CSV")
    return {"rows": count, "columns": n_cols, "added_fields": names, "unavailable_added_fields": unavailable,
            "header_height_change": header_height, "note_row_height": note_height,
            "inherited_style_ids": styles, "final_column": last_col}, added, keys, original


def verify_gene(raw_old, new_path, csv_out, header, spec, added, keys, original, audit):
    """Stream incoming and staged worksheets together; every original cell must be unchanged."""
    names = [c["name"] for c in spec["columns"]]
    with Path(csv_out).open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != header + names:
            raise ValueError("Staged gene CSV header differs from the evidence contract")
        n = 0
        for row in reader:
            if n >= len(keys) or row[:GENE_ORIGINAL_COLUMNS] != original[n] or row[GENE_ORIGINAL_COLUMNS:] != added[keys[n]]:
                raise ValueError("Staged gene CSV differs from its incoming columns or artifact values")
            n += 1
        if n != len(keys):
            raise ValueError("Staged gene CSV row count changed")
    edits = {int(e["cell"][1:]): e for e in spec["note_edits"]}
    checked = 0
    with Path(new_path).open("rb") as stream:
        new_rows = iter_rows(stream)
        for old in iter_rows(io.BytesIO(raw_old)):
            number = int(old.get("r"))
            new = next(new_rows)
            if number == 12:
                if int(new.get("r")) != 11 or gene_values(new) != [spec["inserted_note_row"]["text"]]:
                    raise ValueError("Inserted gene note row differs from the bundle")
                new = next(new_rows)
            if int(new.get("r")) != number:
                raise ValueError("Gene worksheet row order changed")
            old_attrs, new_attrs = dict(old.attrib), dict(new.attrib)
            if number == 12 and audit["header_height_change"]:
                old_attrs["ht"] = audit["header_height_change"]["after"]
            if old_attrs != new_attrs:
                raise ValueError(f"Gene worksheet row {number} attributes changed")
            old_cells = old.findall(M + "c")
            new_cells = new.findall(M + "c")
            if number in edits:
                if gene_values(new) != [edits[number]["new"]] or new_cells[0].attrib != old_cells[0].attrib:
                    raise ValueError("Edited gene note differs from the bundle")
                continue
            if [etree.tostring(c, method="c14n") for c in old_cells] != [
                    etree.tostring(c, method="c14n") for c in new_cells[:len(old_cells)]]:
                raise ValueError(f"Original gene worksheet cells changed in row {number}")
            extra = gene_values(new)[len(old_cells):]
            if number == 12:
                if extra != [f"{c['header']}\n{c['name']}" for c in spec["columns"]]:
                    raise ValueError("Added gene header differs from the bundle")
            elif number >= GENE_DATA_START:
                key = tuple(gene_values(old)[:2])
                if key != keys[checked] or extra != added[key] or len(new_cells) != audit["columns"]:
                    raise ValueError("Added gene worksheet values differ from their artifacts")
                checked += 1
            elif extra:
                raise ValueError("A gene note row gained cells")
        if next(new_rows, None) is not None:
            raise ValueError("Staged gene worksheet has extra rows")
    if checked != len(keys):
        raise ValueError("Gene worksheet readback did not reach every evidence row")
    return {"rows_checked": checked, "original_thirty_columns_exact": True, "csv_rows_checked": n}


# ---------------------------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------------------------
def enrich_bundle(source, destination, *, gene_csv=GENE_CSV, expected_source_sha256=None,
                  expected_gene_csv_sha256=None, edit_bundle=BUNDLE, expected_bundle_sha256=BUNDLE_SHA256,
                  artifact_root=REPO, sheet_names=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    gene_csv, artifact_root = Path(gene_csv).resolve(), Path(artifact_root).resolve()
    if source == destination or not destination.is_relative_to(Path(ROOT) / ".scratchpad"):
        raise ValueError("Meta-review stage must write a separate workbook within project scratch")
    csv_out = destination.with_name(gene_csv.name)
    if destination.exists() or csv_out.exists():
        raise FileExistsError("Existing staged workbook or gene CSV is preserved")
    if csv_out == gene_csv:
        raise ValueError("Staged gene CSV must be separate from its incoming source")
    incoming, incoming_csv = sha(source), sha(gene_csv)
    if expected_source_sha256 is not None and incoming != expected_source_sha256:
        raise ValueError("Incoming workbook differs from the protected source pin")
    if expected_gene_csv_sha256 is not None and incoming_csv != expected_gene_csv_sha256:
        raise ValueError("Incoming gene CSV differs from the protected source pin")
    bundle = load_bundle(edit_bundle, expected_bundle_sha256)
    checked_values = verify_artifacts(bundle, artifact_root)
    summary = load_json(artifact_root / bundle["gene_consensus"]["check_sources"]["three_summary"])
    if summary["inputs"]["original"]["sha256"] != incoming_csv:
        raise ValueError("Three-method original consensus was computed from a different gene CSV")
    families = dict(FAMILIES)
    if sheet_names is not None:
        if set(sheet_names) != set(FAMILIES) or len(set(sheet_names.values())) != len(FAMILIES):
            raise ValueError("Meta-review stage requires nine distinct scientific-family destinations")
        families = dict(sheet_names)
    pins = {str(source): incoming, str(gene_csv): incoming_csv,
            str(Path(edit_bundle).resolve()): expected_bundle_sha256, str(Path(__file__).resolve()): sha(__file__)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    work = destination.parent / (destination.stem + "_work")
    work.mkdir(exist_ok=True)
    gene_sheet = work / "gene_sheet.xml"
    payloads, heights, plans, checks, print_changes = {}, {}, {}, {}, []
    try:
        with ZipFile(source) as before:
            sheets = resolve_sheets(before)
            paths = {s["name"]: s["part"] for s in sheets}
            scope = {s["name"]: i for i, s in enumerate(sheets)}
            old_parts = {info.filename: part_sha(before, info.filename) for info in before.infolist()}
            book = before.read("xl/workbook.xml")
            for family in SMALL:
                name, spec = families[family], bundle["families"][family]
                if not spec["cells"] and not spec["appended_blocks"]:
                    continue
                original = before.read(paths[name])
                tree = etree.fromstring(original)
                heights[name] = apply_cells(tree, spec["cells"])
                plans[name] = plan_blocks(tree, spec["appended_blocks"])
                append_planned(tree, plans[name])
                if plans[name]:
                    end = split(tree.find(M + "dimension").get("ref").split(":")[1])
                    book, change = print_area(book, name, scope[name], end)
                    print_changes.append(change)
                payloads[paths[name]] = serialize(original, tree)
            if print_changes:
                payloads["xl/workbook.xml"] = book
            gene_part = paths[families["gene_consensus"]]
            raw_gene = before.read(gene_part)
            with gene_csv.open(newline="") as stream:
                gene_header = next(csv.reader(stream))
            gene_audit, added, keys, original_rows = stage_gene(
                raw_gene, gene_csv, csv_out, gene_sheet, bundle["gene_consensus"], artifact_root)
            with ZipFile(destination, "w") as after:
                after.comment = before.comment
                for info in before.infolist():
                    if info.filename == gene_part:
                        with gene_sheet.open("rb") as reader, after.open(copy.copy(info), "w", force_zip64=True) as writer:
                            shutil.copyfileobj(reader, writer, 1024 * 1024)
                    elif info.filename in payloads:
                        after.writestr(copy.copy(info), payloads[info.filename])
                    else:
                        with before.open(info.filename) as reader, after.open(copy.copy(info), "w") as writer:
                            shutil.copyfileobj(reader, writer, 1024 * 1024)
        with ZipFile(source) as before, ZipFile(destination) as after:
            if before.namelist() != after.namelist() or before.comment != after.comment:
                raise ValueError("Workbook ZIP membership/order/comment changed")
            if after.testzip() is not None:
                raise ValueError("Staged workbook failed its CRC check")
            final_parts = {info.filename: part_sha(after, info.filename) for info in after.infolist()}
            changed = [n for n in old_parts if old_parts[n] != final_parts[n]]
            if set(changed) != set(payloads) | {gene_part}:
                raise ValueError("Unrelated workbook ZIP parts changed")
            for family in SMALL:
                name = families[family]
                if name in plans:
                    checks[name] = verify_small_sheet(before.read(paths[name]), after.read(paths[name]),
                                                      bundle["families"][family]["cells"], plans[name],
                                                      heights[name])
            with after.open(gene_part) as reader, gene_sheet.open("wb") as writer:
                shutil.copyfileobj(reader, writer, 1024 * 1024)
            checks[families["gene_consensus"]] = verify_gene(
                raw_gene, gene_sheet, csv_out, gene_header, bundle["gene_consensus"], added, keys,
                original_rows, gene_audit)
            edited_scopes = {str(scope[c["sheet"]]) for c in print_changes}

            def names(data):
                return [etree.tostring(n, method="c14n") for n in etree.fromstring(data).iter(M + "definedName")
                        if not (n.get("name") == "_xlnm.Print_Area" and n.get("localSheetId") in edited_scopes)]
            if names(before.read("xl/workbook.xml")) != names(after.read("xl/workbook.xml")):
                raise ValueError("Other table print/name metadata changed")
        if any(sha(p) != pin for p, pin in pins.items()):
            raise ValueError("Workbook, gene CSV, renderer or bundle changed during staging")
        verify_artifacts(bundle, artifact_root)
    except Exception:
        destination.unlink(missing_ok=True)
        csv_out.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    cell_changes = [{"sheet": families[f], **item} for f in SMALL for item in bundle["families"][f]["cells"]]
    gene_name = families["gene_consensus"]
    cell_changes += [{"sheet": gene_name, **item} for item in bundle["gene_consensus"]["note_edits"]]
    appended = {families[f]: [{"identity": p["identity"], "row": p["row"], "values": p["values"]}
                              for p in plans.get(families[f], [])] for f in SMALL if plans.get(families[f])}
    return {"status": "PASS", "incoming_sha256": incoming, "candidate_sha256": sha(destination),
            "candidate": str(destination), "incoming_gene_csv_sha256": incoming_csv,
            "candidate_gene_csv": str(csv_out), "candidate_gene_csv_sha256": sha(csv_out),
            "source_inputs": pins, "reviewed_source_bindings": bundle["source_pins_at_build"],
            "artifact_values_rechecked": checked_values,
            "changed_parts": changed, "part_sha256_before": old_parts, "part_sha256_after": final_parts,
            "scientific_family_destinations": families,
            "sanctioned_existing_cell_changes": cell_changes,
            "existing_cell_allowlist": [f"{c['sheet']}!{c['cell']}" for c in cell_changes],
            "appended_rows": appended, "row_height_changes": heights, "print_area_changes": print_changes,
            "gene_evidence": {**gene_audit, "inserted_note_row": 11, "readback": checks[gene_name]},
            "worksheet_readback": checks, "slots": slot_status_now(bundle, artifact_root),
            "old_cells_exact_except_allowlist": True, "all_nine_sheets_retained": True,
            "complete_S3_original_columns_exact": True, "complete_S3_gene_evidence_byte_exact": False,
            "unchanged_zip_parts_byte_exact": True,
            "scientific_models_scores_or_statistics_executed": False,
            "meta_review_bundle": {"path": str(Path(edit_bundle).resolve()), "sha256": expected_bundle_sha256}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=REPO / "docs/manuscript/supplementary_tables.xlsx")
    parser.add_argument("--gene-csv", type=Path, default=GENE_CSV)
    parser.add_argument("--output", type=Path, help="staged workbook path under .scratchpad/")
    parser.add_argument("--expected-workbook-sha256", default=PROTECTED_WORKBOOK_SHA256)
    parser.add_argument("--expected-gene-csv-sha256", default=PROTECTED_GENE_CSV_SHA256)
    parser.add_argument("--write-bundle", type=Path, help="compose the reviewed bundle and stop")
    args = parser.parse_args()
    if args.write_bundle:
        if sha(args.workbook) != args.expected_workbook_sha256 or sha(args.gene_csv) != args.expected_gene_csv_sha256:
            raise SystemExit("Incoming workbook or gene CSV differs from its protected pin")
        bundle = compose_bundle(args.workbook, gene_csv=args.gene_csv)
        args.write_bundle.write_text(json.dumps(bundle, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps({"bundle": str(args.write_bundle), "sha256": sha(args.write_bundle),
                          "slots": [(s["id"], s["status"]) for s in bundle["slots"]]}))
        return
    if args.output is None:
        raise SystemExit("--output is required unless --write-bundle")
    result = enrich_bundle(args.workbook, args.output, gene_csv=args.gene_csv,
                           expected_source_sha256=args.expected_workbook_sha256,
                           expected_gene_csv_sha256=args.expected_gene_csv_sha256)
    args.output.with_suffix(".meta_review_readback.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "candidate": result["candidate"],
                      "sha256": result["candidate_sha256"], "gene_csv": result["candidate_gene_csv"],
                      "gene_csv_sha256": result["candidate_gene_csv_sha256"],
                      "changed_parts": result["changed_parts"],
                      "cell_changes": len(result["sanctioned_existing_cell_changes"]),
                      "appended_rows": {s: len(v) for s, v in result["appended_rows"].items()},
                      "slots": result["slots"]}))


if __name__ == "__main__":
    main()
