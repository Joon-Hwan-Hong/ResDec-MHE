"""Supplementary Table S5: multi-definition operationalization audit (honest caveat).

This workbook documents a demoted, honest-caveat analysis. The original
cross-splitter consistency (1.00) and the 18-combo RRA "operationalization-robust"
framing were found to be structural artifacts and were dropped from the main text
(design rev3 decisions, 2026-06-10). This table presents the audit transparently
and carries the structural caveat verbatim in intent. It does not re-assert the
dropped robustness claim. The substrate claim rests on the moderation-only
consensus plus external replication, not on cross-definition counting or the
across-definition RRA permutation.

It assembles a single multi-sheet workbook from existing audit outputs with no
analysis or model recompute. Every cell traces to a named primary file, and each
sheet carries a source_file provenance column. The only arithmetic is selecting,
filtering, sorting, rounding, and the trivial counting and median or min and max
summaries that the draft already defines (significant-call counts per aggregator,
median off-diagonal Spearman per definition).

Sheets:
  1. Aggregator comparison   per-aggregator significant-call counts across all
                             (cell type, gene) calls, plus the clip-floor
                             saturation count and the across-definition
                             permutation empirical p. Only RRA discriminates. Of
                             the other five, four sit at the 1e-299 clip floor and
                             EBM fails by null underflow.
  2. Splitter recontrast     per subject-definition (and per recontrast method
                             variant), the resilient and vulnerable counts and
                             the significant cell-type and pair counts.
  3. Cross-definition pairwise   per (splitter, target), the concordance summary
                             of the per-method Spearman matrix and the RRHO
                             overlap, summarized compactly rather than dumped raw.
  4. Caveat                  the structural-consistency caveat, verbatim in
                             intent (design rev3 Appendix robustness audit).

Inputs (read-only, no recompute):
  outputs/canonical/cogn_residual/resilience_operationalization/cross_method_consensus_audit/aggregator/per_gene/{rra,cct,ebm,hmp,mcm,minp}_consensus.parquet
  outputs/canonical/cogn_residual/resilience_operationalization/cross_method_consensus_audit/permutation_null/{splitter}_{target}/summary.json
  outputs/canonical/cogn_residual/resilience_operationalization/cross_method_consensus_audit/pairwise_correlation/spearman_{splitter}_{target}.csv
  outputs/canonical/cogn_residual/resilience_operationalization/cross_method_consensus_audit/pairwise_correlation/rrho_{splitter}_{target}.csv
  outputs/canonical/cogn_residual/resilience_operationalization/subject_definition_recontrast/summary.json

Output:
  outputs/canonical/manuscript_figures/tables/Table_S5.xlsx

Style: pandas.ExcelWriter(engine="openpyxl"), one df.to_excel per sheet with the
header row frozen. No em dashes or en dashes in any sheet name, header, cell, or
note (hyphens only in compound words, "to" for ranges). Sheet names are at most
31 characters. pathlib for all paths. The builder confirms every column and JSON
key on read and stops with an assertion if a named field is missing or a value
disagrees with the anchor checks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter

_ROOT = Path(__file__).resolve().parents[3]
_AUDIT = (
    _ROOT
    / "outputs"
    / "canonical"
    / "cogn_residual"
    / "resilience_operationalization"
    / "cross_method_consensus_audit"
)
_AGG_DIR = _AUDIT / "aggregator" / "per_gene"
_PERM_DIR = _AUDIT / "permutation_null"
_PAIR_DIR = _AUDIT / "pairwise_correlation"
_RECONTRAST_SUMMARY = (
    _ROOT
    / "outputs"
    / "canonical"
    / "cogn_residual"
    / "resilience_operationalization"
    / "subject_definition_recontrast"
    / "summary.json"
)

_OUT_DIR = _ROOT / "outputs" / "canonical" / "manuscript_figures" / "tables"
_OUT_PATH = _OUT_DIR / "Table_S5.xlsx"

# Sheet names (Excel limit 31 chars). Verified at runtime.
SHEET_AGG = "Aggregator comparison"
SHEET_RECONTRAST = "Splitter recontrast"
SHEET_PAIRWISE = "Cross-definition pairwise"
SHEET_CAVEAT = "Caveat"

# The six p-value aggregators, with RRA first (the only discriminating one).
AGGREGATORS = ["rra", "cct", "ebm", "hmp", "mcm", "minp"]

# The six subject-definitions (splitters) and the three model targets.
SPLITTERS = ["BOCANCEA", "CANRES", "CEM_BOC", "CEM_LOOSE", "CEM_STRICT", "RAW"]
TARGETS = ["canonical", "gpath_only", "multi_axis"]

# The aggregator p-values are clipped near 1e-299 to avoid underflow. Any value
# at or below this floor indicates the aggregator has saturated (cannot rank).
CLIP_FLOOR = 1e-299
Q_SIG_THRESHOLD = 0.05

PROVENANCE_REL = (
    "outputs/canonical/cogn_residual/resilience_operationalization/"
    "cross_method_consensus_audit"
)
PROVENANCE_RECONTRAST_REL = (
    "outputs/canonical/cogn_residual/resilience_operationalization/"
    "subject_definition_recontrast/summary.json"
)

# Anchor checks (must hold against the source files).
# RRA is the only aggregator whose pooled p-distribution has no clip-floor
# saturation, and the only one whose across-definition permutation empirical p
# is below 1.0 in every (splitter, target) cell. The other five fail to
# discriminate, by two distinct mechanisms: four (CCT, HMP, MCM, MinP) sit at the
# 1e-299 clip floor for both real and shuffled data, and EBM underflows further
# under the null than for the real data. Both yield an empirical p of 1.0.
ANCHOR_RRA_CLIP_COUNT = 0
ANCHOR_NONSAT_AGG = "rra"
ANCHOR_PERM_RRA_EMP_P_MAX = 0.05  # RRA empirical p stays well below 1.0 (1/51 or 2/51)
ANCHOR_PERM_OTHER_EMP_P = 1.0  # every non-RRA aggregator returns 1.0 in all cells
# The four aggregators that fail specifically by clip-floor saturation.
CLIP_SATURATING_AGGS = {"CCT", "HMP", "MCM", "MINP"}


def _require(condition: bool, message: str) -> None:
    """Stop with a clear research-integrity message on any anchor or key failure."""
    if not condition:
        raise AssertionError(f"STOP (source mismatch): {message}")


def _no_dashes(text: str) -> str:
    """Guard against em dashes and en dashes slipping into any rendered string."""
    _require("—" not in text, f"em dash present in: {text!r}")
    _require("–" not in text, f"en dash present in: {text!r}")
    return text


def _build_aggregator_comparison() -> pd.DataFrame:
    """Sheet 1: per-aggregator significant-call counts plus clip-floor saturation.

    For each of the six aggregators, count over all (splitter, target,
    cell type, gene) calls: total calls, strict-significant calls, calls with
    Storey q below 0.05, and calls whose p value sits at or below the 1e-299 clip
    floor (the saturation indicator). The minimum and median p summarize the
    distribution. The across-definition permutation empirical p (min and max over
    the 18 cells) is appended from the permutation_null summaries. Discrimination
    is judged by that permutation test, the one criterion that applies to all six
    aggregators: only RRA has an empirical p below 1.0. A nondiscrimination_mode
    column records how each non-RRA aggregator fails, either clip-floor saturation
    (CCT, HMP, MCM, MinP) or null underflow below the real consensus (EBM).
    """
    # Pre-read the permutation empirical p per aggregator across all 18 cells.
    emp_p: dict[str, list[float]] = {agg: [] for agg in AGGREGATORS}
    for splitter in SPLITTERS:
        for target in TARGETS:
            summ_path = _PERM_DIR / f"{splitter}_{target}" / "summary.json"
            _require(summ_path.exists(), f"missing permutation summary {summ_path}")
            with summ_path.open() as fh:
                summ = json.load(fh)
            for agg in AGGREGATORS:
                key = f"{agg}_emp_p"
                _require(key in summ, f"permutation summary {summ_path} missing {key!r}")
                emp_p[agg].append(float(summ[key]))

    rows = []
    for agg in AGGREGATORS:
        path = _AGG_DIR / f"{agg}_consensus.parquet"
        _require(path.exists(), f"missing aggregator file {path}")
        pcol = f"{agg}_p"
        qcol = f"{agg}_q_storey"
        scol = f"{agg}_strict_sig"
        df = pd.read_parquet(path, columns=["splitter", "model_target", pcol, qcol, scol])
        for col in (pcol, qcol, scol):
            _require(col in df.columns, f"{path.name} missing column {col!r}")
        # Confirm the call grid is the expected 18 cells of 148335 calls.
        n_cells = df.groupby(["splitter", "model_target"]).ngroups
        _require(n_cells == 18, f"{path.name} has {n_cells} (splitter, target) cells, expected 18")
        p = df[pcol].to_numpy(dtype=float)
        emp = emp_p[agg]
        n_clip = int((p <= CLIP_FLOOR).sum())
        # Discrimination is judged by the across-definition permutation test, the
        # one criterion that applies to all six aggregators. An aggregator
        # discriminates only if its empirical p is below 1.0 in every cell, that
        # is its real consensus is more extreme than the shuffled nulls.
        discriminates = max(emp) < 1.0
        if discriminates:
            mode = "discriminates (real beats shuffled null)"
        elif n_clip > 0:
            mode = "no discrimination, clip-floor saturation"
        else:
            mode = "no discrimination, null underflows below real"
        rows.append(
            {
                "aggregator": agg.upper(),
                "n_calls_total": int(len(df)),
                "n_strict_sig": int(df[scol].sum()),
                "n_q_storey_lt_0.05": int((df[qcol] < Q_SIG_THRESHOLD).sum()),
                "n_p_at_clip_floor": n_clip,
                "min_p": float(np.nanmin(p)),
                "median_p": float(np.nanmedian(p)),
                "perm_emp_p_min": float(min(emp)),
                "perm_emp_p_max": float(max(emp)),
                "discriminates": discriminates,
                "nondiscrimination_mode": _no_dashes(mode),
            }
        )
    df = pd.DataFrame(rows)
    # RRA leads (the only discriminating aggregator), then by saturation severity.
    df = df.sort_values(["discriminates", "n_p_at_clip_floor"], ascending=[False, True])
    df = df.reset_index(drop=True)
    df["source_file"] = (
        f"{PROVENANCE_REL}/aggregator/per_gene/<agg>_consensus.parquet, "
        f"{PROVENANCE_REL}/permutation_null/<splitter>_<target>/summary.json"
    )
    return df


def _build_splitter_recontrast() -> pd.DataFrame:
    """Sheet 2: per subject-definition recontrast outcomes from the summary.json.

    One row per (splitter, recontrast npz method, sub-result key), reporting the
    resilient and vulnerable subject counts and the significant cell-type and pair
    counts. This preserves the per-method detail without reading the raw per-cell
    importance files. The summary.json is the authoritative aggregation of the
    per-definition recontrast runs.
    """
    _require(_RECONTRAST_SUMMARY.exists(), f"missing recontrast summary {_RECONTRAST_SUMMARY}")
    with _RECONTRAST_SUMMARY.open() as fh:
        summary = json.load(fh)
    for key in ("n_cohort", "splitters"):
        _require(key in summary, f"recontrast summary missing key {key!r}")
    splitters = summary["splitters"]
    for name in SPLITTERS:
        _require(name in splitters, f"recontrast summary missing splitter {name!r}")

    rows = []
    for name in SPLITTERS:
        block = splitters[name]
        for key in ("n_resilient", "n_vulnerable", "per_npz"):
            _require(key in block, f"recontrast splitter {name!r} missing key {key!r}")
        for npz_key, npz_block in block["per_npz"].items():
            _require(
                "sub_results" in npz_block,
                f"recontrast {name}/{npz_key} missing sub_results",
            )
            for sub_key, sub in npz_block["sub_results"].items():
                rows.append(
                    {
                        "splitter": name,
                        "recontrast_method": npz_key,
                        "sub_result": sub_key,
                        "n_resilient": block["n_resilient"],
                        "n_vulnerable": block["n_vulnerable"],
                        "n_sig_ct_padj_lt_005": sub.get("n_sig_ct_padj_lt_005"),
                        "n_sig_pairs_padj_lt_005": sub.get("n_sig_pairs_padj_lt_005"),
                        "n_sig_pairs_deseq2_padj_lt_005": sub.get(
                            "n_sig_pairs_dge_deseq2_padj_lt_005"
                        ),
                        "mean_wasserstein_per_ct": sub.get("mean_wasserstein_per_ct"),
                    }
                )
    df = pd.DataFrame(rows)
    _require(not df.empty, "recontrast produced no rows")
    df = df.sort_values(["splitter", "recontrast_method", "sub_result"]).reset_index(drop=True)
    df["source_file"] = f"{PROVENANCE_RECONTRAST_REL} (splitters.<splitter>.per_npz)"
    return df


def _summarize_spearman(path: Path) -> dict[str, object]:
    """Compact concordance summary of one per-method Spearman matrix.

    The matrix is method by method (square, with a unit diagonal). The off-diagonal
    upper-triangle entries summarize how concordant the methods are with each other
    under this subject-definition and target. A perfect off-diagonal value of 1.0
    flags the known duplicate attribution pair (gene_attention_gate_ct and _hgt),
    which is one source of the structural multi-method agreement.
    """
    mat = pd.read_csv(path, index_col=0)
    _require(mat.shape[0] == mat.shape[1], f"{path.name} is not square ({mat.shape})")
    methods = list(mat.index)
    _require(list(mat.columns) == methods, f"{path.name} row and column labels differ")
    arr = mat.to_numpy(dtype=float)
    iu = np.triu_indices_from(arr, k=1)
    off = arr[iu]
    has_dup = bool(np.nanmax(off) >= 0.999) if off.size else False
    return {
        "n_methods": int(len(methods)),
        "n_method_pairs": int(off.size),
        "spearman_off_diag_median": float(np.nanmedian(off)) if off.size else np.nan,
        "spearman_off_diag_mean": float(np.nanmean(off)) if off.size else np.nan,
        "spearman_off_diag_min": float(np.nanmin(off)) if off.size else np.nan,
        "spearman_off_diag_max": float(np.nanmax(off)) if off.size else np.nan,
        "has_rho_1_duplicate_pair": has_dup,
    }


def _summarize_rrho(path: Path) -> dict[str, object]:
    """Compact overlap summary of one RRHO table (method pairs by rank thresholds)."""
    rr = pd.read_csv(path)
    expected = ["method_a", "method_b", "k_a", "k_b", "overlap", "neg_log10_sf"]
    _require(list(rr.columns) == expected, f"{path.name} columns {list(rr.columns)} != {expected}")
    sf = rr["neg_log10_sf"].to_numpy(dtype=float)
    return {
        "rrho_n_rows": int(len(rr)),
        "rrho_neg_log10_sf_median": float(np.nanmedian(sf)) if sf.size else np.nan,
        "rrho_neg_log10_sf_max": float(np.nanmax(sf)) if sf.size else np.nan,
    }


def _build_cross_definition_pairwise() -> pd.DataFrame:
    """Sheet 3: per (splitter, target) concordance summary of Spearman and RRHO.

    Each of the 18 (splitter, target) files is summarized to a single row, so the
    inter-method concordance is shown compactly rather than dumping all 36 raw
    matrices. The near-zero median off-diagonal Spearman documents that the
    methods are largely orthogonal, except for the flagged duplicate attribution
    pair, which is why the original cross-definition agreement was structural.
    """
    rows = []
    for splitter in SPLITTERS:
        for target in TARGETS:
            sp_path = _PAIR_DIR / f"spearman_{splitter}_{target}.csv"
            rr_path = _PAIR_DIR / f"rrho_{splitter}_{target}.csv"
            _require(sp_path.exists(), f"missing spearman file {sp_path}")
            _require(rr_path.exists(), f"missing rrho file {rr_path}")
            row: dict[str, object] = {"splitter": splitter, "model_target": target}
            row.update(_summarize_spearman(sp_path))
            row.update(_summarize_rrho(rr_path))
            rows.append(row)
    df = pd.DataFrame(rows)
    df = df.sort_values(["model_target", "splitter"]).reset_index(drop=True)
    df["source_file"] = (
        f"{PROVENANCE_REL}/pairwise_correlation/"
        f"spearman_<splitter>_<target>.csv, rrho_<splitter>_<target>.csv"
    )
    return df


def _build_caveat() -> pd.DataFrame:
    """Sheet 4: the structural-consistency caveat, verbatim in intent.

    The text carries the design rev3 Appendix robustness-audit conclusions. The
    cohort-inference (Tier-A) methods are splitter-invariant (byte-identical across
    the six subject-definitions), and the Cauchy combination test (CCT) is OR
    floored (dominated by its smallest input), so any cell significant in the
    cohort analysis is counted consistent across definitions by construction.
    The cross-splitter consistency of 1.00 is therefore structural, not six
    independent replications. The substrate claim rests on the moderation-only
    consensus plus external replication, not on cross-definition counting or the
    across-definition RRA permutation.
    """
    rows = [
        {
            "topic": "Status of this audit",
            "statement": _no_dashes(
                "This workbook documents a demoted analysis. The original "
                "cross-splitter consistency (1.00) and the 18-combo RRA "
                "operationalization-robust framing were found to be structural "
                "artifacts and were dropped from the main text. This table is "
                "presented for transparency. It does not re-assert the dropped "
                "robustness claim."
            ),
        },
        {
            "topic": "Cross-splitter consistency is structural",
            "statement": _no_dashes(
                "The cross_splitter_consistency value of 1.00 is structural. The "
                "cohort-inference (Tier-A) methods are splitter-invariant, that is "
                "byte-identical across all six subject-definitions, so they cannot "
                "vary by definition. The Cauchy combination test (CCT) is OR "
                "floored, meaning it is dominated by its smallest input p value. "
                "Together these mean that any cell that is significant in the "
                "cohort analysis is counted consistent across definitions by "
                "construction. A consistency of 1.00 is therefore guaranteed even "
                "when the splitter-specific term is null (for example CANRES "
                "p = 0.547 for PDE10A). It is not six independent replications."
            ),
        },
        {
            "topic": "Across-definition RRA permutation was demoted",
            "statement": _no_dashes(
                "The original across-definition RRA result (17 of 18 cells at the "
                "1/51 floor, read as operationalization-robust) was dropped. The "
                "floor is driven by a correlated attribution cluster that includes "
                "a Spearman 1.00 duplicate pair (gene_attention_gate_ct and "
                "gene_attention_gate_hgt). The cohort-inference-only variant is "
                "2 of 51. The 18 combinations share one splitter-invariant "
                "backbone (dependent, not independent), and the permutation null "
                "relabels methods versus cells rather than providing a false "
                "discovery control for the subject contrast."
            ),
        },
        {
            "topic": "What the aggregator comparison still shows",
            "statement": _no_dashes(
                "The one narrow valid point retained from this audit is that among "
                "the six p-value aggregators, only RRA discriminates, judged by the "
                "across-definition permutation test (RRA empirical p below 1.0 in "
                "every cell, the other five at exactly 1.0). Four of the other five "
                "(CCT, HMP, MCM, MinP) sit at the 1e-299 clip floor for both real "
                "and shuffled data. EBM fails differently, its combined p "
                "underflows further under the null than for the real data. All five "
                "therefore cannot rank cells. See the Aggregator comparison sheet."
            ),
        },
        {
            "topic": "Where the substrate claim actually rests",
            "statement": _no_dashes(
                "The cell-type substrate claim rests on the moderation-only "
                "consensus (four near-orthogonal effect-modification methods "
                "aggregated by RRA, with a calibrated permutation null) plus "
                "external replication. It does not rest on cross-definition "
                "counting or on the across-definition RRA permutation."
            ),
        },
        {
            "topic": "Source",
            "statement": _no_dashes(
                "docs/plans/2026-06-10-resilience-results-design-rev3.md Appendix, "
                "robustness audit (2026-06-10)."
            ),
        },
    ]
    df = pd.DataFrame(rows, columns=["topic", "statement"])
    df["source_file"] = (
        "docs/plans/2026-06-10-resilience-results-design-rev3.md (Appendix robustness audit)"
    )
    return df


def _check_sheet_text(name: str, df: pd.DataFrame) -> None:
    """Guard sheet name length and scan every string cell for em or en dashes."""
    _no_dashes(name)
    _require(len(name) <= 31, f"sheet name {name!r} exceeds 31 chars ({len(name)})")
    for col in df.columns:
        _no_dashes(str(col))
        if df[col].dtype == object:
            for val in df[col].dropna().tolist():
                if isinstance(val, str):
                    _no_dashes(val)


def _verify_anchors(agg: pd.DataFrame, pairwise: pd.DataFrame) -> None:
    """Hard stop unless the discrimination anchors hold against the sources."""
    # RRA has zero clip-floor calls and is flagged as the only discriminating one.
    rra_row = agg.loc[agg["aggregator"] == ANCHOR_NONSAT_AGG.upper()]
    _require(len(rra_row) == 1, "RRA row not uniquely present in aggregator sheet")
    _require(
        int(rra_row["n_p_at_clip_floor"].iloc[0]) == ANCHOR_RRA_CLIP_COUNT,
        f"RRA n_p_at_clip_floor {int(rra_row['n_p_at_clip_floor'].iloc[0])} != {ANCHOR_RRA_CLIP_COUNT}",
    )
    _require(
        bool(rra_row["discriminates"].iloc[0]) is True,
        "RRA is not flagged as discriminating",
    )
    _require(
        float(rra_row["perm_emp_p_max"].iloc[0]) <= ANCHOR_PERM_RRA_EMP_P_MAX,
        f"RRA perm_emp_p_max {float(rra_row['perm_emp_p_max'].iloc[0])} exceeds {ANCHOR_PERM_RRA_EMP_P_MAX}",
    )
    # Every non-RRA aggregator fails the permutation discrimination test (the
    # universal criterion): empirical p is 1.0 in every cell, so none discriminate.
    others = agg.loc[agg["aggregator"] != ANCHOR_NONSAT_AGG.upper()]
    _require(len(others) == 5, f"expected 5 non-RRA aggregators, got {len(others)}")
    _require(
        bool((others["discriminates"] == False).all()),  # noqa: E712 (explicit False compare)
        "a non-RRA aggregator was flagged as discriminating",
    )
    _require(
        bool((others["perm_emp_p_min"] == ANCHOR_PERM_OTHER_EMP_P).all())
        and bool((others["perm_emp_p_max"] == ANCHOR_PERM_OTHER_EMP_P).all()),
        "a non-RRA aggregator has a permutation empirical p below 1.0",
    )
    # The four clip-saturating aggregators (CCT, HMP, MCM, MinP) sit at the
    # 1e-299 floor. EBM is the exception: it fails by null underflow, not by clip
    # saturation, so it is verified separately rather than forced to saturate.
    clip_rows = others.loc[others["aggregator"].isin(CLIP_SATURATING_AGGS)]
    _require(
        len(clip_rows) == len(CLIP_SATURATING_AGGS),
        f"expected {len(CLIP_SATURATING_AGGS)} clip-saturating aggregators, got {len(clip_rows)}",
    )
    _require(
        bool((clip_rows["n_p_at_clip_floor"] > 0).all()),
        "a clip-saturating aggregator (CCT, HMP, MCM, MinP) has no clip-floor saturation",
    )

    # The pairwise sheet must cover all 18 (splitter, target) cells and flag the
    # duplicate attribution pair on the canonical target (where it is present).
    _require(len(pairwise) == 18, f"pairwise sheet has {len(pairwise)} rows, expected 18")
    canon = pairwise.loc[pairwise["model_target"] == "canonical"]
    _require(
        bool(canon["has_rho_1_duplicate_pair"].all()),
        "canonical-target pairwise rows do not all flag the duplicate attribution pair",
    )


def _write_workbook(sheets: dict[str, pd.DataFrame]) -> None:
    """Write all sheets to one workbook, freeze the header row, autosize columns."""
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(_OUT_PATH, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            for idx, col in enumerate(df.columns, start=1):
                header_len = len(str(col))
                body = df[col].dropna().astype(str)
                body_len = int(body.map(len).max()) if not body.empty else 0
                width = min(max(header_len, body_len) + 2, 100)
                ws.column_dimensions[get_column_letter(idx)].width = width


def _smoke_check(sheets: dict[str, pd.DataFrame]) -> None:
    """Reopen the workbook, assert sheets present and non-empty, re-check anchors."""
    book = pd.read_excel(_OUT_PATH, sheet_name=None)
    for name, df in sheets.items():
        _require(name in book, f"sheet {name!r} absent after reopen")
        _require(not book[name].empty, f"sheet {name!r} empty after reopen")
        _require(
            book[name].shape[0] == df.shape[0],
            f"sheet {name!r} row count changed on reopen "
            f"({book[name].shape[0]} != {df.shape[0]})",
        )

    # Re-assert the discrimination anchor from the reopened aggregator sheet.
    agg = book[SHEET_AGG]
    rra_row = agg.loc[agg["aggregator"] == "RRA"]
    _require(len(rra_row) == 1, "reopened aggregator sheet missing RRA row")
    _require(
        int(rra_row["n_p_at_clip_floor"].iloc[0]) == ANCHOR_RRA_CLIP_COUNT,
        "reopened RRA clip-floor anchor mismatch",
    )
    _require(
        bool(rra_row["discriminates"].iloc[0]) is True,
        "reopened RRA is not flagged as discriminating",
    )
    others = agg.loc[agg["aggregator"] != "RRA"]
    _require(
        bool((others["discriminates"] == False).all()),  # noqa: E712 (explicit False compare)
        "reopened non-RRA aggregator was flagged as discriminating",
    )
    clip_rows = others.loc[others["aggregator"].isin(CLIP_SATURATING_AGGS)]
    _require(
        bool((clip_rows["n_p_at_clip_floor"] > 0).all()),
        "reopened clip-saturating aggregators are not all at the floor",
    )

    # Confirm the caveat sheet carries the structural-consistency statement.
    caveat = book[SHEET_CAVEAT]
    joined = " ".join(str(v) for v in caveat["statement"].tolist())
    _require("structural" in joined, "caveat sheet does not state the consistency is structural")
    _require("1.00" in joined, "caveat sheet does not reference the 1.00 consistency value")

    print("Smoke check passed. Workbook:", _OUT_PATH)
    print("Sheets (name: shape):")
    for name in sheets:
        print(f"  {name!r}: {book[name].shape}")


def main() -> None:
    agg = _build_aggregator_comparison()
    recontrast = _build_splitter_recontrast()
    pairwise = _build_cross_definition_pairwise()
    caveat = _build_caveat()

    _verify_anchors(agg, pairwise)

    sheets = {
        SHEET_AGG: agg,
        SHEET_RECONTRAST: recontrast,
        SHEET_PAIRWISE: pairwise,
        SHEET_CAVEAT: caveat,
    }

    for name, df in sheets.items():
        _check_sheet_text(name, df)
        _require(not df.empty, f"sheet {name!r} is empty before write")

    _write_workbook(sheets)
    _smoke_check(sheets)

    print("\nAnchor verification (source values):")
    rra_row = agg.loc[agg["aggregator"] == "RRA"].iloc[0]
    print(
        f"  RRA: n_p_at_clip_floor={int(rra_row['n_p_at_clip_floor'])}, "
        f"min_p={rra_row['min_p']:.3e}, perm_emp_p in "
        f"[{rra_row['perm_emp_p_min']:.4f}, {rra_row['perm_emp_p_max']:.4f}], "
        f"discriminates={bool(rra_row['discriminates'])} OK"
    )
    for _, r in agg.loc[agg["aggregator"] != "RRA"].iterrows():
        print(
            f"  {r['aggregator']}: n_p_at_clip_floor={int(r['n_p_at_clip_floor'])}, "
            f"perm_emp_p_min={r['perm_emp_p_min']:.2f}, discriminates={bool(r['discriminates'])}, "
            f"mode={r['nondiscrimination_mode']!r} OK"
        )
    print("  Caveat sheet states cross_splitter consistency of 1.00 is structural OK")


if __name__ == "__main__":
    main()
