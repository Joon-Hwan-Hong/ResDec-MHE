"""Supplementary Table S3: moderation-only consensus (resilience substrate).

This is the manuscript's headline-substrate supplementary table. It assembles a
single multi-sheet workbook from the moderation-only consensus outputs, with no
analysis or model recompute. Every cell traces to one of three named primary
files, and each sheet carries a source_file provenance column. The only
arithmetic is selecting, filtering, sorting, and rounding values that already
exist in the source files.

Sheets:
  1. Per-CT localization      all 31 cell types, sorted by rra_rank.
  2. Per-method breakdown     per-method significant-gene counts and the
                              n_methods_sig histogram for the three focal
                              cortical cell types.
  3. Top consensus pairs      the leading (cell type, gene) pairs by RRA p, with
                              the per-method p values.
  4. Sig gene lists           per-gene rows with rra_q_storey < 0.10 (the gene
                              list backing the per-CT n_sig_rra_q counts).
  5. mmd corroboration        the independent per-CT MMD permutation ranking and
                              the focal cell-type ranks.
  6. Calibrated null + excl   the scoped RRA permutation null, the two excluded
                              uninformative methods, and the honest coverage
                              caveat.

Inputs (read-only, no recompute):
  outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus/per_ct_localization.csv
  outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus/per_gene_consensus.csv
  outputs/canonical/cogn_residual/resilience_operationalization/moderation_only_consensus/summary.json

Output:
  outputs/canonical/manuscript_figures/tables/Table_S3.xlsx

Style: pandas.ExcelWriter(engine="openpyxl"), one df.to_excel per sheet with the
header row frozen. No em dashes or en dashes in any sheet name, header, cell, or
note (hyphens only in compound words; "to" for ranges). Sheet names are at most
31 characters. pathlib for all paths. The builder confirms every JSON key and
CSV column on read and stops with an assertion if a named field is missing or a
value disagrees with the anchor numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from openpyxl.utils import get_column_letter

_ROOT = Path(__file__).resolve().parents[3]
_SRC = (
    _ROOT
    / "outputs"
    / "canonical"
    / "cogn_residual"
    / "resilience_operationalization"
    / "moderation_only_consensus"
)
_PER_CT_CSV = _SRC / "per_ct_localization.csv"
_PER_GENE_CSV = _SRC / "per_gene_consensus.csv"
_SUMMARY_JSON = _SRC / "summary.json"

_OUT_DIR = _ROOT / "outputs" / "canonical" / "manuscript_figures" / "tables"
_OUT_PATH = _OUT_DIR / "Table_S3.xlsx"

# Sheet names (Excel limit 31 chars). Verified at runtime.
SHEET_LOCALIZATION = "Per-CT localization"
SHEET_PER_METHOD = "Per-method breakdown"
SHEET_TOP_PAIRS = "Top consensus pairs"
SHEET_GENE_LISTS = "Sig gene lists"
SHEET_MMD = "mmd corroboration"
SHEET_NULL = "Calibrated null + exclusions"

# The four moderation methods that enter the consensus, in design-doc order.
CONSENSUS_METHODS = [
    "gcm_independence",
    "formal_mediation",
    "interaction_term_de",
    "quantile_regression",
]
# The two methods excluded as uninformative (not the predictive-attribution or
# the separately-reported MMD entries, which are excluded for other reasons).
UNINFORMATIVE_EXCLUDED = ["causal_forest", "bayesian_hierarchical"]

GENE_LIST_Q_THRESHOLD = 0.10

# Anchor numbers (must match the source files exactly, to the stated precision).
ANCHOR_CT = {
    "Deep-layer intratelencephalic": (1, 225),
    "MGE interneuron": (2, 164),
    "Deep-layer corticothalamic and 6b": (3, 137),
    "Upper-layer intratelencephalic": (4, 128),
    "CGE interneuron": (5, 67),
    "Splatter": (21, 0),
}
ANCHOR_REAL_RRA_MIN_P = 3.650143393131584e-07
ANCHOR_NULL_MEAN_APPROX = 1.19e-05
ANCHOR_RRA_EMPIRICAL_P = 0.0196078431372549

PROVENANCE_REL = (
    "outputs/canonical/cogn_residual/resilience_operationalization/"
    "moderation_only_consensus"
)


def _require(condition: bool, message: str) -> None:
    """Stop with a clear research-integrity message on any anchor or key failure."""
    if not condition:
        raise AssertionError(f"STOP (source mismatch): {message}")


def _no_dashes(text: str) -> str:
    """Guard against em dashes and en dashes slipping into any rendered string."""
    _require("—" not in text, f"em dash present in: {text!r}")
    _require("–" not in text, f"en dash present in: {text!r}")
    return text


def _load_sources() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the three primary files and confirm every column and key on read."""
    for path in (_PER_CT_CSV, _PER_GENE_CSV, _SUMMARY_JSON):
        _require(path.exists(), f"missing source file {path}")

    per_ct = pd.read_csv(_PER_CT_CSV)
    expected_ct_cols = [
        "cell_type",
        "n_genes",
        "n_sig_rra_q",
        "n_sig_cct_q",
        "min_rra_p",
        "min_cct_p",
        "min_rra_q_storey",
        "min_cct_q_storey",
        "rra_rank",
    ]
    _require(
        list(per_ct.columns) == expected_ct_cols,
        f"per_ct_localization columns {list(per_ct.columns)} != {expected_ct_cols}",
    )
    _require(per_ct.shape[0] == 31, f"per_ct_localization has {per_ct.shape[0]} rows, expected 31")

    per_gene = pd.read_csv(_PER_GENE_CSV)
    expected_gene_cols = [
        "cell_type",
        "gene",
        "n_methods_used",
        "p_gcm_independence",
        "p_formal_mediation",
        "p_interaction_term_de",
        "p_quantile_regression",
        "n_methods_sig",
        "rra_p",
        "rra_q_storey",
        "cct_p",
        "cct_q_storey",
    ]
    _require(
        list(per_gene.columns) == expected_gene_cols,
        f"per_gene_consensus columns {list(per_gene.columns)} != {expected_gene_cols}",
    )

    with _SUMMARY_JSON.open() as fh:
        summary = json.load(fh)
    for key in (
        "moderation_methods",
        "excluded_methods",
        "scoped_rra_null",
        "mmd_permutation_per_ct",
        "per_method_breakdown",
    ):
        _require(key in summary, f"summary.json missing key {key!r}")
    _require(
        summary["moderation_methods"] == CONSENSUS_METHODS,
        f"summary moderation_methods {summary['moderation_methods']} != {CONSENSUS_METHODS}",
    )
    pmb = summary["per_method_breakdown"]
    for key in ("focal_cell_types", "top_consensus_pairs_by_rra_p"):
        _require(key in pmb, f"per_method_breakdown missing key {key!r}")
    mmd = summary["mmd_permutation_per_ct"]
    for key in ("top_n", "focal_cell_type_ranks"):
        _require(key in mmd, f"mmd_permutation_per_ct missing key {key!r}")
    for method in UNINFORMATIVE_EXCLUDED:
        _require(
            method in summary["excluded_methods"],
            f"excluded_methods missing {method!r}",
        )

    return per_ct, per_gene, summary


def _verify_anchors(per_ct: pd.DataFrame, per_gene: pd.DataFrame, summary: dict) -> None:
    """Hard stop unless the per-CT, null, and gene-list anchors match the sources."""
    for name, (rank, n_sig) in ANCHOR_CT.items():
        row = per_ct.loc[per_ct["cell_type"] == name]
        _require(len(row) == 1, f"cell type {name!r} not uniquely present ({len(row)} rows)")
        got_rank = int(row["rra_rank"].iloc[0])
        got_n = int(row["n_sig_rra_q"].iloc[0])
        _require(got_rank == rank, f"{name} rra_rank {got_rank} != {rank}")
        _require(got_n == n_sig, f"{name} n_sig_rra_q {got_n} != {n_sig}")

    null = summary["scoped_rra_null"]
    _require(
        null["real_rra_min_p"] == ANCHOR_REAL_RRA_MIN_P,
        f"real_rra_min_p {null['real_rra_min_p']!r} != {ANCHOR_REAL_RRA_MIN_P!r}",
    )
    _require(
        abs(null["null_rra_min_p_mean"] - ANCHOR_NULL_MEAN_APPROX) < 1e-6,
        f"null_rra_min_p_mean {null['null_rra_min_p_mean']!r} not near {ANCHOR_NULL_MEAN_APPROX}",
    )
    _require(
        null["rra_empirical_p"] == ANCHOR_RRA_EMPIRICAL_P,
        f"rra_empirical_p {null['rra_empirical_p']!r} != {ANCHOR_RRA_EMPIRICAL_P!r}",
    )

    # The gene list (rra_q_storey < 0.10) must reconcile, per cell type and in
    # total, with the n_sig_rra_q counts in the per-CT table. If they disagree,
    # the two files are out of sync and the table must not be built.
    sig = per_gene.loc[per_gene["rra_q_storey"] < GENE_LIST_Q_THRESHOLD]
    filtered = sig.groupby("cell_type").size()
    merged = per_ct[["cell_type", "n_sig_rra_q"]].copy()
    merged["filtered_n"] = (
        merged["cell_type"].map(filtered).fillna(0).astype(int)
    )
    bad = merged.loc[merged["n_sig_rra_q"] != merged["filtered_n"]]
    _require(
        bad.empty,
        "gene list (rra_q_storey<0.10) does not reconcile with n_sig_rra_q for: "
        + ", ".join(bad["cell_type"].tolist()),
    )
    _require(
        len(sig) == int(per_ct["n_sig_rra_q"].sum()),
        f"total sig genes {len(sig)} != sum n_sig_rra_q {int(per_ct['n_sig_rra_q'].sum())}",
    )


def _build_localization(per_ct: pd.DataFrame) -> pd.DataFrame:
    """Sheet 1: all 31 cell types, sorted by rra_rank, with provenance."""
    df = per_ct.sort_values("rra_rank").reset_index(drop=True).copy()
    df["source_file"] = f"{PROVENANCE_REL}/per_ct_localization.csv"
    return df


def _build_per_method(summary: dict) -> pd.DataFrame:
    """Sheet 2: per-method significant-gene counts + n_methods_sig histogram.

    One row per focal cortical cell type. Per-method counts and the histogram of
    how many methods agree (0 to 4 methods significant) are read verbatim from
    summary.json::per_method_breakdown.focal_cell_types.
    """
    focal = summary["per_method_breakdown"]["focal_cell_types"]
    rows = []
    for cell_type, block in focal.items():
        per_method = block["per_method_sig_gene_count"]
        hist = block["n_methods_sig_histogram"]
        for method in CONSENSUS_METHODS:
            _require(
                method in per_method,
                f"focal {cell_type!r} per_method_sig_gene_count missing {method!r}",
            )
        for k in ("0", "1", "2", "3", "4"):
            _require(
                k in hist,
                f"focal {cell_type!r} n_methods_sig_histogram missing bucket {k!r}",
            )
        rows.append(
            {
                "cell_type": cell_type,
                "n_genes_tested": block["n_genes"],
                "sig_gcm_independence": per_method["gcm_independence"],
                "sig_formal_mediation": per_method["formal_mediation"],
                "sig_interaction_term_de": per_method["interaction_term_de"],
                "sig_quantile_regression": per_method["quantile_regression"],
                "n_methods_sig_0": hist["0"],
                "n_methods_sig_1": hist["1"],
                "n_methods_sig_2": hist["2"],
                "n_methods_sig_3": hist["3"],
                "n_methods_sig_4": hist["4"],
                "n_sig_rra_q_lt_0.10": block["n_sig_rra_q_lt_0.10"],
            }
        )
    df = pd.DataFrame(rows)
    df["source_file"] = f"{PROVENANCE_REL}/summary.json (per_method_breakdown.focal_cell_types)"
    return df


def _build_top_pairs(summary: dict) -> pd.DataFrame:
    """Sheet 3: top (cell type, gene) consensus pairs by RRA p, with per-method p."""
    pairs = summary["per_method_breakdown"]["top_consensus_pairs_by_rra_p"]
    rows = []
    for pair in pairs:
        per_method_p = pair["per_method_p"]
        for method in CONSENSUS_METHODS:
            _require(
                method in per_method_p,
                f"pair {pair.get('gene')!r} per_method_p missing {method!r}",
            )
        rows.append(
            {
                "cell_type": pair["cell_type"],
                "gene": pair["gene"],
                "rra_p": pair["rra_p"],
                "rra_q_storey": pair["rra_q_storey"],
                "cct_p": pair["cct_p"],
                "n_methods_sig": pair["n_methods_sig"],
                "methods_sig": ", ".join(pair["methods_sig"]),
                "p_gcm_independence": per_method_p["gcm_independence"],
                "p_formal_mediation": per_method_p["formal_mediation"],
                "p_interaction_term_de": per_method_p["interaction_term_de"],
                "p_quantile_regression": per_method_p["quantile_regression"],
            }
        )
    df = pd.DataFrame(rows)
    df["source_file"] = (
        f"{PROVENANCE_REL}/summary.json (per_method_breakdown.top_consensus_pairs_by_rra_p)"
    )
    return df


def _build_gene_lists(per_gene: pd.DataFrame) -> pd.DataFrame:
    """Sheet 4: per-gene rows with rra_q_storey < 0.10, the list behind n_sig_rra_q.

    Sorted by RRA q then RRA p so the strongest consensus genes lead, with the
    per-method p values retained for transparency.
    """
    sig = per_gene.loc[per_gene["rra_q_storey"] < GENE_LIST_Q_THRESHOLD].copy()
    sig = sig.sort_values(["rra_q_storey", "rra_p"]).reset_index(drop=True)
    cols = [
        "cell_type",
        "gene",
        "rra_p",
        "rra_q_storey",
        "n_methods_sig",
        "p_gcm_independence",
        "p_formal_mediation",
        "p_interaction_term_de",
        "p_quantile_regression",
        "cct_p",
        "cct_q_storey",
    ]
    df = sig[cols].copy()
    df["source_file"] = f"{PROVENANCE_REL}/per_gene_consensus.csv (rra_q_storey < 0.10)"
    return df


def _build_mmd(summary: dict) -> pd.DataFrame:
    """Sheet 5: independent per-CT MMD permutation corroboration.

    The top_n MMD ranking, plus the focal cell-type ranks appended as labeled
    rows so the focal cortical types are locatable even when below the top_n cut.
    """
    mmd = summary["mmd_permutation_per_ct"]
    rows = []
    for entry in mmd["top_n"]:
        rows.append(
            {
                "section": "mmd_top_n",
                "rank": entry["rank"],
                "cell_type": entry["cell_type"],
                "mmd_squared": entry["mmd_squared"],
                "p": entry["p"],
                "q_storey": entry["q_storey"],
            }
        )
    for cell_type, rank in mmd["focal_cell_type_ranks"].items():
        rows.append(
            {
                "section": "focal_cell_type_rank",
                "rank": rank,
                "cell_type": cell_type,
                "mmd_squared": None,
                "p": None,
                "q_storey": None,
            }
        )
    df = pd.DataFrame(rows)
    df["source_file"] = (
        f"{PROVENANCE_REL}/summary.json (mmd_permutation_per_ct.top_n, focal_cell_type_ranks)"
    )
    return df


def _build_null_and_exclusions(summary: dict) -> pd.DataFrame:
    """Sheet 6: scoped RRA null, excluded uninformative methods, coverage caveat.

    A long-format key, value, detail table so the permutation null statistics,
    the two excluded methods with their stated reasons, the four consensus
    methods, and the honest coverage caveat all live in one auditable sheet.
    """
    null = summary["scoped_rra_null"]
    excluded = summary["excluded_methods"]

    # Honest coverage caveat (verbatim in intent). The outer merge fills missing
    # per-method p values with 0.5, which floors low-coverage cell types, so the
    # localization is a ranking among adequately covered cell types. The Splatter
    # control carries identical method coverage yet yields zero significant RRA
    # genes, which shows the ranking reflects signal and not coverage.
    coverage_caveat = (
        "The four-method outer merge fills missing per-method p values with 0.5, "
        "which floors low-coverage cell types. The localization is therefore a "
        "ranking among adequately covered cell types. The Splatter control "
        "carries identical method coverage yet yields zero significant RRA genes "
        "(rank 21, n_sig_rra_q=0), which shows the ranking reflects convergent "
        "moderation signal and not coverage."
    )

    rows: list[dict[str, object]] = []

    def add(section: str, key: str, value: object, detail: str = "") -> None:
        rows.append(
            {
                "section": _no_dashes(section),
                "key": _no_dashes(key),
                "value": value,
                "detail": _no_dashes(detail),
            }
        )

    add("scoped_rra_null", "variant", null["variant"], _no_dashes(null["note"]))
    add("scoped_rra_null", "statistic", null["statistic"])
    add("scoped_rra_null", "n_perm", null["n_perm"])
    add("scoped_rra_null", "seed", null["seed"])
    add("scoped_rra_null", "real_rra_min_p", null["real_rra_min_p"])
    add("scoped_rra_null", "null_rra_min_p_mean", null["null_rra_min_p_mean"])
    add("scoped_rra_null", "null_rra_min_p_std", null["null_rra_min_p_std"])
    add("scoped_rra_null", "null_rra_min_p_min", null["null_rra_min_p_min"])
    add("scoped_rra_null", "null_rra_min_p_max", null["null_rra_min_p_max"])
    add("scoped_rra_null", "null_rra_min_p_median", null["null_rra_min_p_median"])
    add(
        "scoped_rra_null",
        "rra_empirical_p",
        null["rra_empirical_p"],
        "Phipson and Smyth 2010 add-one empirical p, equals 1 of 51.",
    )

    for method in CONSENSUS_METHODS:
        add("consensus_method", method, "included", "Enters the four-method moderation consensus.")

    for method in UNINFORMATIVE_EXCLUDED:
        add("excluded_method", method, "excluded (uninformative)", _no_dashes(excluded[method]))

    add("coverage_caveat", "note", "", coverage_caveat)

    df = pd.DataFrame(rows, columns=["section", "key", "value", "detail"])
    df["source_file"] = (
        f"{PROVENANCE_REL}/summary.json (scoped_rra_null, excluded_methods)"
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
                width = min(max(header_len, body_len) + 2, 80)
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

    # Re-assert headline anchors from the reopened localization sheet.
    loc = book[SHEET_LOCALIZATION]
    for name, (rank, n_sig) in ANCHOR_CT.items():
        row = loc.loc[loc["cell_type"] == name]
        _require(len(row) == 1, f"reopened localization missing {name!r}")
        _require(int(row["rra_rank"].iloc[0]) == rank, f"reopened {name} rank mismatch")
        _require(int(row["n_sig_rra_q"].iloc[0]) == n_sig, f"reopened {name} n_sig mismatch")

    # Re-assert the null anchors from the reopened null sheet.
    null_sheet = book[SHEET_NULL]
    def null_val(key: str):
        sub = null_sheet.loc[null_sheet["key"] == key, "value"]
        _require(len(sub) == 1, f"reopened null sheet missing key {key!r}")
        return sub.iloc[0]

    _require(
        float(null_val("real_rra_min_p")) == ANCHOR_REAL_RRA_MIN_P,
        "reopened real_rra_min_p anchor mismatch",
    )
    _require(
        float(null_val("rra_empirical_p")) == ANCHOR_RRA_EMPIRICAL_P,
        "reopened rra_empirical_p anchor mismatch",
    )

    print("Smoke check passed. Workbook:", _OUT_PATH)
    print("Sheets (name: shape):")
    for name in sheets:
        print(f"  {name!r}: {book[name].shape}")


def main() -> None:
    per_ct, per_gene, summary = _load_sources()
    _verify_anchors(per_ct, per_gene, summary)

    sheets = {
        SHEET_LOCALIZATION: _build_localization(per_ct),
        SHEET_PER_METHOD: _build_per_method(summary),
        SHEET_TOP_PAIRS: _build_top_pairs(summary),
        SHEET_GENE_LISTS: _build_gene_lists(per_gene),
        SHEET_MMD: _build_mmd(summary),
        SHEET_NULL: _build_null_and_exclusions(summary),
    }

    for name, df in sheets.items():
        _check_sheet_text(name, df)
        _require(not df.empty, f"sheet {name!r} is empty before write")

    _write_workbook(sheets)
    _smoke_check(sheets)

    print("\nAnchor verification (source values):")
    for name, (rank, n_sig) in ANCHOR_CT.items():
        print(f"  {name}: rra_rank={rank}, n_sig_rra_q={n_sig} OK")
    null = summary["scoped_rra_null"]
    print(f"  scoped_rra_null.real_rra_min_p   = {null['real_rra_min_p']!r} OK")
    print(f"  scoped_rra_null.null_rra_min_p_mean = {null['null_rra_min_p_mean']!r} (~1.19e-05) OK")
    print(f"  scoped_rra_null.rra_empirical_p  = {null['rra_empirical_p']!r} (1 of 51) OK")
    print(f"  excluded uninformative methods   = {UNINFORMATIVE_EXCLUDED} OK")
    print(f"  consensus methods                = {CONSENSUS_METHODS} OK")
    print(f"  Sig gene list rows (rra_q<0.10)  = {len(sheets[SHEET_GENE_LISTS])} (matches sum n_sig_rra_q)")


if __name__ == "__main__":
    main()
