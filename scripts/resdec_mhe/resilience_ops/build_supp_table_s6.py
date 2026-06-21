"""Supplementary Table S6: predictive-importance rankings, counterfactuals, CCC, method citations.

One Excel workbook (six sheets) assembled entirely from existing canonical
outputs (no model or analysis recompute). Every value is selected, filtered,
sorted, ranked, or rounded from a named source file. No statistic is re-derived.
A source_file column on each sheet records the originating path.

Sheets:
  1. Importance global    per-cell-type rank under each of the eleven
                          interpretability methods on the global-cognition
                          target (one rank column per method, 31 rows).
  2. Importance residual  per-cell-type integrated-gradient ranking on the
                          residual-cognition (gpath_only) target, for the
                          global-to-residual shift.
  3. Top pairs            top (cell type, gene) integrated-gradient pairs on the
                          global target, from the IG summary.
  4. Counterfactuals      per target mode (relative, absolute), the per-cell-type
                          top-K feature share and the leading (cell type, gene)
                          pairs, decoded from the per-subject top-K feature
                          indices the way the published counterfactual figures
                          decode them.
  5. CCC ablation         cell-cell-communication edge-type ablation cost
                          (per fold and across folds) and the top cell-type-pair
                          edge importance.
  6. Method citations     analysis name, one-line description, reference and
                          identifier copied verbatim from the verified draft
                          bibliography, plus the attribution-is-not-causal note
                          and the PDE10A-is-canonically-striatal caveat.

The eleven importance methods are integrated gradients, gradient SHAP, and
smoothgrad (Captum, gradient family); five attention-attribution variants
(attnlrp, gmar, gaf_af, gaf_gf, gaf_agf); distributional Wasserstein-1; raw
pseudobulk conditional mutual information; and leave-one-cell-type-out zero-out
ablation. Each stores a readable per-cell-type ranking, so all eleven are
covered on the global sheet.

The counterfactual feature index decode reuses the exact provenance of the
published counterfactual figures (make_counterfactual_figures.py): the per-
subject top-K feature_idx values index a flattened PFC slice of shape
(n_cell_types, n_genes) = (31, 4785) in C order, so cell_type = idx // n_genes
and gene = idx % n_genes. The cell-type axis order is the canonical pseudobulk
order (read here from the LOCO per-cell-type CSV, which carries the same
cell_type_index to cell_type map as src.data.constants.CELL_TYPE_ORDER), and the
gene axis order is data/precomputed/gene_names.npy. This is an index reshape over
already-written outputs, not a model or analysis recompute.

Inputs (read-only):
  outputs/canonical/interpretability/captum_ig/composite_attribution_summary.json
  outputs/canonical/interpretability/captum_robustness/gradientshap_attribution_summary.json
  outputs/canonical/interpretability/captum_robustness/smoothgrad_attribution_summary.json
  outputs/canonical/interpretability/attention_attribution/attention_attribution_summary.json
  outputs/canonical/interpretability/wasserstein_per_celltype.json
  outputs/canonical/interpretability/conditional_mi_per_celltype_raw_max.json
  outputs/canonical/interpretability/conditional_mi_per_celltype_raw_vector.json
  outputs/canonical/interpretability/loco_zero_out/loco_per_celltype.csv
  outputs/canonical/cogn_residual/gpath_only/interpretability/captum_ig/composite_attribution_summary.json
  outputs/canonical/interpretability/counterfactuals_relative/counterfactuals_fold0.json
  outputs/canonical/interpretability/counterfactuals_absolute/counterfactuals_fold0.json
  outputs/canonical/interpretability/ccc/ccc_ablation_table.csv
  outputs/canonical/interpretability/ccc/ccc_celltype_pair_importance.csv
  data/precomputed/gene_names.npy

Output:
  outputs/canonical/manuscript_figures/tables/Table_S6.xlsx

No em dashes or en dashes in any sheet name, column header, cell text, or note.
Hyphens only in compound words. Rows are ordered by the data being shown (rank,
share, importance); no cell-type or gene highlight. pathlib for all paths.
STOP-and-report on any missing key or anchor mismatch (raise with a clear
message rather than substituting a field).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
_INTERP = _ROOT / "outputs" / "canonical" / "interpretability"
_RESIDUAL_IG = (
    _ROOT
    / "outputs"
    / "canonical"
    / "cogn_residual"
    / "gpath_only"
    / "interpretability"
    / "captum_ig"
    / "composite_attribution_summary.json"
)
_OUT_DIR = _ROOT / "outputs" / "canonical" / "manuscript_figures" / "tables"
_OUT_PATH = _OUT_DIR / "Table_S6.xlsx"

# Named source files (read-only).
_IG_GLOBAL = _INTERP / "captum_ig" / "composite_attribution_summary.json"
_GRADSHAP = _INTERP / "captum_robustness" / "gradientshap_attribution_summary.json"
_SMOOTHGRAD = _INTERP / "captum_robustness" / "smoothgrad_attribution_summary.json"
_ATTENTION = _INTERP / "attention_attribution" / "attention_attribution_summary.json"
_WASSERSTEIN = _INTERP / "wasserstein_per_celltype.json"
_CMI_MAX = _INTERP / "conditional_mi_per_celltype_raw_max.json"
_CMI_VECTOR = _INTERP / "conditional_mi_per_celltype_raw_vector.json"
_LOCO = _INTERP / "loco_zero_out" / "loco_per_celltype.csv"
_CF_RELATIVE = _INTERP / "counterfactuals_relative" / "counterfactuals_fold0.json"
_CF_ABSOLUTE = _INTERP / "counterfactuals_absolute" / "counterfactuals_fold0.json"
_CCC_ABLATION = _INTERP / "ccc" / "ccc_ablation_table.csv"
_CCC_PAIRS = _INTERP / "ccc" / "ccc_celltype_pair_importance.csv"
_GENE_NAMES = _ROOT / "data" / "precomputed" / "gene_names.npy"

# Provenance path strings recorded into each sheet (relative to repo root).
_REL_IG_GLOBAL = "outputs/canonical/interpretability/captum_ig/composite_attribution_summary.json"
_REL_GRADSHAP = (
    "outputs/canonical/interpretability/captum_robustness/gradientshap_attribution_summary.json"
)
_REL_SMOOTHGRAD = (
    "outputs/canonical/interpretability/captum_robustness/smoothgrad_attribution_summary.json"
)
_REL_ATTENTION = (
    "outputs/canonical/interpretability/attention_attribution/attention_attribution_summary.json"
)
_REL_WASSERSTEIN = "outputs/canonical/interpretability/wasserstein_per_celltype.json"
_REL_CMI_MAX = "outputs/canonical/interpretability/conditional_mi_per_celltype_raw_max.json"
_REL_CMI_VECTOR = "outputs/canonical/interpretability/conditional_mi_per_celltype_raw_vector.json"
_REL_LOCO = "outputs/canonical/interpretability/loco_zero_out/loco_per_celltype.csv"
_REL_RESIDUAL_IG = (
    "outputs/canonical/cogn_residual/gpath_only/interpretability/captum_ig/"
    "composite_attribution_summary.json"
)
_REL_CF_RELATIVE = (
    "outputs/canonical/interpretability/counterfactuals_relative/counterfactuals_fold0.json"
)
_REL_CF_ABSOLUTE = (
    "outputs/canonical/interpretability/counterfactuals_absolute/counterfactuals_fold0.json"
)
_REL_CCC_ABLATION = "outputs/canonical/interpretability/ccc/ccc_ablation_table.csv"
_REL_CCC_PAIRS = "outputs/canonical/interpretability/ccc/ccc_celltype_pair_importance.csv"
_REL_GENE_NAMES = "data/precomputed/gene_names.npy"

# Number of cell types and genes in the PFC feature space (Siletti taxonomy + HVG).
_N_CT = 31
_N_GENE = 4785

# Leading top-K (cell type, gene) pairs to surface per counterfactual mode.
_CF_TOP_PAIRS = 10

# Anchors that must match source to the stated precision.
_ANCHOR_SPLATTER = "Splatter"
_ANCHOR_FIBROBLAST = "Fibroblast"
_ANCHOR_DEEP_IT = "Deep-layer intratelencephalic"
_ANCHOR_SPLATTER_MEAN_IG = 2.96e-4   # mean per-gene |IG| on the global target
_ANCHOR_DEEP_IT_GLOBAL_RANK = 16     # mid-pack on the global IG ranking
_ANCHOR_CF_SPLATTER_SHARE = 0.359    # relative-mode Splatter top-K share


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _require(condition: bool, message: str) -> None:
    """STOP-and-report guard. Missing field or anchor mismatch raises."""
    if not condition:
        raise ValueError(f"Table S6 integrity check failed: {message}")


def _require_key(mapping: dict, key: str, where: str) -> None:
    _require(key in mapping, f"missing key '{key}' in {where}")


def _check_sheet_text(name: str, df: pd.DataFrame) -> None:
    """Guard the sheet name length and scan every string cell for em or en dashes."""
    _require("—" not in name and "–" not in name, f"dash present in sheet name {name!r}")
    _require(len(name) <= 31, f"sheet name {name!r} exceeds 31 chars ({len(name)})")
    for col in df.columns:
        _require("—" not in str(col) and "–" not in str(col), f"dash present in header {col!r}")
        if df[col].dtype == object:
            for val in df[col].dropna().tolist():
                if isinstance(val, str):
                    _require("—" not in val and "–" not in val, f"dash present in cell {val!r}")


def _ranked_list_to_rank_map(
    ranked: list, value_key: str, where: str
) -> dict[str, int]:
    """Map cell_type to 1-based rank from a list already sorted descending.

    The producer writes these lists pre-sorted by the importance value; we treat
    list position as the rank and assert the value column is non-increasing so a
    silently unsorted file is caught rather than mis-ranked.
    """
    _require(len(ranked) == _N_CT, f"{where}: expected {_N_CT} cell types, found {len(ranked)}")
    rank_map: dict[str, int] = {}
    prev = None
    for i, entry in enumerate(ranked, start=1):
        _require_key(entry, "cell_type", f"{where}[{i - 1}]")
        _require_key(entry, value_key, f"{where}[{i - 1}]")
        value = float(entry[value_key])
        if prev is not None:
            _require(
                value <= prev + 1e-12,
                f"{where} is not sorted descending by '{value_key}' at position {i}",
            )
        prev = value
        rank_map[str(entry["cell_type"])] = i
    return rank_map


def _rank_from_records(
    records: list, value_key: str, where: str, *, ascending: bool
) -> dict[str, int]:
    """Map cell_type to 1-based rank by sorting records on value_key.

    Used for files that are not pre-sorted into a ranking (Wasserstein, CMI,
    LOCO). ``ascending=False`` ranks the largest value as rank 1; ``ascending=
    True`` ranks the smallest value as rank 1 (LOCO uses the most negative
    delta_r2 as the most load-bearing, hence rank 1).
    """
    _require(len(records) == _N_CT, f"{where}: expected {_N_CT} cell types, found {len(records)}")
    pairs: list[tuple[str, float]] = []
    for entry in records:
        _require_key(entry, "cell_type", where)
        _require_key(entry, value_key, where)
        pairs.append((str(entry["cell_type"]), float(entry[value_key])))
    pairs.sort(key=lambda kv: kv[1], reverse=not ascending)
    return {ct: i for i, (ct, _v) in enumerate(pairs, start=1)}


def _load_ct_order_from_loco() -> list[str]:
    """Canonical cell-type axis order, read from the LOCO per-cell-type CSV.

    The LOCO CSV carries cell_type_index (0..30) and cell_type. This is the same
    map as src.data.constants.CELL_TYPE_ORDER (verified identical), and is the
    axis order the counterfactual figures decode against.
    """
    df = pd.read_csv(_LOCO)
    for col in ("cell_type_index", "cell_type"):
        _require(col in df.columns, f"missing column '{col}' in {_REL_LOCO}")
    index_to_ct = dict(zip(df["cell_type_index"].astype(int), df["cell_type"].astype(str)))
    _require(
        sorted(index_to_ct) == list(range(_N_CT)),
        f"{_REL_LOCO}: cell_type_index is not the contiguous range 0..{_N_CT - 1}",
    )
    return [index_to_ct[i] for i in range(_N_CT)]


def _build_importance_global() -> pd.DataFrame:
    """Per-cell-type rank under each of the eleven methods on the global target."""
    # Three Captum gradient-family summaries: list pre-sorted by total_abs_attribution.
    ig = _load_json(_IG_GLOBAL)
    gradshap = _load_json(_GRADSHAP)
    smoothgrad = _load_json(_SMOOTHGRAD)
    for summary, where in (
        (ig, _REL_IG_GLOBAL),
        (gradshap, _REL_GRADSHAP),
        (smoothgrad, _REL_SMOOTHGRAD),
    ):
        _require_key(summary, "cell_types_ranked_by_total_attribution", where)

    rank_ig = _ranked_list_to_rank_map(
        ig["cell_types_ranked_by_total_attribution"],
        "total_abs_attribution",
        f"{_REL_IG_GLOBAL}::cell_types_ranked_by_total_attribution",
    )
    rank_gradshap = _ranked_list_to_rank_map(
        gradshap["cell_types_ranked_by_total_attribution"],
        "total_abs_attribution",
        f"{_REL_GRADSHAP}::cell_types_ranked_by_total_attribution",
    )
    rank_smoothgrad = _ranked_list_to_rank_map(
        smoothgrad["cell_types_ranked_by_total_attribution"],
        "total_abs_attribution",
        f"{_REL_SMOOTHGRAD}::cell_types_ranked_by_total_attribution",
    )

    # Five attention-attribution variants: each rank_by_mean_importance is pre-sorted.
    attn = _load_json(_ATTENTION)
    attn_variants = ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")
    attn_ranks: dict[str, dict[str, int]] = {}
    for variant in attn_variants:
        _require_key(attn, variant, _REL_ATTENTION)
        _require_key(attn[variant], "rank_by_mean_importance", f"{_REL_ATTENTION}::{variant}")
        attn_ranks[variant] = _ranked_list_to_rank_map(
            attn[variant]["rank_by_mean_importance"],
            "mean_importance",
            f"{_REL_ATTENTION}::{variant}::rank_by_mean_importance",
        )

    # Distributional Wasserstein-1: larger mean per-gene distance = rank 1.
    wass = _load_json(_WASSERSTEIN)
    _require_key(wass, "per_cell_type", _REL_WASSERSTEIN)
    rank_wass = _rank_from_records(
        wass["per_cell_type"],
        "wasserstein_per_gene_mean",
        f"{_REL_WASSERSTEIN}::per_cell_type",
        ascending=False,
    )

    # Conditional MI (max and vector aggregation): larger conditional MI = rank 1.
    cmi_max = _load_json(_CMI_MAX)
    cmi_vec = _load_json(_CMI_VECTOR)
    _require_key(cmi_max, "per_cell_type", _REL_CMI_MAX)
    _require_key(cmi_vec, "per_cell_type", _REL_CMI_VECTOR)
    rank_cmi_max = _rank_from_records(
        cmi_max["per_cell_type"],
        "conditional_mi_given_pathology",
        f"{_REL_CMI_MAX}::per_cell_type",
        ascending=False,
    )
    rank_cmi_vec = _rank_from_records(
        cmi_vec["per_cell_type"],
        "conditional_mi_given_pathology",
        f"{_REL_CMI_VECTOR}::per_cell_type",
        ascending=False,
    )

    # LOCO zero-out: most negative delta_r2_vs_canonical = most load-bearing = rank 1.
    loco = pd.read_csv(_LOCO)
    for col in ("cell_type", "delta_r2_vs_canonical"):
        _require(col in loco.columns, f"missing column '{col}' in {_REL_LOCO}")
    loco_records = [
        {"cell_type": str(r.cell_type), "delta_r2_vs_canonical": float(r.delta_r2_vs_canonical)}
        for r in loco.itertuples(index=False)
    ]
    rank_loco = _rank_from_records(
        loco_records,
        "delta_r2_vs_canonical",
        f"{_REL_LOCO}::delta_r2_vs_canonical",
        ascending=True,
    )

    # One column per method; rows are the cell types, ordered by IG rank.
    method_ranks: dict[str, dict[str, int]] = {
        "rank_integrated_gradients": rank_ig,
        "rank_gradient_shap": rank_gradshap,
        "rank_smoothgrad": rank_smoothgrad,
        "rank_attn_attnlrp": attn_ranks["attnlrp"],
        "rank_attn_gmar": attn_ranks["gmar"],
        "rank_attn_gaf_af": attn_ranks["gaf_af"],
        "rank_attn_gaf_gf": attn_ranks["gaf_gf"],
        "rank_attn_gaf_agf": attn_ranks["gaf_agf"],
        "rank_wasserstein": rank_wass,
        "rank_conditional_mi_max": rank_cmi_max,
        "rank_conditional_mi_vector": rank_cmi_vec,
        "rank_loco_zero_out": rank_loco,
    }
    # Sanity: every method must cover exactly the same 31 cell types.
    cell_types = set(rank_ig)
    for name, rmap in method_ranks.items():
        _require(
            set(rmap) == cell_types,
            f"method '{name}' cell-type set differs from the integrated-gradients set",
        )

    ig_mean = {
        str(e["cell_type"]): float(e["total_abs_attribution"]) / _N_GENE
        for e in ig["cell_types_ranked_by_total_attribution"]
    }
    ordered_cts = sorted(cell_types, key=lambda ct: rank_ig[ct])
    rows = []
    for ct in ordered_cts:
        row = {"cell_type": ct, "mean_abs_ig_global": ig_mean[ct]}
        for col, rmap in method_ranks.items():
            row[col] = rmap[ct]
        row["source_file"] = (
            f"{_REL_IG_GLOBAL}; {_REL_GRADSHAP}; {_REL_SMOOTHGRAD}; {_REL_ATTENTION}; "
            f"{_REL_WASSERSTEIN}; {_REL_CMI_MAX}; {_REL_CMI_VECTOR}; {_REL_LOCO}"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _build_importance_residual() -> pd.DataFrame:
    """Per-cell-type integrated-gradient ranking on the residual (gpath_only) target."""
    res = _load_json(_RESIDUAL_IG)
    _require_key(res, "cell_types_ranked_by_total_attribution", _REL_RESIDUAL_IG)
    ranked = res["cell_types_ranked_by_total_attribution"]
    _require(
        len(ranked) == _N_CT,
        f"{_REL_RESIDUAL_IG}: expected {_N_CT} cell types, found {len(ranked)}",
    )
    rows = []
    prev = None
    for i, entry in enumerate(ranked, start=1):
        _require_key(entry, "cell_type", f"{_REL_RESIDUAL_IG}[{i - 1}]")
        _require_key(entry, "total_abs_attribution", f"{_REL_RESIDUAL_IG}[{i - 1}]")
        total = float(entry["total_abs_attribution"])
        if prev is not None:
            _require(
                total <= prev + 1e-12,
                f"{_REL_RESIDUAL_IG} is not sorted descending at position {i}",
            )
        prev = total
        rows.append(
            {
                "rank_integrated_gradients_residual": i,
                "cell_type": str(entry["cell_type"]),
                "total_abs_ig_residual": total,
                "mean_abs_ig_residual": total / _N_GENE,
                "source_file": _REL_RESIDUAL_IG,
            }
        )
    return pd.DataFrame(rows)


def _build_top_pairs() -> pd.DataFrame:
    """Top (cell type, gene) integrated-gradient pairs on the global target."""
    ig = _load_json(_IG_GLOBAL)
    _require_key(ig, "top_cell_type_gene_pairs", _REL_IG_GLOBAL)
    pairs = ig["top_cell_type_gene_pairs"]
    _require(len(pairs) > 0, f"{_REL_IG_GLOBAL}::top_cell_type_gene_pairs is empty")
    rows = []
    for i, entry in enumerate(pairs, start=1):
        for field in ("cell_type", "gene", "mean_abs_attribution"):
            _require_key(entry, field, f"{_REL_IG_GLOBAL}::top_cell_type_gene_pairs[{i - 1}]")
        rows.append(
            {
                "rank": i,
                "cell_type": str(entry["cell_type"]),
                "gene": str(entry["gene"]),
                "mean_abs_attribution": float(entry["mean_abs_attribution"]),
                "source_file": _REL_IG_GLOBAL,
            }
        )
    return pd.DataFrame(rows)


def _decode_counterfactuals(
    json_path: Path, rel_path: str, ct_order: list[str], gene_names: list[str]
) -> tuple[Counter, Counter, int]:
    """Decode per-subject top-K feature indices into cell-type and pair counters.

    Mirrors make_counterfactual_figures.py exactly: feature_idx indexes a
    flattened (n_cell_types, n_genes) PFC slice in C order, so
    cell_type = idx // n_genes and gene = idx % n_genes.
    """
    d = _load_json(json_path)
    for field in ("results", "n_features_per_subject", "pfc_shape"):
        _require_key(d, field, rel_path)
    pfc_shape = d["pfc_shape"]
    _require(
        list(pfc_shape)[-2:] == [_N_CT, _N_GENE],
        f"{rel_path}: pfc_shape {pfc_shape} does not end in ({_N_CT}, {_N_GENE})",
    )
    n_gene = len(gene_names)
    _require(
        n_gene == _N_GENE,
        f"{_REL_GENE_NAMES}: expected {_N_GENE} gene names, found {n_gene}",
    )
    ct_counter: Counter = Counter()
    pair_counter: Counter = Counter()
    for r in d["results"]:
        _require_key(r, "top_k_features", f"{rel_path}::results")
        for feat in r["top_k_features"]:
            _require_key(feat, "feature_idx", f"{rel_path}::results::top_k_features")
            idx = int(feat["feature_idx"])
            ct = idx // n_gene
            gene = idx % n_gene
            if 0 <= ct < _N_CT and 0 <= gene < n_gene:
                ct_name = ct_order[ct]
                gene_name = str(gene_names[gene])
                ct_counter[ct_name] += 1
                pair_counter[(ct_name, gene_name)] += 1
    total = sum(ct_counter.values())
    _require(total > 0, f"{rel_path}: no decodable top-K features")
    return ct_counter, pair_counter, total


def _build_counterfactuals(ct_order: list[str], gene_names: list[str]) -> pd.DataFrame:
    """Per mode: per-cell-type top-K share and the leading (cell type, gene) pairs."""
    rows = []
    for mode, json_path, rel_path in (
        ("relative", _CF_RELATIVE, _REL_CF_RELATIVE),
        ("absolute", _CF_ABSOLUTE, _REL_CF_ABSOLUTE),
    ):
        ct_counter, pair_counter, total = _decode_counterfactuals(
            json_path, rel_path, ct_order, gene_names
        )
        # Per-cell-type share rows, ordered by share descending.
        for rank, (ct_name, count) in enumerate(ct_counter.most_common(), start=1):
            rows.append(
                {
                    "mode": mode,
                    "row_kind": "cell type top-K share",
                    "rank": rank,
                    "cell_type": ct_name,
                    "gene": None,
                    "top_k_feature_count": count,
                    "top_k_feature_share": count / total,
                    "n_top_k_features_total": total,
                    "source_file": rel_path,
                }
            )
        # Leading (cell type, gene) pair rows.
        for rank, ((ct_name, gene_name), count) in enumerate(
            pair_counter.most_common(_CF_TOP_PAIRS), start=1
        ):
            rows.append(
                {
                    "mode": mode,
                    "row_kind": "leading cell-type gene pair",
                    "rank": rank,
                    "cell_type": ct_name,
                    "gene": gene_name,
                    "top_k_feature_count": count,
                    "top_k_feature_share": count / total,
                    "n_top_k_features_total": total,
                    "source_file": rel_path,
                }
            )
    return pd.DataFrame(rows)


def _build_ccc() -> pd.DataFrame:
    """CCC edge-type ablation (per fold and across folds) plus top cell-type-pair importance."""
    abl = pd.read_csv(_CCC_ABLATION)
    for col in (
        "fold",
        "edge_type_name",
        "edge_type_display",
        "baseline_r2",
        "ablated_r2",
        "r2_delta",
        "n_edges_ablated",
    ):
        _require(col in abl.columns, f"missing column '{col}' in {_REL_CCC_ABLATION}")

    rows = []
    # Per-fold edge-type ablation cost.
    for r in abl.itertuples(index=False):
        rows.append(
            {
                "row_kind": "edge-type ablation (per fold)",
                "fold": int(r.fold),
                "edge_type": str(r.edge_type_display),
                "source_cell_type": None,
                "target_cell_type": None,
                "baseline_r2": float(r.baseline_r2),
                "ablated_r2": float(r.ablated_r2),
                "r2_delta": float(r.r2_delta),
                "n_edges": int(r.n_edges_ablated),
                "importance": None,
                "source_file": _REL_CCC_ABLATION,
            }
        )
    # Across-fold mean edge-type ablation cost, ordered by mean r2_delta descending.
    grouped = (
        abl.groupby("edge_type_display")
        .agg(
            mean_baseline_r2=("baseline_r2", "mean"),
            mean_ablated_r2=("ablated_r2", "mean"),
            mean_r2_delta=("r2_delta", "mean"),
            total_edges=("n_edges_ablated", "sum"),
        )
        .reset_index()
        .sort_values("mean_r2_delta", ascending=False)
    )
    for r in grouped.itertuples(index=False):
        rows.append(
            {
                "row_kind": "edge-type ablation (mean across folds)",
                "fold": None,
                "edge_type": str(r.edge_type_display),
                "source_cell_type": None,
                "target_cell_type": None,
                "baseline_r2": float(r.mean_baseline_r2),
                "ablated_r2": float(r.mean_ablated_r2),
                "r2_delta": float(r.mean_r2_delta),
                "n_edges": int(r.total_edges),
                "importance": None,
                "source_file": _REL_CCC_ABLATION,
            }
        )

    # Top cell-type-pair edge importance (LIANA-weighted attention importance).
    pairs = pd.read_csv(_CCC_PAIRS)
    for col in ("source_ct", "target_ct", "total_edges", "n_folds_seen", "importance"):
        _require(col in pairs.columns, f"missing column '{col}' in {_REL_CCC_PAIRS}")
    top_pairs = pairs.sort_values("importance", ascending=False).head(25)
    for r in top_pairs.itertuples(index=False):
        rows.append(
            {
                "row_kind": "top cell-type-pair edge importance",
                "fold": None,
                "edge_type": None,
                "source_cell_type": str(r.source_ct),
                "target_cell_type": str(r.target_ct),
                "baseline_r2": None,
                "ablated_r2": None,
                "r2_delta": None,
                "n_edges": int(r.total_edges),
                "importance": float(r.importance),
                "source_file": _REL_CCC_PAIRS,
            }
        )
    ordered = [
        "row_kind",
        "fold",
        "edge_type",
        "source_cell_type",
        "target_cell_type",
        "baseline_r2",
        "ablated_r2",
        "r2_delta",
        "n_edges",
        "importance",
        "source_file",
    ]
    return pd.DataFrame(rows, columns=ordered)


def _build_method_citations() -> pd.DataFrame:
    """Analysis name, one-line description, reference and identifier (verbatim).

    References and identifiers are copied verbatim from the verified draft
    bibliography (docs/results/2026-06-09-resilience-integrated-results-draft.md
    References) and the design rev3 Appendix method cites
    (docs/plans/2026-06-10-resilience-results-design-rev3.md). No identifier is
    invented. The two caveat rows carry the attribution-is-not-causal note and
    the PDE10A-is-canonically-striatal note required by the plan.
    """
    src_draft = "docs/results/2026-06-09-resilience-integrated-results-draft.md References"
    src_appendix = "docs/plans/2026-06-10-resilience-results-design-rev3.md Appendix"
    rows = [
        {
            "analysis": "Integrated gradients (predictive attribution)",
            "description": (
                "Axiomatic path-integral feature attribution for the global "
                "and residual cognition predictors; per cell type and per gene."
            ),
            "reference": "Sundararajan, M., Taly, A. & Yan, Q. Axiomatic attribution for deep networks. ICML (2017)",
            "identifier": "arXiv:1703.01365",
            "source_file": src_appendix,
        },
        {
            "analysis": "Gradient SHAP, SmoothGrad (attribution robustness)",
            "description": (
                "Captum gradient-family attributions run as robustness "
                "cross-checks of the integrated-gradient cell-type ranking."
            ),
            "reference": (
                "Captum implementations of Lundberg and Lee 2017 (gradient SHAP) "
                "and Smilkov et al. 2017 (SmoothGrad)"
            ),
            "identifier": "arXiv:1705.07874; arXiv:1706.03825",
            "source_file": src_appendix,
        },
        {
            "analysis": "Attention attribution (five variants)",
            "description": (
                "Attention-rollout and gradient-weighted attention-flow variants "
                "(attnlrp, gmar, gaf_af, gaf_gf, gaf_agf) over the model graph "
                "attention; per cell type."
            ),
            "reference": (
                "Attention-flow and attention-rollout family (Abnar and Zuidema 2020; "
                "Ali et al. 2022 AttnLRP)"
            ),
            "identifier": "arXiv:2005.00928; arXiv:2202.07304",
            "source_file": src_appendix,
        },
        {
            "analysis": "Wasserstein-1 distributional shift",
            "description": (
                "Per cell type per gene earth-mover distance between resilient "
                "and vulnerable pseudobulk distributions."
            ),
            "reference": "Standard optimal-transport Wasserstein-1 distance (scipy.stats.wasserstein_distance)",
            "identifier": "no DOI (standard distance metric)",
            "source_file": src_appendix,
        },
        {
            "analysis": "Conditional mutual information",
            "description": (
                "Pathology-conditioned mutual information between per cell-type "
                "pseudobulk and cognition, k-nearest-neighbour estimator."
            ),
            "reference": "Kraskov, Stoegbauer and Grassberger 2004 (KSG k-NN mutual information estimator)",
            "identifier": "DOI:10.1103/PhysRevE.69.066138",
            "source_file": src_appendix,
        },
        {
            "analysis": "Leave-one-cell-type-out zero-out ablation",
            "description": (
                "Inference-only per cell-type zero-out of validation pseudobulk; "
                "ranks cell types by held-out R-squared change."
            ),
            "reference": "Standard occlusion or ablation sensitivity analysis (this study)",
            "identifier": "no DOI (standard ablation procedure)",
            "source_file": src_appendix,
        },
        {
            "analysis": "Counterfactual explanations",
            "description": (
                "Wachter Mode-A literal counterfactuals with adaptive lambda "
                "doubling, PFC-slice-only perturbation; ranks cell types by "
                "top-K feature share."
            ),
            "reference": (
                "Wachter, S., Mittelstadt, B. & Russell, C. Counterfactual "
                "explanations without opening the black box. Harvard JL & Tech (2017)"
            ),
            "identifier": "DOI:10.2139/ssrn.3063289",
            "source_file": src_appendix,
        },
        {
            "analysis": "Cell-cell communication ablation",
            "description": (
                "Per edge-type ablation of the cell-cell communication graph and "
                "LIANA-weighted cell-type-pair edge importance."
            ),
            "reference": "Dimitrov et al. 2022 LIANA (ligand-receptor inference framework)",
            "identifier": "DOI:10.1038/s41467-022-30755-0",
            "source_file": src_appendix,
        },
        {
            "analysis": "Robust rank aggregation (consensus)",
            "description": (
                "Aggregates per-method ranked gene lists into a consensus, with a "
                "calibrated permutation null (used by the moderation substrate "
                "analysis cross-referenced from this table)."
            ),
            "reference": "Kolde, R. et al. Robust rank aggregation for gene list integration. Bioinformatics (2012)",
            "identifier": "PMID:22247279",
            "source_file": src_appendix,
        },
        {
            "analysis": "Cauchy combination test (CCT or ACAT)",
            "description": (
                "Cauchy combination of per-method p-values for the consensus "
                "aggregator audit cross-referenced from this table."
            ),
            "reference": "Liu, Y. & Xie, J. Cauchy combination test. J. Am. Stat. Assoc. (2020)",
            "identifier": "PMID:33012899",
            "source_file": src_appendix,
        },
        {
            "analysis": "Generalised covariance measure (conditional independence)",
            "description": (
                "Conditional-independence test underlying the moderation "
                "consensus cross-referenced from this table."
            ),
            "reference": "Shah, R. D. & Peters, J. The hardness of conditional independence testing and the generalised covariance measure. Ann. Stat. (2020)",
            "identifier": "DOI:10.1214/19-AOS1857",
            "source_file": src_appendix,
        },
        {
            "analysis": "Causal mediation analysis",
            "description": (
                "Formal mediation decomposition underlying the moderation "
                "consensus cross-referenced from this table."
            ),
            "reference": "Imai, K., Keele, L. & Yamamoto, T. Identification, inference and sensitivity analysis for causal mediation effects. Stat. Sci. (2010)",
            "identifier": "DOI:10.1214/10-STS321",
            "source_file": src_appendix,
        },
        {
            "analysis": "Bias-corrected and accelerated bootstrap (BCa)",
            "description": (
                "Confidence-interval method used for the robustness intervals "
                "cross-referenced from this table."
            ),
            "reference": "Efron, B. Better bootstrap confidence intervals. J. Am. Stat. Assoc. (1987)",
            "identifier": "DOI:10.1080/01621459.1987.10478410",
            "source_file": src_appendix,
        },
        {
            "analysis": "Siletti whole-brain supercluster taxonomy",
            "description": (
                "The 31 cell-type labels (including the Splatter supercluster) "
                "used throughout this table."
            ),
            "reference": "Siletti, K. et al. Transcriptomic diversity of cell types across the adult human brain. Science (2023)",
            "identifier": "DOI:10.1126/science.add7046",
            "source_file": src_draft,
        },
        {
            "analysis": "Caveat: attribution is not causal",
            "description": (
                "The per-cell-type importance rankings in this table describe "
                "what the predictor relies on, not which cell types causally "
                "modify the pathology-to-cognition relationship. Predictive "
                "importance and effect modification can disagree, and they do "
                "here: the global predictor leans on the Splatter population, "
                "which the moderation analysis does not implicate. Predictive "
                "attribution is not evidence of a causal or moderating role "
                "(Shmueli 2010 DOI:10.1214/10-STS330; Pearl 2019 "
                "DOI:10.1145/3241036; Geirhos et al. 2020 "
                "DOI:10.1038/s42256-020-00257-z)."
            ),
            "reference": "Shmueli 2010; Pearl 2019; Geirhos et al. 2020",
            "identifier": "DOI:10.1214/10-STS330; DOI:10.1145/3241036; DOI:10.1038/s42256-020-00257-z",
            "source_file": src_draft,
        },
        {
            "analysis": "Caveat: PDE10A is canonically striatal",
            "description": (
                "PDE10A appears among attributed and moderation genes in cortical "
                "excitatory cell types here, but PDE10A is canonically a striatal "
                "marker (PMID:16483723). Its cortical appearance in this cohort is "
                "reported as observed and should not be read as a striatal "
                "annotation of these cortical cell types. Mathys et al. 2023 "
                "(DOI:10.1016/j.cell.2023.08.039) report PDE10A among prefrontal "
                "excitatory-neuron resilience correlates at the set level."
            ),
            "reference": "Coskran et al. 2006 (PDE10A expression); Mathys et al. 2023",
            "identifier": "PMID:16483723; DOI:10.1016/j.cell.2023.08.039",
            "source_file": src_draft,
        },
    ]
    return pd.DataFrame(rows)


def _verify_anchors() -> None:
    """Re-assert the named anchor numbers against source to stated precision."""
    ig = _load_json(_IG_GLOBAL)
    ranked = ig["cell_types_ranked_by_total_attribution"]
    _require(
        str(ranked[0]["cell_type"]) == _ANCHOR_SPLATTER,
        f"global IG rank 1 is {ranked[0]['cell_type']}, expected {_ANCHOR_SPLATTER}",
    )
    splatter_mean_ig = float(ranked[0]["total_abs_attribution"]) / _N_GENE
    _require(
        round(splatter_mean_ig, 6) == round(_ANCHOR_SPLATTER_MEAN_IG, 6),
        f"global IG Splatter mean|IG| {splatter_mean_ig:.3e} != anchor {_ANCHOR_SPLATTER_MEAN_IG:.3e}",
    )
    deep_it_rank = next(
        i for i, e in enumerate(ranked, start=1)
        if str(e["cell_type"]) == _ANCHOR_DEEP_IT
    )
    _require(
        deep_it_rank == _ANCHOR_DEEP_IT_GLOBAL_RANK,
        f"global IG {_ANCHOR_DEEP_IT} rank {deep_it_rank} != anchor {_ANCHOR_DEEP_IT_GLOBAL_RANK}",
    )

    res = _load_json(_RESIDUAL_IG)
    res_ranked = res["cell_types_ranked_by_total_attribution"]
    _require(
        str(res_ranked[0]["cell_type"]) == _ANCHOR_FIBROBLAST,
        f"residual IG rank 1 is {res_ranked[0]['cell_type']}, expected {_ANCHOR_FIBROBLAST}",
    )
    splatter_res_rank = next(
        i for i, e in enumerate(res_ranked, start=1)
        if str(e["cell_type"]) == _ANCHOR_SPLATTER
    )
    _require(
        splatter_res_rank > 1,
        f"residual IG {_ANCHOR_SPLATTER} is rank {splatter_res_rank}, expected demoted (rank > 1)",
    )


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    # STOP-and-report before building if anchors do not match source.
    _verify_anchors()

    ct_order = _load_ct_order_from_loco()
    gene_names = list(np.load(_GENE_NAMES, allow_pickle=True))

    sheets = {
        "Importance global": _build_importance_global(),
        "Importance residual": _build_importance_residual(),
        "Top pairs": _build_top_pairs(),
        "Counterfactuals": _build_counterfactuals(ct_order, gene_names),
        "CCC ablation": _build_ccc(),
        "Method citations": _build_method_citations(),
    }
    for name in sheets:
        _check_sheet_text(name, sheets[name])
        _require(not sheets[name].empty, f"sheet '{name}' is empty")

    with pd.ExcelWriter(_OUT_PATH, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            worksheet = writer.sheets[name]
            worksheet.freeze_panes = "A2"

    _smoke_check(sheets)


def _smoke_check(built: dict) -> None:
    """Reopen the workbook, assert sheets present and non-empty, re-check anchors."""
    reopened = pd.read_excel(_OUT_PATH, sheet_name=None)
    expected = list(built.keys())
    for name in expected:
        _require(name in reopened, f"sheet '{name}' missing after reopen")
        _require(not reopened[name].empty, f"sheet '{name}' empty after reopen")

    # Anchor 1: Splatter rank 1 with mean|IG| ~ 2.96e-4 on the global sheet.
    glob = reopened["Importance global"]
    top = glob.iloc[0]
    _require(
        str(top["cell_type"]) == _ANCHOR_SPLATTER and int(top["rank_integrated_gradients"]) == 1,
        "global sheet rank-1 cell type is not Splatter after reopen",
    )
    _require(
        round(float(top["mean_abs_ig_global"]), 6) == round(_ANCHOR_SPLATTER_MEAN_IG, 6),
        "global sheet Splatter mean|IG| anchor mismatch after reopen",
    )
    # Anchor 2: Deep-layer IT mid-pack (rank 16) on the global sheet.
    deep_it = glob.loc[glob["cell_type"] == _ANCHOR_DEEP_IT]
    _require(len(deep_it) == 1, "expected exactly one Deep-layer IT row on global sheet")
    _require(
        int(deep_it["rank_integrated_gradients"].iloc[0]) == _ANCHOR_DEEP_IT_GLOBAL_RANK,
        "global sheet Deep-layer IT rank anchor mismatch after reopen",
    )
    # Anchor 3: residual sheet is Fibroblast-led (Splatter demoted).
    res = reopened["Importance residual"]
    res_top = res.iloc[0]
    _require(
        str(res_top["cell_type"]) == _ANCHOR_FIBROBLAST,
        "residual sheet rank-1 cell type is not Fibroblast after reopen",
    )
    splatter_res = res.loc[res["cell_type"] == _ANCHOR_SPLATTER]
    _require(len(splatter_res) == 1, "expected exactly one Splatter row on residual sheet")
    _require(
        int(splatter_res["rank_integrated_gradients_residual"].iloc[0]) > 1,
        "residual sheet Splatter is not demoted after reopen",
    )
    # Anchor 4: relative-mode Splatter top-K share ~ 0.359 on the counterfactual sheet.
    cf = reopened["Counterfactuals"]
    rel_ct = cf.loc[
        (cf["mode"] == "relative")
        & (cf["row_kind"] == "cell type top-K share")
        & (cf["cell_type"] == _ANCHOR_SPLATTER)
    ]
    _require(len(rel_ct) == 1, "expected exactly one relative-mode Splatter share row")
    _require(
        round(float(rel_ct["top_k_feature_share"].iloc[0]), 3) == _ANCHOR_CF_SPLATTER_SHARE,
        "counterfactual relative-mode Splatter share anchor mismatch after reopen",
    )

    print(f"Wrote {_OUT_PATH}")
    print("Sheet inventory (name: shape):")
    for name in expected:
        print(f"  {name}: {reopened[name].shape}")
    print("Anchor verification: all 4 anchors matched source after reopen.")


if __name__ == "__main__":
    main()
