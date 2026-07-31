"""Supplementary Table S6: predictive-importance rankings, counterfactuals, CCC, method citations.

One Excel workbook (six sheets) assembled entirely from existing canonical
outputs (no model or analysis recompute). Every value is selected, filtered,
sorted, ranked, or rounded from a named source file. No statistic is re-derived.
A source_file column on each sheet records the originating path.

Sheets:
  1. Importance global    per-cell-type rank under each interpretability method
                          on the global-cognition target, 31 rows and TWELVE
                          rank columns: conditional mutual information carries
                          two, one per aggregation (max and vector), so the
                          column count exceeds the method count by one.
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

TWO COUNTS DIFFER ON THAT SHEET AND BOTH ARE INTENTIONAL. It carries TWELVE rank
columns for those eleven methods, because conditional mutual information is
ranked under two aggregations (max and vector). And only TEN of the eleven enter
the rank CONSENSUS: conditional MI is reported and scored here but does not rank
in the consensus, because its per-cell-type ordering is not identifiable at this
cohort size (estimation error exceeds the between-cell-type spread and no pair of
cell types separates). The consensus membership is owned by
``method_registry.RANK_CONSENSUS_METHODS``; this sheet reports more than the
consensus counts, which is why the two numbers are not the same and neither is a
typo.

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
  outputs/canonical/interpretability/distributional_resilience/wasserstein_per_celltype_pseudobulk.json
  outputs/canonical/interpretability/conditional_mi_per_celltype_raw_max.json
  outputs/canonical/interpretability/conditional_mi_per_celltype_raw_vector.json
  outputs/canonical/interpretability/loco_zero_out/loco_per_celltype.csv
  outputs/canonical/cogn_residual/gpath_only/interpretability/captum_ig/composite_attribution_summary.json
  outputs/canonical/interpretability/counterfactuals_relative/counterfactuals_fold0.json
  outputs/canonical/interpretability/counterfactuals_absolute/counterfactuals_fold0.json
  outputs/canonical/interpretability/whole_model/ccc/rosmap/ccc_ablation_table.csv
  outputs/canonical/interpretability/whole_model/ccc/rosmap/ccc_celltype_pair_importance.csv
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
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops._supp_table_helpers import (  # noqa: E402
    write_supp_workbook,
)
from src.analysis.whole_model.method_registry import (
    check_loco_identity,
    resolve_method_paths,
    score_attention,
    score_captum,
    score_cmi,
    score_loco,
    score_wasserstein,
)

# Per-method locations from the shared registry, used for BOTH the paths read and the
# provenance strings recorded, so a recorded path cannot drift from the file opened.
# These are repo-root-relative, which is what the provenance strings carry, so the
# same mapping serves both uses.
_METHOD_PATHS = resolve_method_paths("rosmap")
from src.analysis.resilience_distributional import load_wasserstein_summary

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
_IG_GLOBAL = _ROOT / _METHOD_PATHS["captum_ig"]
_GRADSHAP = _ROOT / _METHOD_PATHS["gradientshap"]
_SMOOTHGRAD = _ROOT / _METHOD_PATHS["smoothgrad"]
_ATTENTION = _ROOT / _METHOD_PATHS["attention"]
# The Wasserstein-1 column is the model-free distributional statistic, so it is
# read from the summary computed on raw per-subject pseudobulk expression. A
# summary of the identical shape and field names can be computed on an
# attribution tensor, in which case it describes another method's output rather
# than the expression distributions; only the provenance block distinguishes the
# two, which is what load_wasserstein_summary checks.
_WASSERSTEIN = _ROOT / _METHOD_PATHS["wasserstein"]
_CMI_MAX = _ROOT / _METHOD_PATHS["cmi"]
_CMI_VECTOR = _INTERP / "conditional_mi_per_celltype_raw_vector.json"
_LOCO = _ROOT / _METHOD_PATHS["loco"]
_CF_RELATIVE = _INTERP / "counterfactuals_relative" / "counterfactuals_fold0.json"
_CF_ABSOLUTE = _INTERP / "counterfactuals_absolute" / "counterfactuals_fold0.json"
# The REFRESHED cell-cell-communication run, not the deployed one. The deployed
# artifacts were computed against a superseded model: they stamp a ``pred_root`` whose
# tree no longer exists and carry a mean baseline R-squared of 0.44356 against the
# deployed model's 0.45502. This is the same staleness, and the same remedy, that the
# distributional and conditional-MI summaries already carry in the registry.
_CCC_REFRESH = _INTERP / "whole_model" / "ccc" / "rosmap"
_CCC_ABLATION = _CCC_REFRESH / "ccc_ablation_table.csv"
_CCC_PAIRS = _CCC_REFRESH / "ccc_celltype_pair_importance.csv"
_GENE_NAMES = _ROOT / "data" / "precomputed" / "gene_names.npy"

# Provenance path strings recorded into each sheet (relative to repo root).
_REL_IG_GLOBAL = _METHOD_PATHS["captum_ig"]
_REL_GRADSHAP = _METHOD_PATHS["gradientshap"]
_REL_SMOOTHGRAD = _METHOD_PATHS["smoothgrad"]
_REL_ATTENTION = _METHOD_PATHS["attention"]
_REL_WASSERSTEIN = _METHOD_PATHS["wasserstein"]
_REL_CMI_MAX = _METHOD_PATHS["cmi"]
_REL_CMI_VECTOR = "outputs/canonical/interpretability/conditional_mi_per_celltype_raw_vector.json"
_REL_LOCO = _METHOD_PATHS["loco"]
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
_REL_CCC_REFRESH = "outputs/canonical/interpretability/whole_model/ccc/rosmap"
_REL_CCC_ABLATION = f"{_REL_CCC_REFRESH}/ccc_ablation_table.csv"
_REL_CCC_PAIRS = f"{_REL_CCC_REFRESH}/ccc_celltype_pair_importance.csv"
_REL_GENE_NAMES = "data/precomputed/gene_names.npy"

# Number of cell types and genes in the PFC feature space (Siletti taxonomy + HVG).
_N_CT = 31
_N_GENE = 4785

# Leading top-K (cell type, gene) pairs to surface per counterfactual mode.
_CF_TOP_PAIRS = 10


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


def _rank_from_scores(scores: dict[str, float], where: str) -> dict[str, int]:
    """Map cell_type to 1-based rank from a registry score map, largest first.

    Every registry scorer is oriented so that a LARGER score means more important,
    including LOCO's sign flip, so one descending sort serves all of them and no
    caller has to restate a per-method direction.
    """
    _require(
        len(scores) == _N_CT,
        f"{where}: expected {_N_CT} scored cell types, found {len(scores)}",
    )
    pairs = sorted(scores.items(), key=lambda kv: -kv[1])
    return {ct: i for i, (ct, _v) in enumerate(pairs, start=1)}


def _rank_from_captum(summary: dict, where: str) -> dict[str, int]:
    """Map cell_type to 1-based rank under the shared registry's Captum estimand.

    The score is the mean of ``mean_abs_attribution`` over each cell type's own
    retained top-K gene list. The summary also carries a pre-sorted
    ``cell_types_ranked_by_total_attribution``, a SUM over the whole gene panel;
    that list's ORDER is not this ranking, because each cell type's mean is taken
    over a different gene subset and no common divisor relates the two.
    """
    return _rank_from_scores(score_captum(summary), where)


def _load_ct_order_from_loco() -> list[str]:
    """Canonical cell-type axis order, read from the LOCO per-cell-type CSV.

    The LOCO summary carries cell_type_index (0..30) and cell_type. This is the same
    map as src.data.constants.CELL_TYPE_ORDER (verified identical), and is the
    axis order the counterfactual figures decode against.

    Read from the JSON rather than the sibling CSV: only the JSON carries the
    provenance stamps, so only the JSON read can be checked for the cohort and region
    it was produced for. The two files agree on every scored value.
    """
    summary = json.loads(_LOCO.read_text())
    check_loco_identity(summary, str(_REL_LOCO), "rosmap", None)
    records = summary["per_cell_type"]
    for col in ("cell_type_index", "cell_type"):
        _require(all(col in r for r in records), f"missing column '{col}' in {_REL_LOCO}")
    index_to_ct = {int(r["cell_type_index"]): str(r["cell_type"]) for r in records}
    _require(
        sorted(index_to_ct) == list(range(_N_CT)),
        f"{_REL_LOCO}: cell_type_index is not the contiguous range 0..{_N_CT - 1}",
    )
    return [index_to_ct[i] for i in range(_N_CT)]


def _build_importance_global() -> pd.DataFrame:
    """Per-cell-type rank under each of the eleven methods on the global target."""
    # Three Captum gradient-family summaries, ranked on the registry's estimand.
    ig = _load_json(_IG_GLOBAL)
    gradshap = _load_json(_GRADSHAP)
    smoothgrad = _load_json(_SMOOTHGRAD)
    for summary, where in (
        (ig, _REL_IG_GLOBAL),
        (gradshap, _REL_GRADSHAP),
        (smoothgrad, _REL_SMOOTHGRAD),
    ):
        _require_key(summary, "top_genes_per_cell_type", where)

    rank_ig = _rank_from_captum(
        ig, f"{_REL_IG_GLOBAL}::top_genes_per_cell_type"
    )
    rank_gradshap = _rank_from_captum(
        gradshap, f"{_REL_GRADSHAP}::top_genes_per_cell_type"
    )
    rank_smoothgrad = _rank_from_captum(
        smoothgrad, f"{_REL_SMOOTHGRAD}::top_genes_per_cell_type"
    )

    # Five attention-attribution variants, each scored through the registry.
    attn = _load_json(_ATTENTION)
    attn_variants = ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")
    attn_ranks: dict[str, dict[str, int]] = {
        variant: _rank_from_scores(
            score_attention(attn, variant), f"{_REL_ATTENTION}::{variant}"
        )
        for variant in attn_variants
    }

    # Distributional Wasserstein-1, read through the provenance-checking loader so a
    # summary computed on an attribution tensor cannot be ranked as the model-free one.
    wass = load_wasserstein_summary(_WASSERSTEIN)
    rank_wass = _rank_from_scores(score_wasserstein(wass), _REL_WASSERSTEIN)

    # Conditional MI under both aggregations.
    cmi_max = _load_json(_CMI_MAX)
    cmi_vec = _load_json(_CMI_VECTOR)
    rank_cmi_max = _rank_from_scores(score_cmi(cmi_max), _REL_CMI_MAX)
    rank_cmi_vec = _rank_from_scores(score_cmi(cmi_vec), _REL_CMI_VECTOR)

    # LOCO zero-out. The registry negates the delta, so the most negative delta (the
    # most load-bearing cell type) scores highest and takes rank 1 under the same
    # descending sort every other method uses.
    loco_summary = json.loads(_LOCO.read_text())
    check_loco_identity(loco_summary, str(_REL_LOCO), "rosmap", None)
    rank_loco = _rank_from_scores(score_loco(loco_summary), _REL_LOCO)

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

    # The magnitude column reports the SAME estimand its neighbouring rank column is
    # computed from: the mean of mean_abs_attribution over each cell type's own
    # retained top-K list. It previously divided the whole-panel SUM by the constant
    # gene count, which is a different statistic from the rank beside it, so a reader
    # comparing the value against the ordering was comparing two things.
    ig_mean = score_captum(ig)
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
    _require_key(res, "top_genes_per_cell_type", _REL_RESIDUAL_IG)
    _require_key(res, "cell_types_ranked_by_total_attribution", _REL_RESIDUAL_IG)
    # The RANK and the MEAN both come from the registry's estimand, as on the global
    # target. ``total_abs_ig_residual`` keeps the whole-panel SUM, which is a genuinely
    # different quantity and is named as one; what was removed is a second column that
    # called the sum divided by the constant gene count a "mean" while the rank beside
    # it used the top-K mean.
    rank = _rank_from_captum(res, f"{_REL_RESIDUAL_IG}::top_genes_per_cell_type")
    means = score_captum(res)
    totals = {
        str(e["cell_type"]): float(e["total_abs_attribution"])
        for e in res["cell_types_ranked_by_total_attribution"]
    }
    _require(
        set(totals) == set(rank),
        f"{_REL_RESIDUAL_IG}: the ranked list and the top-gene table cover "
        "different cell types",
    )
    rows = []
    for ct in sorted(rank, key=lambda c: rank[c]):
        total = totals[ct]
        rows.append(
            {
                "rank_integrated_gradients_residual": rank[ct],
                "cell_type": ct,
                "total_abs_ig_residual": total,
                "mean_abs_ig_residual": means[ct],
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
    """Structural check on the ranking sources (no pinned names/ranks/values).

    In data-collection mode the table renders whatever the current attribution
    files say, so no cell-type name, rank, or mean|IG| is pinned. This verifies
    the global and residual IG rankings each cover all 31 cell types with a
    cell_type key, catching a corrupt or truncated file without asserting a
    predisposed ranking.
    """
    ig = _load_json(_IG_GLOBAL)
    ranked = ig["cell_types_ranked_by_total_attribution"]
    _require(
        len(ranked) == _N_CT,
        f"global IG ranking has {len(ranked)} cell types, expected {_N_CT}",
    )
    _require(
        all("cell_type" in e for e in ranked),
        "global IG ranking entry missing cell_type",
    )

    res = _load_json(_RESIDUAL_IG)
    res_ranked = res["cell_types_ranked_by_total_attribution"]
    _require(
        len(res_ranked) == _N_CT,
        f"residual IG ranking has {len(res_ranked)} cell types, expected {_N_CT}",
    )
    _require(
        all("cell_type" in e for e in res_ranked),
        "residual IG ranking entry missing cell_type",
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

    write_supp_workbook(sheets, _OUT_PATH, autosize=False)

    _smoke_check(sheets)


def _smoke_check(built: dict) -> None:
    """Reopen the workbook, assert sheets present and non-empty, re-check anchors."""
    reopened = pd.read_excel(_OUT_PATH, sheet_name=None)
    expected = list(built.keys())
    for name in expected:
        _require(name in reopened, f"sheet '{name}' missing after reopen")
        _require(not reopened[name].empty, f"sheet '{name}' empty after reopen")

    # Structural checks only (no pinned names/ranks/values): both importance
    # sheets carry all 31 cell types with a valid rank-1 row, and the
    # counterfactual sheet carries relative-mode top-K share rows that sum to a
    # valid share. The sheets render whatever the current sources say.
    glob = reopened["Importance global"]
    _require(len(glob) == _N_CT, f"global sheet expected {_N_CT} rows, got {len(glob)}")
    _require(
        int(glob.iloc[0]["rank_integrated_gradients"]) == 1,
        "global sheet is not sorted with rank 1 first after reopen",
    )
    res = reopened["Importance residual"]
    _require(len(res) == _N_CT, f"residual sheet expected {_N_CT} rows, got {len(res)}")
    cf = reopened["Counterfactuals"]
    rel_shares = cf.loc[
        (cf["mode"] == "relative")
        & (cf["row_kind"] == "cell type top-K share")
    ]
    _require(len(rel_shares) >= 1, "no relative-mode top-K share rows after reopen")
    _require(
        rel_shares["top_k_feature_share"].astype(float).between(0.0, 1.0).all(),
        "relative-mode top-K shares are not all valid probabilities",
    )

    print(f"Wrote {_OUT_PATH}")
    print("Sheet inventory (name: shape):")
    for name in expected:
        print(f"  {name}: {reopened[name].shape}")
    print("Structural checks passed: sheets rendered from current sources.")


if __name__ == "__main__":
    main()
