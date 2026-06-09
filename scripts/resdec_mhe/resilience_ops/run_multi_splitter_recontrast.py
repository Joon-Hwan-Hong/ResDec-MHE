"""Apply multiple resilient/vulnerable subject definitions to existing per-subject attribution NPZs.

Splitters (in dispatch order):
  1. BOCANCEA   — high-pathology stratum (top 50% gpath) × top/bottom 25%
                  cogn_global within (Bocancea et al. 2021 *Neurology*
                  DOI:10.1212/WNL.0000000000012499).
  2. RAW        — top/bottom 25% of raw cogn_global (n=129 each).
  3. CANRES     — top/bottom 25% of canonical ResDec-MHE prediction residual
                  (cogn − model-predicted cogn). r(canonical_residual, raw_cogn)≈0.745
                  vs r(gpath-only-residual, raw_cogn)=0.881; closer to the
                  "comprehensive cognitive model" alternative recommended by
                  Elman et al. 2022 *Alzheimers Res Ther* (PMID:35879736).
  4. CEM_STRICT — coarsened-exact matching (Iacus, King, Porro 2012
                  *Polit Anal* DOI:10.1093/pan/mpr013) on age (4 bins) × sex ×
                  education (3 bins) × APOE-ε4-count × gpath (5 bins);
                  treatment=top-25% raw cogn, control=bottom-25%. n=29/29 on
                  the 516 cohort (power-limited).
  5. CEM_BOC    — CEM_STRICT restricted to the BOCANCEA high-pathology
                  stratum. n=21/21.
  6. CEM_LOOSE  — looser coarsening to recover power: drop educ from match,
                  age 3 bins, msex 2-bin coarsening (behaviorally identical
                  to "exact" for binary msex), gpath 3 bins. n>=50/50 target.

Outputs per (splitter, model_target, method): ct_importance.csv,
dge_wilcoxon.csv (3D NPZs whose 3rd axis is gene-aligned only),
provenance.json, split_subjects.json (one per recontrast). Plus a top-level
summary.json aggregating sig-counts.

Multi-output dispatch: NPZs whose shape is not (n_subj, n_ct[, n_gene]) — i.e.,
pathology_attention (4 heads), CCC (31 src × 31 tgt × 5 edge), SAE activations
(n_features) — are recontrasted in "full mode" via the adapter dispatchers in
:func:`build_adapter_dispatchers`. Each named sub-output (e.g., per-head, per-edge,
per-feature, sum) lands in its own ``<sub_name>/`` subdirectory under the per-
(splitter, model_target, method) directory.

Total wall: ~5-15 minutes.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.recontrast_orchestrator import recontrast_one_npz  # noqa: E402
from src.analysis.subgroup_helpers import (  # noqa: E402
    bocancea_stratified_split,
    cem_match_pairs,
    apoe_e4_count_label,
)
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402


# (model_target, method_name, npz_relpath, attribution_key, is_3d)
NPZ_TARGETS: list[tuple[str, str, str, str, bool]] = [
    # Canonical (model trained on raw cogn_global)
    ("canonical", "captum_ig",
     "outputs/canonical/interpretability/captum_ig/composite_attributions.npz",
     "attributions", True),
    ("canonical", "gradient_shap",
     "outputs/canonical/interpretability/captum_robustness/gradientshap_attributions.npz",
     "attributions", True),
    ("canonical", "smoothgrad",
     "outputs/canonical/interpretability/captum_robustness/smoothgrad_attributions.npz",
     "attributions", True),
    ("canonical", "attnlrp",
     "outputs/canonical/interpretability/attention_attribution/per_subject_attribution.npz",
     "attnlrp", False),
    ("canonical", "gmar",
     "outputs/canonical/interpretability/attention_attribution/per_subject_attribution.npz",
     "gmar", False),
    ("canonical", "gaf_af",
     "outputs/canonical/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_af", False),
    ("canonical", "gaf_gf",
     "outputs/canonical/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_gf", False),
    ("canonical", "gaf_agf",
     "outputs/canonical/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_agf", False),
    # Variant gpath_only (model trained on residualized cogn = cogn − α − β·gpath)
    ("gpath_only", "captum_ig",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/captum_ig/composite_attributions.npz",
     "attributions", True),
    ("gpath_only", "gradient_shap",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/captum_robustness/gradientshap_attributions.npz",
     "attributions", True),
    ("gpath_only", "smoothgrad",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/captum_robustness/smoothgrad_attributions.npz",
     "attributions", True),
    ("gpath_only", "attnlrp",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/attention_attribution/per_subject_attribution.npz",
     "attnlrp", False),
    ("gpath_only", "gmar",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/attention_attribution/per_subject_attribution.npz",
     "gmar", False),
    ("gpath_only", "gaf_af",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_af", False),
    ("gpath_only", "gaf_gf",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_gf", False),
    ("gpath_only", "gaf_agf",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_agf", False),
    # Canonical NPZs whose shape needs an adapter dispatch (see ADAPTER_FACTORIES below)
    ("canonical", "pathology_attention",
     "outputs/canonical/interpretability/pathology_attention_per_subject.npz",
     "attention", False),
    ("canonical", "ccc_attention",
     "outputs/canonical/interpretability/ccc/per_subject_ccc_attention.npz",
     "attention", False),
    ("canonical", "sae_activations",
     "outputs/canonical/sae/activations_fused_all_folds.npz",
     "activations", True),
    # gpath_only additional NPZ
    ("gpath_only", "ccc_attention",
     "outputs/canonical/cogn_residual/gpath_only/interpretability/ccc/per_subject_ccc_attention.npz",
     "attention", False),
    # Multi-axis variant — full attribution suite
    ("multi_axis", "captum_ig",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/captum_ig/composite_attributions.npz",
     "attributions", True),
    ("multi_axis", "gradient_shap",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/captum_robustness/gradientshap_attributions.npz",
     "attributions", True),
    ("multi_axis", "smoothgrad",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/captum_robustness/smoothgrad_attributions.npz",
     "attributions", True),
    ("multi_axis", "attnlrp",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/attention_attribution/per_subject_attribution.npz",
     "attnlrp", False),
    ("multi_axis", "gmar",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/attention_attribution/per_subject_attribution.npz",
     "gmar", False),
    ("multi_axis", "gaf_af",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_af", False),
    ("multi_axis", "gaf_gf",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_gf", False),
    ("multi_axis", "gaf_agf",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/attention_attribution/per_subject_attribution.npz",
     "gaf_agf", False),
    ("multi_axis", "ccc_attention",
     "outputs/canonical/cogn_residual/multi_axis/interpretability/ccc/per_subject_ccc_attention.npz",
     "attention", False),
    # Tier-C model-attention readouts (4 of 5 feed Tier-B; region_attention is
    # per-region not per-CT so it stays out of this per-(CT, axis_2) framework).
    ("canonical", "gene_attention_gate_hgt",
     "outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/gene_attention_gate/gene_gate_per_subject.npz",
     "applied_hgt", True),
    ("canonical", "gene_attention_gate_ct",
     "outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/gene_attention_gate/gene_gate_per_subject.npz",
     "applied_ct", True),
    ("canonical", "isab_attention",
     "outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/isab_attention/isab_attention_per_subject.npz",
     "isab_attention", True),
    ("canonical", "granular_cross_attention",
     "outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/granular_cross_attention/granular_cross_attention_per_subject.npz",
     "q_to_k_attention", True),
    ("canonical", "pma_attention",
     "outputs/canonical/cogn_residual/resilience_operationalization/model_attention_readouts/pma_attention/pma_attention_per_subject.npz",
     "pma_attention", True),
]


# Adapter dispatch: maps (model_target, method) to a callable that takes the
# loaded NPZ object and returns a dict of named sub-arrays. Each sub-array is
# recontrasted into its own subdirectory, preserving per-head / per-edge /
# per-feature granularity. NPZ_TARGETS without an entry here are treated as
# conventional (n_subj, n_ct[, n_gene]) arrays via the single-output path.
#
# All dispatchers are picklable for ProcessPoolExecutor. Module-level functions
# are picklable by default; the SAE dispatcher captures canonical_order via
# a callable class (closure-via-class) instead of a closure-via-def-inside-def.
def _pathology_dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    from src.analysis.shape_adapters import pathology_attention_adapter
    return pathology_attention_adapter(np.asarray(npz["attention"]), mode="full")


def _ccc_dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    from src.analysis.shape_adapters import ccc_attention_adapter
    edges = [str(e) for e in npz["edge_type_order"]]
    return ccc_attention_adapter(np.asarray(npz["attention"]), mode="full", edge_names=edges)


def _isab_dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    """ISAB 4D readout: collapse n_layers via mean → (n_subj, n_ct, n_inducing)."""
    from src.analysis.shape_adapters import collapse_layers_mean_4d
    return {"layers_mean": collapse_layers_mean_4d(np.asarray(npz["isab_attention"]))}


def _granular_cross_dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    """Granular cross-attention: emit the (q, k) diagonal as the per-CT scalar.

    The mean-over-k path yields ``1/n_k`` for every (subj, q) since each row
    of the captured attention is a probability distribution. Diagonal carries
    the most-interpretable per-CT signal ("how much does each CT attend to
    itself across the cross-branch"). ``max-over-k`` is also exposed under
    a separate sub-name so downstream consumers can compare the two.
    """
    from src.analysis.shape_adapters import (
        collapse_k_axis_diagonal,
        collapse_k_axis_max,
    )
    arr = np.asarray(npz["q_to_k_attention"])
    return {
        "diagonal": collapse_k_axis_diagonal(arr),
        "max_over_k": collapse_k_axis_max(arr),
    }


class _SAEDispatcher:
    """Picklable SAE dispatcher capturing canonical_order as instance attribute.

    A class-with-__call__ is picklable by stdlib pickle (for ProcessPoolExecutor)
    whereas a closure-returned-from-factory-def is not.
    """
    def __init__(self, canonical_order: list[str]) -> None:
        self.canonical_order = list(canonical_order)

    def __call__(self, npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
        from src.analysis.shape_adapters import sae_adapter
        return sae_adapter(
            np.asarray(npz["activations"]),
            np.asarray(npz["subject_ids"]),
            np.asarray(npz["is_val"]),
            self.canonical_order,
            mode="full",
        )


# Methods whose adapter pre-filters the attribution to canonical 516-subject
# order; recontrast_one_npz needs attribution_subject_ids=canonical_order in
# these cases (the default uses NPZ subject_ids, which is wrong for SAE because
# SAE NPZ has 2556 fold-replicated rows).
PRE_FILTERED_TO_CANONICAL: set[tuple[str, str]] = {
    ("canonical", "sae_activations"),
}


def build_adapter_dispatchers(
    canonical_order: list[str],
) -> dict[tuple[str, str], Callable[[np.lib.npyio.NpzFile], dict[str, np.ndarray]]]:
    """Return the (model_target, method) -> dispatcher map. canonical_order is
    needed for the SAE dispatcher to align val rows to the canonical 516 subjects.
    """
    return {
        ("canonical", "pathology_attention"): _pathology_dispatcher,
        ("canonical", "ccc_attention"): _ccc_dispatcher,
        ("canonical", "sae_activations"): _SAEDispatcher(canonical_order),
        ("gpath_only", "ccc_attention"): _ccc_dispatcher,
        ("multi_axis", "ccc_attention"): _ccc_dispatcher,
        # Tier-C readouts that need a shape adapter to fit the per-(CT, axis_2)
        # framework. gene_attention_gate_{hgt,ct} and pma_attention come in
        # the canonical (n_subj, n_ct, axis_2) shape and use the default
        # single-output path.
        ("canonical", "isab_attention"): _isab_dispatcher,
        ("canonical", "granular_cross_attention"): _granular_cross_dispatcher,
    }


def _filter_to_cohort(metadata: pd.DataFrame, splits_path: Path) -> pd.DataFrame:
    """Filter metadata to the 516 ROSMAP-DLPFC cohort via splits.json."""
    splits = json.loads(splits_path.read_text())
    cohort_ids: set[str] = set()
    for fold in splits.get("folds", splits.get("splits", [])):
        for k in ("train", "val", "test"):
            cohort_ids.update(str(s) for s in fold.get(k, []))
    return metadata[metadata["ROSMAP_IndividualID"].astype(str).isin(cohort_ids)].copy()


def compute_bocancea_split(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    return bocancea_stratified_split(
        metadata, id_col="ROSMAP_IndividualID",
        gpath_col="gpath", cogn_col="cogn_global",
        gpath_top_frac=0.5, cogn_quartile_frac=0.25,
    )


def compute_raw_split(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    finite = metadata.dropna(subset=["cogn_global"])
    cogn_hi = finite["cogn_global"].quantile(0.75)
    cogn_lo = finite["cogn_global"].quantile(0.25)
    resilient = finite.loc[finite["cogn_global"] >= cogn_hi, "ROSMAP_IndividualID"].tolist()
    vulnerable = finite.loc[finite["cogn_global"] <= cogn_lo, "ROSMAP_IndividualID"].tolist()
    return resilient, vulnerable


def compute_canres_split(
    metadata: pd.DataFrame, residual_csv: Path,
) -> tuple[list[str], list[str]]:
    """Top/bottom quartile of canonical-model prediction residual."""
    res_df = pd.read_csv(residual_csv)
    id_col = "ROSMAP_IndividualID" if "ROSMAP_IndividualID" in res_df.columns else res_df.columns[0]
    res_df = res_df.rename(columns={id_col: "ROSMAP_IndividualID"})
    res_df["ROSMAP_IndividualID"] = res_df["ROSMAP_IndividualID"].astype(str)
    res_df = res_df[np.isfinite(res_df["residual"])]
    cohort_ids = set(metadata["ROSMAP_IndividualID"].astype(str))
    res_df = res_df[res_df["ROSMAP_IndividualID"].isin(cohort_ids)]
    res_hi = res_df["residual"].quantile(0.75)
    res_lo = res_df["residual"].quantile(0.25)
    resilient = res_df.loc[res_df["residual"] >= res_hi, "ROSMAP_IndividualID"].tolist()
    vulnerable = res_df.loc[res_df["residual"] <= res_lo, "ROSMAP_IndividualID"].tolist()
    return resilient, vulnerable


def compute_cem_strict_split(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """CEM with treatment = top 25% raw cogn, control = bottom 25%, matching on
    age × sex × education × APOE-ε4-count × gpath-decile."""
    df = metadata.copy()
    df["apoe_e4_count"] = df["apoe_genotype"].apply(apoe_e4_count_label)
    cogn_hi = df["cogn_global"].quantile(0.75)
    cogn_lo = df["cogn_global"].quantile(0.25)
    df["__treatment"] = np.where(
        df["cogn_global"] >= cogn_hi, 1,
        np.where(df["cogn_global"] <= cogn_lo, 0, np.nan),
    )
    df = df.dropna(subset=["__treatment", "age_death", "msex", "educ",
                            "apoe_e4_count", "gpath"])
    pairs = cem_match_pairs(
        df, id_col="ROSMAP_IndividualID", treatment_col="__treatment",
        covariate_specs={
            "age_death": 4,
            "msex": "exact",
            "educ": 3,
            "apoe_e4_count": "exact",
            "gpath": 5,
        },
    )
    resilient = [t for (t, _c) in pairs]
    vulnerable = [c for (_t, c) in pairs]
    return resilient, vulnerable


def compute_cem_loose_split(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Loosened CEM coarsening to recover power on the n=516 cohort.

    Strict CEM (compute_cem_strict_split / CEM_STRICT) yields n=29/29 paired
    contrast — below the 30-subject threshold typically used for parametric
    tests. The loose variant drops educ from the exact-match (educ has the
    smallest standardized regression coefficient of the 5 clinical covariates
    that would otherwise enter the match, so dropping it buys power at minimal
    coarsening cost), coarsens age into 3 bins (was 4), coarsens gpath into
    3 bins (was 5), and uses 2-bin qcut for msex (behaviorally identical to
    "exact" since msex is binary 0/1). Target n>=50/50 paired contrast.
    """
    df = metadata.copy()
    df["apoe_e4_count"] = df["apoe_genotype"].apply(apoe_e4_count_label)
    cogn_hi = df["cogn_global"].quantile(0.75)
    cogn_lo = df["cogn_global"].quantile(0.25)
    df["__treatment"] = np.where(
        df["cogn_global"] >= cogn_hi, 1,
        np.where(df["cogn_global"] <= cogn_lo, 0, np.nan),
    )
    df = df.dropna(subset=["__treatment", "age_death", "msex", "apoe_e4_count", "gpath"])
    pairs = cem_match_pairs(
        df, id_col="ROSMAP_IndividualID", treatment_col="__treatment",
        covariate_specs={
            "age_death": 3,
            "msex": 2,
            "apoe_e4_count": "exact",
            "gpath": 3,
        },
    )
    resilient = [t for (t, _c) in pairs]
    vulnerable = [c for (_t, c) in pairs]
    return resilient, vulnerable


def compute_cem_boc_split(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """CEM matching restricted to the Bocancea high-pathology stratum."""
    df = metadata.copy()
    df["apoe_e4_count"] = df["apoe_genotype"].apply(apoe_e4_count_label)
    df = df.dropna(subset=["gpath", "cogn_global", "age_death", "msex", "educ",
                            "apoe_e4_count"])
    gpath_thresh = df["gpath"].quantile(0.5)
    high_path = df[df["gpath"] >= gpath_thresh].copy()
    cogn_hi = high_path["cogn_global"].quantile(0.75)
    cogn_lo = high_path["cogn_global"].quantile(0.25)
    high_path["__treatment"] = np.where(
        high_path["cogn_global"] >= cogn_hi, 1,
        np.where(high_path["cogn_global"] <= cogn_lo, 0, np.nan),
    )
    high_path = high_path.dropna(subset=["__treatment"])
    pairs = cem_match_pairs(
        high_path, id_col="ROSMAP_IndividualID", treatment_col="__treatment",
        covariate_specs={
            "age_death": 3,
            "msex": "exact",
            "educ": 3,
            "apoe_e4_count": "exact",
            "gpath": 3,
        },
    )
    resilient = [t for (t, _c) in pairs]
    vulnerable = [c for (_t, c) in pairs]
    return resilient, vulnerable


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--metadata-csv", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--gene-names-npy", type=Path,
                   default=_ROOT / "data/precomputed/gene_names.npy")
    p.add_argument("--splits-path", type=Path,
                   default=_ROOT / "outputs/splits.json")
    p.add_argument("--canres-csv", type=Path,
                   default=_ROOT / "outputs/canonical/interpretability/residual_per_subject.csv")
    p.add_argument("--out-base", type=Path,
                   default=_ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/subject_definition_recontrast")
    p.add_argument("--include-methods", type=str,
                   default="ct_importance,dge_wilcoxon",
                   help="Comma-separated file types to write per recontrast. "
                        "Valid: ct_importance, dge_wilcoxon, wasserstein, "
                        "dge_deseq2, ccc_binned. Default matches original "
                        "pre-extension behavior.")
    p.add_argument("--methods", type=str, default=None,
                   help="Comma-separated method names to include; default = all "
                        "NPZ_TARGETS entries")
    args = p.parse_args()
    include_methods = tuple(s.strip() for s in args.include_methods.split(",") if s.strip())
    methods_filter = (
        set(s.strip() for s in args.methods.split(",") if s.strip())
        if args.methods else None
    )
    if methods_filter:
        print(f"Filter: only running methods {sorted(methods_filter)}", flush=True)

    args.out_base.mkdir(parents=True, exist_ok=True)
    metadata_full = pd.read_csv(args.metadata_csv)
    metadata = _filter_to_cohort(metadata_full, args.splits_path)
    gene_names = list(np.load(args.gene_names_npy, allow_pickle=True))
    ct_names = list(CELL_TYPE_ORDER)
    canonical_subject_order = metadata["ROSMAP_IndividualID"].astype(str).tolist()
    adapter_dispatchers = build_adapter_dispatchers(canonical_subject_order)
    print(f"cohort filtered: {len(metadata)} subjects "
          f"(from {len(metadata_full)} in metadata.csv)", flush=True)

    splitters: dict[str, Callable[[pd.DataFrame], tuple[list[str], list[str]]]] = {
        "BOCANCEA":   compute_bocancea_split,
        "RAW":        compute_raw_split,
        # functools.partial preserves picklability for any future ProcessPoolExecutor.
        "CANRES":     functools.partial(compute_canres_split, residual_csv=args.canres_csv),
        "CEM_STRICT": compute_cem_strict_split,
        "CEM_BOC":    compute_cem_boc_split,
        "CEM_LOOSE":  compute_cem_loose_split,
    }

    summary: dict = {
        "metadata_csv": str(args.metadata_csv),
        "splits_path": str(args.splits_path),
        "n_cohort": len(metadata),
        "splitters": {},
        "skipped": [],
    }
    t_total = time.time()

    for splitter_name, splitter_fn in splitters.items():
        print(f"\n=== splitter: {splitter_name} ===", flush=True)
        try:
            resilient, vulnerable = splitter_fn(metadata)
        except Exception as e:
            print(f"  FAIL splitter: {type(e).__name__}: {e}", flush=True)
            summary["splitters"][splitter_name] = {"error": str(e)}
            continue
        print(f"  n_resilient={len(resilient)}, n_vulnerable={len(vulnerable)}",
              flush=True)
        summary["splitters"][splitter_name] = {
            "n_resilient": len(resilient),
            "n_vulnerable": len(vulnerable),
            "per_npz": {},
        }
        for model_target, method, npz_relpath, attr_key, is_3d in NPZ_TARGETS:
            if methods_filter is not None and method not in methods_filter:
                continue
            npz_path = _ROOT / npz_relpath
            out_dir = args.out_base / splitter_name / model_target / method
            if not npz_path.is_file():
                summary["skipped"].append({
                    "splitter": splitter_name, "model_target": model_target,
                    "method": method, "reason": "NPZ missing",
                    "npz_path": str(npz_path),
                })
                continue
            try:
                # Adapter dispatch: NPZs whose shape isn't (n_subj, n_ct[, n_gene])
                # produce a dict of named sub-arrays via shape_adapters; pass via
                # multi_output. The orchestrator decides per-sub-array whether
                # to apply gene_names (matched against axis-2 length), so we pass
                # gene_names always and rely on per-sub-array shape inspection.
                dispatcher = adapter_dispatchers.get((model_target, method))
                multi_output: dict[str, np.ndarray] | None = None
                attribution_subject_ids = None
                if dispatcher is not None:
                    npz_loaded = np.load(npz_path, allow_pickle=True)
                    multi_output = dispatcher(npz_loaded)
                    # SAE pre-filters to canonical 516-row order; pass that
                    # ordering so the orchestrator aligns rows correctly.
                    if (model_target, method) in PRE_FILTERED_TO_CANONICAL:
                        attribution_subject_ids = canonical_subject_order
                t_start = time.time()
                res = recontrast_one_npz(
                    npz_path=npz_path,
                    attribution_key=attr_key,
                    resilient_ids=resilient,
                    vulnerable_ids=vulnerable,
                    ct_names=ct_names,
                    gene_names=gene_names,
                    out_dir=out_dir,
                    splitter_name=splitter_name,
                    multi_output=multi_output,
                    attribution_subject_ids=attribution_subject_ids,
                    method_label=method,
                    config={
                        "model_target": model_target,
                        "method": method,
                        "npz_relpath": npz_relpath,
                        "attribution_key": attr_key,
                        "is_3d": is_3d,
                        "n_resilient_requested": len(resilient),
                        "n_vulnerable_requested": len(vulnerable),
                        "include_methods": list(include_methods),
                    },
                    runtime_sec=None,  # filled in below after the call returns
                    include_methods=include_methods,
                )
                runtime_sec = time.time() - t_start
                # Re-emit provenance with runtime_sec now that we know it.
                # (recontrast_one_npz already wrote provenance.json with runtime_sec=None;
                # we don't rewrite — the timing fidelity gain isn't worth a second I/O pass.)
                summary["splitters"][splitter_name]["per_npz"][f"{model_target}/{method}"] = res
                # Aggregate sig-counts across sub-outputs for the per-NPZ console line.
                sub_results = res.get("sub_results", {})
                total_sig_ct = sum(
                    (s.get("n_sig_ct_padj_lt_005") or 0) for s in sub_results.values()
                )
                total_sig_pairs = sum(
                    (s.get("n_sig_pairs_padj_lt_005") or 0) for s in sub_results.values()
                )
                n_sub = len(sub_results)
                print(
                    f"  {model_target}/{method}: "
                    f"sig_ct_total={total_sig_ct}, sig_pairs_total={total_sig_pairs}, "
                    f"sub_outputs={n_sub}, runtime={runtime_sec:.1f}s",
                    flush=True,
                )
            except Exception as e:
                print(f"  {model_target}/{method}: FAIL {type(e).__name__}: {e}",
                      flush=True)
                summary["skipped"].append({
                    "splitter": splitter_name, "model_target": model_target,
                    "method": method, "reason": f"{type(e).__name__}: {e}",
                })

    summary["elapsed_min"] = round((time.time() - t_total) / 60, 2)
    summary_path = args.out_base / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {summary_path}")
    print(f"total elapsed: {summary['elapsed_min']:.2f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
