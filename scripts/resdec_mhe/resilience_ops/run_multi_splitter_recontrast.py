"""Apply multiple resilient/vulnerable subject definitions to existing per-subject attribution NPZs.

Splitters:
  1. BOCANCEA — high-pathology stratum (top 50% gpath) × top/bottom 25%
     cogn_global within (Bocancea et al. 2021 *Neurology*
     DOI:10.1212/WNL.0000000000012499).
  2. CEM_RAW — coarsened-exact matching (Iacus, King, Porro 2012
     *Polit Anal* DOI:10.1093/pan/mpr013) on age × sex × education ×
     APOE-ε4-count × gpath-decile; treatment=top-25% raw cogn,
     control=bottom-25%.
  3. CEM_BOC — CEM matching restricted to the Bocancea high-pathology
     stratum (stratum restriction + within-stratum confounder matching).
  4. RAW — top/bottom 25% of raw cogn_global (n=129 each).
  5. CANRES — top/bottom 25% of canonical ResDec-MHE prediction residual
     (cogn − model-predicted cogn). r(canonical_residual, raw_cogn)≈0.745
     vs r(gpath-only-residual, raw_cogn)=0.881; closer to the
     "comprehensive cognitive model" alternative recommended by Elman et al.
     2022 *Alzheimers Res Ther* (PMID:35879736).

Outputs per (splitter, model_target, method): ct_importance.csv,
dge_wilcoxon.csv (3D NPZs only), split_subjects.json. Plus a top-level
summary.json aggregating sig-counts.

Total wall: ~5-15 minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
]


# ADAPTER_FACTORIES dispatch: maps (model_target, method) to a callable that
# takes the loaded NPZ object and returns a dict of named sub-arrays. Each
# sub-array is recontrasted into its own subdirectory, preserving per-head /
# per-edge / per-feature granularity. NPZ_TARGETS without an entry here are
# treated as conventional (n_subj, n_ct[, n_gene]) arrays — single output.
def _pathology_dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    from src.analysis.shape_adapters import pathology_attention_adapter
    return pathology_attention_adapter(np.asarray(npz["attention"]), mode="full")


def _ccc_dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    from src.analysis.shape_adapters import ccc_attention_adapter
    edges = [str(e) for e in npz["edge_type_order"]]
    return ccc_attention_adapter(np.asarray(npz["attention"]), mode="full", edge_names=edges)


def _sae_dispatcher_factory(canonical_order: list[str]):
    """Returns a closure that filters SAE activations to per-subject val rows
    aligned to canonical_order, then applies the full mode (sum + per_feature)."""
    def dispatcher(npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
        from src.analysis.shape_adapters import sae_adapter
        return sae_adapter(
            np.asarray(npz["activations"]),
            np.asarray(npz["subject_ids"]),
            np.asarray(npz["is_val"]),
            canonical_order,
            mode="full",
        )
    return dispatcher


def build_adapter_factories(canonical_order: list[str]) -> dict[tuple[str, str], object]:
    """Return the (model_target, method) -> dispatcher map. canonical_order is
    needed for the SAE dispatcher to align val rows to the canonical 516 subjects.
    """
    return {
        ("canonical", "pathology_attention"): _pathology_dispatcher,
        ("canonical", "ccc_attention"): _ccc_dispatcher,
        ("canonical", "sae_activations"): _sae_dispatcher_factory(canonical_order),
        ("gpath_only", "ccc_attention"): _ccc_dispatcher,
        ("multi_axis", "ccc_attention"): _ccc_dispatcher,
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


def compute_cem_raw_split(metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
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

    Strict CEM (compute_cem_raw_split / CEM_STRICT) yields n=29/29, well below
    the 30-subject threshold for many parametric tests. The loose variant:
    drops educ from the exact-match (educ contributes <2% out-of-sample
    variance per the EXP-038 sex-disparity-reframe analysis); coarsens age
    into 3 bins (was 4); coarsens sex into 2 bins via qcut (was exact); coarsens
    gpath into 3 bins (was 5). Target n>=50/50 paired contrast.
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
    args = p.parse_args()

    args.out_base.mkdir(parents=True, exist_ok=True)
    metadata_full = pd.read_csv(args.metadata_csv)
    metadata = _filter_to_cohort(metadata_full, args.splits_path)
    gene_names = list(np.load(args.gene_names_npy, allow_pickle=True))
    ct_names = list(CELL_TYPE_ORDER)
    canonical_subject_order = metadata["ROSMAP_IndividualID"].astype(str).tolist()
    adapter_factories = build_adapter_factories(canonical_subject_order)
    print(f"cohort filtered: {len(metadata)} subjects "
          f"(from {len(metadata_full)} in metadata.csv)", flush=True)

    splitters: dict[str, callable] = {
        "BOCANCEA":   compute_bocancea_split,
        "RAW":        compute_raw_split,
        "CANRES":     lambda md: compute_canres_split(md, args.canres_csv),
        "CEM_STRICT": compute_cem_raw_split,    # rename of CEM_RAW for clarity
        "CEM_BOC":    compute_cem_boc_split,    # Bocancea-stratified + matched
        "CEM_LOOSE":  compute_cem_loose_split,  # power-recovered variant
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
                # multi_output. Conventional NPZs use the single-output path.
                adapter = adapter_factories.get((model_target, method))
                multi_output = None
                gene_names_for_call = gene_names if is_3d else None
                if adapter is not None:
                    npz_loaded = np.load(npz_path, allow_pickle=True)
                    multi_output = adapter(npz_loaded)
                    # All adapter outputs collapse to 2D (n_subj, n_ct) or 3D
                    # (n_subj, n_ct, n_aux). Inspect first sub-array to decide
                    # whether gene_names should be passed (3D path).
                    first_arr = next(iter(multi_output.values()))
                    gene_names_for_call = (
                        gene_names if first_arr.ndim == 3 else None
                    )
                res = recontrast_one_npz(
                    npz_path=npz_path,
                    attribution_key=attr_key,
                    resilient_ids=resilient,
                    vulnerable_ids=vulnerable,
                    ct_names=ct_names,
                    gene_names=gene_names_for_call,
                    out_dir=out_dir,
                    splitter_name=splitter_name,
                    multi_output=multi_output,
                )
                summary["splitters"][splitter_name]["per_npz"][f"{model_target}/{method}"] = res
                print(f"  {model_target}/{method}: "
                      f"sig_ct={res['n_sig_ct_padj_lt_005']}, "
                      f"sig_pairs={res['n_sig_pairs_padj_lt_005']}",
                      flush=True)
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
