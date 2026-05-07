"""Tier-B Bocancea-recontrast runner.

Loops over the existing per-subject attribution NPZs (canonical + variant
gpath_only) and re-aggregates each under the Bocancea-stratified
resilient/vulnerable split (high-pathology stratum × top/bottom raw-cogn
quartile within), per Bocancea et al. 2021 *Neurology*
(DOI:10.1212/WNL.0000000000012499). This addresses Elman 2022's residual-cogn
correlation critique (PMID:35879736) by restricting the contrast population
instead of pre-regressing.

For each (model_target, method) combination, writes per-CT and per-(CT, gene)
effect tables to ``outputs/canonical/cogn_residual/recontrast_bocancea/``.
A top-level ``summary.json`` aggregates per-method n_sig counts.

Cost: ~3-5 minutes wall (no model rerun; just NPZ I/O + statsmodels).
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
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--metadata-csv", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--gene-names-npy", type=Path,
                   default=_ROOT / "data/precomputed/gene_names.npy")
    p.add_argument("--out-base", type=Path,
                   default=_ROOT / "outputs/canonical/cogn_residual/recontrast_bocancea")
    p.add_argument("--gpath-top-frac", type=float, default=0.5)
    p.add_argument("--cogn-quartile-frac", type=float, default=0.25)
    args = p.parse_args()

    args.out_base.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.metadata_csv)
    gene_names = list(np.load(args.gene_names_npy, allow_pickle=True))
    ct_names = list(CELL_TYPE_ORDER)

    summary: dict = {
        "splitter": "bocancea_stratified",
        "gpath_top_frac": args.gpath_top_frac,
        "cogn_quartile_frac": args.cogn_quartile_frac,
        "metadata_csv": str(args.metadata_csv),
        "per_target_method": {},
        "skipped": [],
    }

    t0 = time.time()
    for model_target, method, npz_relpath, attr_key, is_3d in NPZ_TARGETS:
        npz_path = _ROOT / npz_relpath
        out_dir = args.out_base / model_target / method
        if not npz_path.is_file():
            print(f"SKIP {model_target}/{method}: NPZ missing at {npz_path}",
                  flush=True)
            summary["skipped"].append({
                "model_target": model_target, "method": method,
                "reason": "NPZ missing", "npz_path": str(npz_path),
            })
            continue
        print(f"=== {model_target}/{method} ===", flush=True)
        try:
            res = recontrast_one_npz(
                npz_path=npz_path,
                attribution_key=attr_key,
                metadata_df=metadata,
                id_col="ROSMAP_IndividualID",
                gpath_col="gpath",
                cogn_col="cogn_global",
                ct_names=ct_names,
                gene_names=gene_names if is_3d else None,
                out_dir=out_dir,
                gpath_top_frac=args.gpath_top_frac,
                cogn_quartile_frac=args.cogn_quartile_frac,
            )
            summary["per_target_method"][f"{model_target}/{method}"] = res
            print(f"  n_resilient={res['n_resilient']}, "
                  f"n_vulnerable={res['n_vulnerable']}, "
                  f"n_sig_ct={res['n_sig_ct_padj_lt_005']}, "
                  f"n_sig_pairs={res['n_sig_pairs_padj_lt_005']}", flush=True)
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}", flush=True)
            summary["skipped"].append({
                "model_target": model_target, "method": method,
                "reason": f"{type(e).__name__}: {e}",
                "npz_path": str(npz_path),
            })

    summary["elapsed_min"] = round((time.time() - t0) / 60, 2)
    summary_path = args.out_base / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {summary_path}")
    print(f"total elapsed: {summary['elapsed_min']:.2f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
