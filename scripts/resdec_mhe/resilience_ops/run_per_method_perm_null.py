"""Per-method permutation empirical null driver.

For every (model_target, method) NPZ_TARGETS entry, compute a per-(CT, gene)
or per-CT empirical null via subject-label shuffling. The effect_statistic
is dispatched per (model_target, method) to match the method's natural
direction-of-effect convention (signed mean for signed attributions, abs
mean for non-negative attentions/CCC).

Iterates NPZ_TARGETS directly (not the manifest) so this can run BEFORE
populate_manifest.py — the manifest depends on this writing its outputs.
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

from src.analysis.cohort_inference.per_method_perm_null import (  # noqa: E402
    _abs_mean,
    _signed_mean,
    compute_per_method_perm_null,
)
from src.analysis.shape_adapters import (  # noqa: E402
    ccc_attention_adapter,
    pathology_attention_adapter,
    sae_adapter,
)
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

# Re-use NPZ_TARGETS + splitter functions + adapter dispatch + cohort filter
# from the recontrast runner. Importing avoids duplicating the dispatch table.
from scripts.resdec_mhe.resilience_ops.run_multi_splitter_recontrast import (  # noqa: E402
    NPZ_TARGETS,
    PRE_FILTERED_TO_CANONICAL,
    _filter_to_cohort,
    build_adapter_dispatchers,
    compute_bocancea_split,
    compute_canres_split,
    compute_cem_boc_split,
    compute_cem_loose_split,
    compute_cem_strict_split,
    compute_raw_split,
)


# Per-method effect statistic. Keys: (model_target, method). Default for any
# missing entry is _abs_mean. All Captum-family + signed-attention methods
# carry a meaningful sign, so they use _signed_mean. Pathology attention,
# CCC attention, and SAE activations are non-negative or magnitude-meaningful;
# they use _abs_mean.
_SIGNED_METHODS = {
    "captum_ig", "gradient_shap", "smoothgrad",
    "attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf",
}
_ABS_METHODS = {
    "pathology_attention", "ccc_attention", "sae_activations",
}

EFFECT_STATISTIC_DISPATCH = {}
for (mt, m, _, _, _) in NPZ_TARGETS:
    if m in _SIGNED_METHODS:
        EFFECT_STATISTIC_DISPATCH[(mt, m)] = _signed_mean
    elif m in _ABS_METHODS:
        EFFECT_STATISTIC_DISPATCH[(mt, m)] = _abs_mean
    else:
        EFFECT_STATISTIC_DISPATCH[(mt, m)] = _abs_mean


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--metadata-csv", type=Path,
                   default=_ROOT / "data/metadata_ROSMAP/metadata.csv")
    p.add_argument("--splits-path", type=Path,
                   default=_ROOT / "outputs/splits.json")
    p.add_argument("--canres-csv", type=Path,
                   default=_ROOT / "outputs/canonical/interpretability/residual_per_subject.csv")
    p.add_argument("--out-base", type=Path,
                   default=_ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/subject_definition_recontrast")
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--n-jobs", type=int, default=4)
    args = p.parse_args()

    metadata_full = pd.read_csv(args.metadata_csv)
    metadata = _filter_to_cohort(metadata_full, args.splits_path)
    canonical_subject_order = metadata["ROSMAP_IndividualID"].astype(str).tolist()
    adapter_dispatchers = build_adapter_dispatchers(canonical_subject_order)

    splitters = {
        "BOCANCEA":   compute_bocancea_split,
        "RAW":        compute_raw_split,
        "CANRES":     lambda md: compute_canres_split(md, residual_csv=args.canres_csv),
        "CEM_STRICT": compute_cem_strict_split,
        "CEM_BOC":    compute_cem_boc_split,
        "CEM_LOOSE":  compute_cem_loose_split,
    }

    summary = {"splitters": {}, "skipped": []}
    t_total = time.time()

    for splitter_name, splitter_fn in splitters.items():
        print(f"\n=== splitter: {splitter_name} ===", flush=True)
        try:
            resilient, vulnerable = splitter_fn(metadata)
        except Exception as e:
            summary["splitters"][splitter_name] = {"error": str(e)}
            print(f"  FAIL splitter: {e}", flush=True)
            continue

        for model_target, method, npz_relpath, attr_key, is_3d in NPZ_TARGETS:
            npz_path = _ROOT / npz_relpath
            if not npz_path.is_file():
                summary["skipped"].append(f"{splitter_name}/{model_target}/{method}: missing")
                continue

            t0 = time.time()
            try:
                npz = np.load(npz_path, allow_pickle=True)
                attribution_subject_ids = (
                    [str(s) for s in npz["subject_ids"]]
                    if (model_target, method) not in PRE_FILTERED_TO_CANONICAL
                    else canonical_subject_order
                )
                # Adapter dispatch: handle non-conventional NPZs by collapsing
                # via shape_adapters; for SAE we collapse to (n_subj, n_ct)
                # via mode='sum' so the perm null operates on a 2D summary.
                if (model_target, method) == ("canonical", "pathology_attention"):
                    attribution = pathology_attention_adapter(
                        np.asarray(npz["attention"]), mode="mean",
                    )
                elif method == "ccc_attention":
                    edges = [str(e) for e in npz["edge_type_order"]]
                    attribution = ccc_attention_adapter(
                        np.asarray(npz["attention"]), mode="sum_all",
                        edge_names=edges,
                    )
                elif (model_target, method) == ("canonical", "sae_activations"):
                    attribution = sae_adapter(
                        np.asarray(npz["activations"]),
                        np.asarray(npz["subject_ids"]),
                        np.asarray(npz["is_val"]),
                        canonical_subject_order,
                        mode="sum",
                    )
                else:
                    attribution = np.asarray(npz[attr_key])

                effect_stat = EFFECT_STATISTIC_DISPATCH.get(
                    (model_target, method), _abs_mean,
                )
                p_emp = compute_per_method_perm_null(
                    attribution=attribution,
                    subject_ids=attribution_subject_ids,
                    resilient_ids=resilient,
                    vulnerable_ids=vulnerable,
                    effect_statistic=effect_stat,
                    n_perm=args.n_perm,
                    seed=0,
                    n_jobs=args.n_jobs,
                )

                # Write per_method_perm_null.csv at the (splitter, model, method)
                # directory (parent of any sub-output dirs from the recontrast).
                out_dir = args.out_base / splitter_name / model_target / method
                out_dir.mkdir(parents=True, exist_ok=True)

                ct_names = list(CELL_TYPE_ORDER)
                rows = []
                if p_emp.ndim == 1:  # per-CT result
                    for ct_idx, ct in enumerate(ct_names):
                        rows.append({"cell_type": ct, "p_emp": float(p_emp[ct_idx])})
                elif p_emp.ndim == 2:  # per-(CT, gene-axis) result
                    for ct_idx, ct in enumerate(ct_names):
                        for axis_idx in range(p_emp.shape[1]):
                            rows.append({
                                "cell_type": ct,
                                "axis_2_idx": axis_idx,
                                "p_emp": float(p_emp[ct_idx, axis_idx]),
                            })
                df = pd.DataFrame(rows)
                df.to_csv(out_dir / "per_method_perm_null.csv", index=False)

                summary["splitters"].setdefault(splitter_name, {}).setdefault(
                    "per_npz", {},
                )[f"{model_target}/{method}"] = {
                    "n_perm": args.n_perm,
                    "n_sig_p_lt_005": int((df["p_emp"] < 0.05).sum()),
                    "runtime_sec": time.time() - t0,
                }
                print(
                    f"  {model_target}/{method}: "
                    f"sig (p<0.05) = {int((df['p_emp'] < 0.05).sum())}, "
                    f"runtime = {time.time() - t0:.1f}s",
                    flush=True,
                )
            except Exception as e:
                summary["skipped"].append(
                    f"{splitter_name}/{model_target}/{method}: {type(e).__name__}: {e}"
                )
                print(f"  FAIL {model_target}/{method}: {e}", flush=True)

    summary["elapsed_min"] = round((time.time() - t_total) / 60, 2)
    summary_path = args.out_base.parent / "per_method_perm_null_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {summary_path}")
    print(f"total elapsed: {summary['elapsed_min']:.2f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
