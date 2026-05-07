"""Verify all NPZs needed by the resilience operationalization analysis exist
with correct shape, required keys, and (for CCC) matching edge_type_order
across canonical / variant model targets.

Uses np.load with mmap_mode='r' for header-only checks (no full data load).
Exits 1 on any failure with a specific error message; exits 0 when all NPZs pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]


# 9 unique NPZ files. The multi_axis attention_attribution NPZ packs 5 method
# arrays (attnlrp, gmar, gaf_af, gaf_gf, gaf_agf) into a single physical file,
# so the count of ``EXPECTED_NPZS`` entries (9) is smaller than the count of
# downstream NPZ_TARGETS (13) declared by run_multi_splitter_recontrast.py.
# (path_relative_to_root, expected_shape_or_None, required_keys, primary_key, description)
EXPECTED_NPZS: list[tuple[str, tuple[int, ...] | None, list[str], str, str]] = [
    # Canonical model
    ("outputs/canonical/interpretability/pathology_attention_per_subject.npz",
     (516, 4, 31), ["attention", "subject_ids", "fold"], "attention",
     "canonical pathology attention"),
    ("outputs/canonical/interpretability/ccc/per_subject_ccc_attention.npz",
     (516, 31, 31, 5), ["attention", "subject_ids", "edge_type_order"], "attention",
     "canonical CCC attention"),
    ("outputs/canonical/sae/activations_fused_all_folds.npz",
     None, ["activations", "subject_ids", "is_val", "fold_indices"], "activations",
     "canonical SAE activations"),
    # gpath_only variant
    ("outputs/canonical/cogn_residual/gpath_only/interpretability/ccc/per_subject_ccc_attention.npz",
     (516, 31, 31, 5), ["attention", "subject_ids", "edge_type_order"], "attention",
     "gpath_only CCC attention"),
    # multi_axis variant — captum + captum_robustness + attention + ccc
    ("outputs/canonical/cogn_residual/multi_axis/interpretability/captum_ig/composite_attributions.npz",
     None, ["attributions", "subject_ids"], "attributions",
     "multi_axis Captum IG"),
    ("outputs/canonical/cogn_residual/multi_axis/interpretability/captum_robustness/gradientshap_attributions.npz",
     None, ["attributions", "subject_ids"], "attributions",
     "multi_axis GradientShap"),
    ("outputs/canonical/cogn_residual/multi_axis/interpretability/captum_robustness/smoothgrad_attributions.npz",
     None, ["attributions", "subject_ids"], "attributions",
     "multi_axis SmoothGrad"),
    ("outputs/canonical/cogn_residual/multi_axis/interpretability/attention_attribution/per_subject_attribution.npz",
     None, ["attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf", "subject_ids"], "attnlrp",
     "multi_axis attention attribution (5 keys)"),
    ("outputs/canonical/cogn_residual/multi_axis/interpretability/ccc/per_subject_ccc_attention.npz",
     (516, 31, 31, 5), ["attention", "subject_ids", "edge_type_order"], "attention",
     "multi_axis CCC attention"),
]


def _check_npz(rel_path: str, shape: tuple[int, ...] | None,
               required_keys: list[str], primary_key: str, description: str) -> list[str]:
    """Return list of failure messages for one NPZ. Empty list = pass."""
    full = _ROOT / rel_path
    failures: list[str] = []
    if not full.is_file():
        failures.append(f"FAIL: {description} — file missing at {full}")
        return failures
    try:
        n = np.load(full, allow_pickle=True, mmap_mode="r")
    except Exception as exc:
        failures.append(f"FAIL: {description} — load error: {type(exc).__name__}: {exc}")
        return failures
    for key in required_keys:
        if key not in n.files:
            failures.append(f"FAIL: {description} — missing required key {key!r}")
    if shape is not None and primary_key in n.files:
        actual = np.asarray(n[primary_key]).shape
        if actual != shape:
            failures.append(
                f"FAIL: {description} — shape mismatch on {primary_key!r}: "
                f"expected {shape}, got {actual}"
            )
    return failures


def _check_ccc_edge_consistency() -> list[str]:
    """All CCC NPZs across canonical / gpath_only / multi_axis must share edge_type_order."""
    ccc_paths = [
        ("outputs/canonical/interpretability/ccc/per_subject_ccc_attention.npz", "canonical"),
        ("outputs/canonical/cogn_residual/gpath_only/interpretability/ccc/per_subject_ccc_attention.npz", "gpath_only"),
        ("outputs/canonical/cogn_residual/multi_axis/interpretability/ccc/per_subject_ccc_attention.npz", "multi_axis"),
    ]
    canonical_edges: list[str] | None = None
    failures: list[str] = []
    for rel, label in ccc_paths:
        full = _ROOT / rel
        if not full.is_file():
            continue
        try:
            n = np.load(full, allow_pickle=True)
            edges = [str(e) for e in n["edge_type_order"]]
        except (KeyError, OSError) as exc:
            failures.append(f"FAIL: CCC {label} edge_type_order unreadable: {exc}")
            continue
        if canonical_edges is None and label == "canonical":
            canonical_edges = edges
        elif canonical_edges is not None and edges != canonical_edges:
            failures.append(
                f"FAIL: CCC {label} edge_type_order differs from canonical: "
                f"got {edges}, canonical {canonical_edges}"
            )
    return failures


def main() -> int:
    failures: list[str] = []
    for rel_path, shape, keys, primary_key, desc in EXPECTED_NPZS:
        failures.extend(_check_npz(rel_path, shape, keys, primary_key, desc))
    failures.extend(_check_ccc_edge_consistency())

    if failures:
        for f in failures:
            print(f)
        print(f"\n{len(failures)} failures — resolve before running downstream analyses")
        return 1
    print(f"Preflight OK: all {len(EXPECTED_NPZS)} NPZs verified + CCC edge_type_order consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
