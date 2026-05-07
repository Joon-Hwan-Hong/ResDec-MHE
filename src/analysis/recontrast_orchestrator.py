"""Recontrast existing per-subject attribution NPZs against new subject groups.

Reads a per-subject attribution NPZ (Captum IG, GradientSHAP, SmoothGrad,
or one of the 5 attention methods), applies a pre-computed resilient /
vulnerable subject split, and writes per-CT and per-(CT, gene) effect
tables to an output directory.

The function takes pre-computed subject-id lists rather than splitter
parameters so the same orchestrator works for any splitter (Bocancea
stratification, coarsened-exact matching, raw quantile, etc.). The runner
script computes ``(resilient, vulnerable)`` once per splitter and loops
over NPZs.

For NPZs whose shape is not (n_subj, n_ct[, n_gene]) the runner uses an
adapter (``src.analysis.shape_adapters``) and passes the dict-of-named-arrays
result via the ``multi_output`` parameter. In multi-output mode each named
sub-array is recontrasted into its own subdirectory; ``split_subjects.json``
is written once at the parent ``out_dir`` (subjects are identical across
sub-outputs) and ``provenance.json`` is written per sub-output bundle.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.analysis.differential import recontrast_attribution_with_subject_groups


def _write_provenance_json(
    out_dir: Path,
    *,
    method: str,
    splitter_name: str,
    config: dict[str, Any],
    deps: dict[str, str] | None = None,
    lit_citations: list[dict[str, str]] | None = None,
    runtime_sec: float | None = None,
) -> Path:
    """Write a provenance.json co-located with the recontrast outputs."""
    payload = {
        "method": method,
        "splitter": splitter_name,
        "config": config,
        "deps": deps or {},
        "lit_citations": lit_citations or [],
        "produced_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "runtime_sec": runtime_sec,
    }
    path = out_dir / "provenance.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def recontrast_one_npz(
    *,
    npz_path: Path,
    attribution_key: str,
    resilient_ids: Sequence[str],
    vulnerable_ids: Sequence[str],
    ct_names: Sequence[str],
    gene_names: Sequence[str] | None,
    out_dir: Path,
    splitter_name: str = "unspecified",
    splitter_params: dict | None = None,
    multi_output: dict[str, np.ndarray] | None = None,
) -> dict:
    """Apply a pre-computed resilient/vulnerable split to a single attribution NPZ.

    Parameters
    ----------
    npz_path : Path
        Path to the per-subject attribution NPZ. Must contain a
        ``subject_ids`` key and the array under ``attribution_key``.
    attribution_key : str
        Name of the array key inside the NPZ (e.g., "attributions",
        "attribution", "attnlrp", "gmar").
    resilient_ids, vulnerable_ids : Sequence[str]
        Pre-computed subject-id lists (any splitter: Bocancea, CEM, raw
        quartile, etc.). Subjects not in the NPZ's subject_ids are dropped
        with a count returned in ``split_subjects.json`` for audit.
    ct_names : Sequence[str]
        Cell-type names matching ``attribution.shape[1]``.
    gene_names : Sequence[str] | None
        Gene names matching ``attribution.shape[2]``; pass ``None`` for 2D
        attributions (CT-only methods like AttnLRP / GMAR / GAF).
    out_dir : Path
        Output directory. Files written:
        - ``ct_importance.csv``
        - ``dge_wilcoxon.csv`` (only for 3D attribution + non-None gene_names)
        - ``split_subjects.json`` (resilient + vulnerable id lists + provenance)
    splitter_name : str
        For provenance only — recorded in ``split_subjects.json``.
    splitter_params : dict | None
        For provenance only — recorded in ``split_subjects.json``.

    Returns
    -------
    dict with: n_resilient, n_vulnerable, n_sig_ct, n_sig_pairs (if 3D),
    out_paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(npz_path, allow_pickle=True)
    subject_ids = [str(s) for s in npz["subject_ids"]]

    # Restrict to subjects present in the NPZ (defensive)
    subj_set = set(subject_ids)
    resilient_in_npz = [s for s in resilient_ids if s in subj_set]
    vulnerable_in_npz = [s for s in vulnerable_ids if s in subj_set]

    # Build the iteration: in multi_output mode, treat each named sub-array as
    # its own recontrast under out_dir/<sub_name>/. In single-output mode, use
    # attribution_key from the NPZ and write directly under out_dir/.
    if multi_output is not None:
        sub_arrays = multi_output
    else:
        sub_arrays = {"": np.asarray(npz[attribution_key])}

    sub_results: dict[str, dict[str, Any]] = {}
    for sub_name, attribution in sub_arrays.items():
        sub_dir = out_dir / sub_name if sub_name else out_dir
        sub_dir.mkdir(parents=True, exist_ok=True)

        result_tables = recontrast_attribution_with_subject_groups(
            attribution=attribution,
            subject_ids=subject_ids,
            resilient_ids=resilient_in_npz,
            vulnerable_ids=vulnerable_in_npz,
            ct_names=ct_names,
            gene_names=gene_names,
        )

        ct_path = sub_dir / "ct_importance.csv"
        result_tables["ct_importance"].to_csv(ct_path, index=False)
        n_sig_ct = int((result_tables["ct_importance"]["padj_bh"] < 0.05).sum())

        out_paths: dict[str, str] = {"ct_importance": str(ct_path)}
        n_sig_pairs: int | None = None
        if "dge_wilcoxon" in result_tables:
            dge_path = sub_dir / "dge_wilcoxon.csv"
            result_tables["dge_wilcoxon"].to_csv(dge_path, index=False)
            out_paths["dge_wilcoxon"] = str(dge_path)
            n_sig_pairs = int((result_tables["dge_wilcoxon"]["padj_bh"] < 0.05).sum())

        sub_results[sub_name or "default"] = {
            "n_sig_ct_padj_lt_005": n_sig_ct,
            "n_sig_pairs_padj_lt_005": n_sig_pairs,
            "out_paths": out_paths,
        }

    # split_subjects.json is identical across sub-outputs (same subject IDs);
    # write once at the parent out_dir to avoid N copies of the same data.
    split_path = out_dir / "split_subjects.json"
    split_path.write_text(json.dumps({
        "splitter": splitter_name,
        "splitter_params": splitter_params or {},
        "resilient_ids": resilient_in_npz,
        "vulnerable_ids": vulnerable_in_npz,
        "n_resilient": len(resilient_in_npz),
        "n_vulnerable": len(vulnerable_in_npz),
        "n_resilient_dropped_for_npz_absence": len(resilient_ids) - len(resilient_in_npz),
        "n_vulnerable_dropped_for_npz_absence": len(vulnerable_ids) - len(vulnerable_in_npz),
        "npz_path": str(npz_path),
        "attribution_key": attribution_key,
        "sub_outputs": sorted(k for k in sub_arrays if k),
    }, indent=2))

    return {
        "n_resilient": len(resilient_in_npz),
        "n_vulnerable": len(vulnerable_in_npz),
        "split_subjects": str(split_path),
        "sub_results": sub_results,
    }
