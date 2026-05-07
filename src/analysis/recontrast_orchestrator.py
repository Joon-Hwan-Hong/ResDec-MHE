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
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.analysis.differential import recontrast_attribution_with_subject_groups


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
    attribution = np.asarray(npz[attribution_key])

    # Restrict to subjects present in the NPZ (defensive)
    subj_set = set(subject_ids)
    resilient_in_npz = [s for s in resilient_ids if s in subj_set]
    vulnerable_in_npz = [s for s in vulnerable_ids if s in subj_set]

    result_tables = recontrast_attribution_with_subject_groups(
        attribution=attribution,
        subject_ids=subject_ids,
        resilient_ids=resilient_in_npz,
        vulnerable_ids=vulnerable_in_npz,
        ct_names=ct_names,
        gene_names=gene_names,
    )

    ct_path = out_dir / "ct_importance.csv"
    result_tables["ct_importance"].to_csv(ct_path, index=False)
    n_sig_ct = int((result_tables["ct_importance"]["padj_bh"] < 0.05).sum())

    out_paths = {"ct_importance": str(ct_path)}
    n_sig_pairs = None
    if "dge_wilcoxon" in result_tables:
        dge_path = out_dir / "dge_wilcoxon.csv"
        result_tables["dge_wilcoxon"].to_csv(dge_path, index=False)
        out_paths["dge_wilcoxon"] = str(dge_path)
        n_sig_pairs = int(
            (result_tables["dge_wilcoxon"]["padj_bh"] < 0.05).sum()
        )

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
    }, indent=2))
    out_paths["split_subjects"] = str(split_path)

    return {
        "n_resilient": len(resilient_in_npz),
        "n_vulnerable": len(vulnerable_in_npz),
        "n_sig_ct_padj_lt_005": n_sig_ct,
        "n_sig_pairs_padj_lt_005": n_sig_pairs,
        "out_paths": out_paths,
    }
