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

from src.analysis.differential import (
    binned_subgroup_ccc,
    binned_subgroup_dge_deseq2,
    recontrast_attribution_with_subject_groups,
)
from src.analysis.resilience_distributional import wasserstein_per_celltype


def _attribution_to_deseq2_counts(attribution: np.ndarray) -> np.ndarray:
    """Rescale signed-float attribution to non-negative integer counts for DESeq2.

    Pipeline: |attribution| → per-subject unit-max normalize → multiply by
    10_000 → round to int. Treats attribution magnitude as proxy for
    "expression intensity"; the per-subject unit-max removes subject-level
    scale differences (analogous to size-factor normalization in DE pipelines)
    before the integer rescale. The 10_000 multiplier is large enough that
    integer round-off error is negligible AND small enough that DESeq2's
    mean-variance estimation isn't swamped by extreme counts.

    Approximate rank-order preservation within a subject: the rounding step
    can map distinct nearby values to the same integer (e.g., 0.000005 and
    0.000015 both round to 0), so identical-rank ties at the integer boundary
    are possible but rare with the 10_000 multiplier.

    SIGN INFORMATION IS DISCARDED via the np.abs() step. Downstream
    log2_fold_change reports differences in attribution MAGNITUDE between
    resilient and vulnerable, not differences in attribution DIRECTION. Methods
    that need signed-direction analysis should bypass this rescaling and use
    signed-attribution-aware tests instead (e.g., per-method permutation null
    with a signed effect_statistic, see Task 7b in the plan).

    Alternative methods (NOT used by default): limma+voom on log(|x|+1),
    rank-transform, or skipping DESeq2 entirely for attribution data.
    """
    if attribution.ndim != 3:
        raise ValueError(
            f"expected 3D attribution (n_subj, n_ct, n_gene); got ndim={attribution.ndim}"
        )
    abs_attr = np.abs(attribution).astype(np.float64)
    # Per-subject unit-max: divide each subject's slice by its global max.
    # If a subject's slice is all-zero, leave as zero (no rescale; row of zeros).
    n_subj = abs_attr.shape[0]
    rescaled = np.zeros_like(abs_attr)
    for i in range(n_subj):
        slice_max = abs_attr[i].max()
        if slice_max > 0:
            rescaled[i] = abs_attr[i] / slice_max
    counts = np.rint(rescaled * 10_000).astype(np.int64)
    return counts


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
    attribution_subject_ids: Sequence[str] | None = None,
    method_label: str | None = None,
    config: dict | None = None,
    deps: dict[str, str] | None = None,
    lit_citations: list[dict[str, str]] | None = None,
    runtime_sec: float | None = None,
    include_methods: tuple[str, ...] = ("ct_importance", "dge_wilcoxon"),
) -> dict:
    """Apply a pre-computed resilient/vulnerable split to a single attribution NPZ.

    Parameters
    ----------
    npz_path
        Path to the per-subject attribution NPZ. Must contain a ``subject_ids``
        key and the array under ``attribution_key``.
    attribution_key
        Name of the array key inside the NPZ (e.g., "attributions",
        "attribution", "attnlrp", "gmar").
    resilient_ids, vulnerable_ids
        Pre-computed subject-id lists (any splitter: Bocancea, CEM, raw
        quartile, etc.). Subjects not in the NPZ's subject_ids are dropped
        with a count returned in ``split_subjects.json`` for audit.
    ct_names
        Cell-type names matching ``attribution.shape[1]``.
    gene_names
        Default 3rd-axis label list when ``attribution.shape[2]`` is the gene
        axis. For sub-arrays whose 3rd axis is NOT the gene axis (e.g., CCC
        per-edge has tgt-CT on axis-2; SAE per_feature has SAE-feature on
        axis-2) pass ``None`` for that sub-output via the
        ``gene_names_per_sub`` semantics implicit in the multi_output dispatch:
        for now, this function decides per-sub-array whether to call dge_wilcoxon
        based on actual ``ndim``. (See note below.)
    out_dir
        Output directory.
    splitter_name, splitter_params
        Provenance metadata recorded in ``split_subjects.json``.
    multi_output
        If set, each (sub_name, sub_array) is recontrasted into ``out_dir/<sub_name>/``;
        ``split_subjects.json`` is written once at ``out_dir/``.
        ``provenance.json`` is written per sub-output dir.
    attribution_subject_ids
        Subject IDs aligned to the rows of the multi_output sub-arrays. Required
        when ``multi_output`` is set AND the sub-array row count differs from the
        NPZ's ``subject_ids`` length (e.g., SAE has 2556 raw rows, but the SAE
        adapter pre-filters to 516 canonical-ordered rows). When ``None``, the
        NPZ's ``subject_ids`` is used (correct for pathology + CCC).
    method_label
        Method name for the ``provenance.json`` record (e.g., "captum_ig",
        "ccc_attention"). Falls back to ``attribution_key`` when ``None``.
    config, deps, lit_citations, runtime_sec
        Provenance metadata for ``provenance.json``. ``config`` is the per-method
        configuration dict (used by ``manifest.config_hash_of`` for staleness).
    include_methods
        Tuple of file types to write per recontrast. Valid values:
        ``"ct_importance"``, ``"dge_wilcoxon"``, ``"wasserstein"``,
        ``"dge_deseq2"``. Default is ``("ct_importance", "dge_wilcoxon")`` —
        the original pre-extension behavior. ``"wasserstein"`` and
        ``"dge_deseq2"`` are only emitted when the sub-array is 3D AND its
        axis-2 length matches ``gene_names`` (the gene-axis check).

    Returns
    -------
    dict with keys: ``n_resilient``, ``n_vulnerable``, ``split_subjects``,
    ``sub_results``. The ``sub_results`` dict is keyed by sub-output name
    (``"default"`` in single-output mode) and maps to per-sub-output stats:
    ``n_sig_ct_padj_lt_005``, ``n_sig_pairs_padj_lt_005`` (None when the
    sub-array ndim makes dge_wilcoxon inapplicable), ``out_paths``.

    Files written
    -------------
    - ``out_dir/<sub_name>/ct_importance.csv`` per sub-array (or
      ``out_dir/ct_importance.csv`` in single-output mode).
    - ``out_dir/<sub_name>/dge_wilcoxon.csv`` per sub-array whose 3rd axis is
      the gene axis (skipped for 2D sub-arrays AND for 3D sub-arrays whose
      axis-3 is not gene-aligned: see the per-sub-array ndim check below).
    - ``out_dir/<sub_name>/provenance.json`` per sub-output dir.
    - ``out_dir/split_subjects.json`` written ONCE at the parent.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(npz_path, allow_pickle=True)
    npz_subject_ids = [str(s) for s in npz["subject_ids"]]

    # Choose which subject_ids the multi_output sub-arrays are aligned to.
    # Most NPZs and adapters preserve NPZ row order (pathology, CCC). The SAE
    # adapter pre-filters to canonical 516-subject order; the runner passes
    # canonical_order via ``attribution_subject_ids`` for that case.
    if multi_output is not None and attribution_subject_ids is not None:
        attribution_ids = [str(s) for s in attribution_subject_ids]
    else:
        attribution_ids = npz_subject_ids

    # Restrict requested split subjects to those actually present in the
    # attribution row alignment (defensive).
    attribution_set = set(attribution_ids)
    resilient_in_attr = [s for s in resilient_ids if s in attribution_set]
    vulnerable_in_attr = [s for s in vulnerable_ids if s in attribution_set]

    if multi_output is not None:
        if not multi_output:
            raise ValueError("multi_output is empty; no sub-arrays to recontrast")
        sub_arrays = multi_output
    else:
        sub_arrays = {"": np.asarray(npz[attribution_key])}

    # Hoist set constructions out of per-iteration loops (O(n) once vs O(n^2)).
    resilient_set = set(resilient_in_attr)
    vulnerable_set = set(vulnerable_in_attr)

    sub_results: dict[str, dict[str, Any]] = {}
    for sub_name, attribution in sub_arrays.items():
        sub_dir = out_dir / sub_name if sub_name else out_dir
        sub_dir.mkdir(parents=True, exist_ok=True)

        # Per-sub-array dispatch:
        #   - 2D (n_subj, n_ct): pass straight through; ct_importance only.
        #   - 3D with axis-2 == n_gene (Captum, GradientShap, SmoothGrad,
        #     gene_gate): pass gene_names; ct_importance + dge_wilcoxon.
        #   - 3D with axis-2 != n_gene (CCC per-edge tgt-CT axis; SAE
        #     per_feature SAE-feature axis): collapse axis-2 via mean(|·|)
        #     to (n_subj, n_ct), then run ct_importance only. The collapse
        #     preserves CT ranking but loses per-axis-2 detail; that's the
        #     correct trade-off because gene_names from the canonical pipeline
        #     doesn't apply to these axes.
        sub_gene_names: Sequence[str] | None = None
        attribution_for_call = attribution
        if attribution.ndim == 3:
            if gene_names is not None and attribution.shape[2] == len(gene_names):
                sub_gene_names = gene_names
            else:
                attribution_for_call = np.abs(attribution).mean(axis=2)

        result_tables = recontrast_attribution_with_subject_groups(
            attribution=attribution_for_call,
            subject_ids=attribution_ids,
            resilient_ids=resilient_in_attr,
            vulnerable_ids=vulnerable_in_attr,
            ct_names=ct_names,
            gene_names=sub_gene_names,
        )

        out_paths: dict[str, str] = {}
        n_sig_ct: int | None = None
        n_sig_pairs: int | None = None
        n_sig_pairs_dge_deseq2: int | None = None
        mean_wasserstein_per_ct: float | None = None

        if "ct_importance" in include_methods:
            ct_path = sub_dir / "ct_importance.csv"
            result_tables["ct_importance"].to_csv(ct_path, index=False)
            n_sig_ct = int((result_tables["ct_importance"]["padj_bh"] < 0.05).sum())
            out_paths["ct_importance"] = str(ct_path)
        if "dge_wilcoxon" in include_methods and "dge_wilcoxon" in result_tables:
            dge_path = sub_dir / "dge_wilcoxon.csv"
            result_tables["dge_wilcoxon"].to_csv(dge_path, index=False)
            out_paths["dge_wilcoxon"] = str(dge_path)
            n_sig_pairs = int((result_tables["dge_wilcoxon"]["padj_bh"] < 0.05).sum())
        if "wasserstein" in include_methods and attribution_for_call.ndim == 3 and sub_gene_names is not None:
            # W-1 on signed attribution interprets as "attribution distribution shift"
            # rather than "expression distribution shift" — the helper is designed
            # for pseudobulk expression but the math (per-(CT, gene) distance between
            # resilient and vulnerable subject samples) is well-defined for any
            # continuous-valued (n_subj, n_ct, n_gene) tensor.
            is_res_bool = np.array(
                [s in resilient_set for s in attribution_ids],
                dtype=bool,
            )
            wass_df = wasserstein_per_celltype(
                attribution_for_call,
                is_resilient=is_res_bool,
                cell_type_names=ct_names,
                gene_names=sub_gene_names,
                return_full=True,
            )
            wass_path = sub_dir / "wasserstein.csv"
            wass_df.to_csv(wass_path, index=False)
            out_paths["wasserstein"] = str(wass_path)
            if not wass_df.empty:
                mean_wasserstein_per_ct = float(wass_df["wasserstein_1"].mean())
        if (
            "ccc_binned" in include_methods
            and attribution.ndim == 3  # use UN-collapsed array (per-edge sub-array is 3D)
            and attribution.shape[1] == attribution.shape[2]
            and attribution.shape[1] == len(ct_names)
        ):
            # CCC per-edge sub-arrays have shape (n_subj, n_ct, n_ct) where
            # axis-1 is src CT and axis-2 is tgt CT. Mann-Whitney per (src, tgt)
            # pair between resilient and vulnerable subjects via binned_subgroup_ccc.
            res_idx_ccc = np.array(
                [i for i, s in enumerate(attribution_ids) if s in resilient_set],
                dtype=int,
            )
            vul_idx_ccc = np.array(
                [i for i, s in enumerate(attribution_ids) if s in vulnerable_set],
                dtype=int,
            )
            ccc_df = binned_subgroup_ccc(
                attribution,
                resilient_idx=res_idx_ccc,
                vulnerable_idx=vul_idx_ccc,
                ct_names=ct_names,
            )
            ccc_path = sub_dir / "ccc_binned.csv"
            ccc_df.to_csv(ccc_path, index=False)
            out_paths["ccc_binned"] = str(ccc_path)
        if "dge_deseq2" in include_methods and attribution_for_call.ndim == 3 and sub_gene_names is not None:
            # Rescale attribution to integer counts for DESeq2 (per plan default).
            counts = _attribution_to_deseq2_counts(attribution_for_call)
            res_idx = np.array(
                [i for i, s in enumerate(attribution_ids) if s in resilient_set],
                dtype=int,
            )
            vul_idx = np.array(
                [i for i, s in enumerate(attribution_ids) if s in vulnerable_set],
                dtype=int,
            )
            deseq2_df = binned_subgroup_dge_deseq2(
                counts,
                resilient_idx=res_idx,
                vulnerable_idx=vul_idx,
                ct_names=ct_names,
                gene_names=sub_gene_names,
            )
            deseq2_path = sub_dir / "dge_deseq2.csv"
            deseq2_df.to_csv(deseq2_path, index=False)
            out_paths["dge_deseq2"] = str(deseq2_path)
            # Schema is consistent (padj_fdr only) after the I3 fix in differential.py.
            if "padj_fdr" in deseq2_df.columns and len(deseq2_df) > 0:
                n_sig_pairs_dge_deseq2 = int((deseq2_df["padj_fdr"] < 0.05).sum())

        prov_path = _write_provenance_json(
            sub_dir,
            method=method_label or attribution_key,
            splitter_name=splitter_name,
            config=config or {
                "attribution_key": attribution_key,
                "sub_output": sub_name or "default",
                "n_resilient_requested": len(resilient_ids),
                "n_vulnerable_requested": len(vulnerable_ids),
            },
            deps=deps,
            lit_citations=lit_citations,
            runtime_sec=runtime_sec,
        )
        out_paths["provenance"] = str(prov_path)

        sub_results[sub_name or "default"] = {
            "n_sig_ct_padj_lt_005": n_sig_ct,
            "n_sig_pairs_padj_lt_005": n_sig_pairs,
            "n_sig_pairs_dge_deseq2_padj_lt_005": n_sig_pairs_dge_deseq2,
            "mean_wasserstein_per_ct": mean_wasserstein_per_ct,
            "out_paths": out_paths,
        }

    split_path = out_dir / "split_subjects.json"
    split_path.write_text(json.dumps({
        "splitter": splitter_name,
        "splitter_params": splitter_params or {},
        "resilient_ids": resilient_in_attr,
        "vulnerable_ids": vulnerable_in_attr,
        "n_resilient": len(resilient_in_attr),
        "n_vulnerable": len(vulnerable_in_attr),
        "n_resilient_dropped_for_npz_absence": len(resilient_ids) - len(resilient_in_attr),
        "n_vulnerable_dropped_for_npz_absence": len(vulnerable_ids) - len(vulnerable_in_attr),
        "npz_path": str(npz_path),
        "attribution_key": attribution_key,
        "sub_outputs": sorted(k for k in sub_arrays if k),
    }, indent=2))

    return {
        "n_resilient": len(resilient_in_attr),
        "n_vulnerable": len(vulnerable_in_attr),
        "split_subjects": str(split_path),
        "sub_results": sub_results,
    }
