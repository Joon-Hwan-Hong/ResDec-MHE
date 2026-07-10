"""Task 2.0 pre-flight HARD GATE: reproduce deployed ROSMAP supercluster labels.

Phase 2 of the SEA-AD moderation replication re-annotates the SEA-AD cohort with
MapMyCells / ``cell_type_mapper`` 1.6.1. Before trusting that re-annotation, this
script proves OUR runner harness reproduces the DEPLOYED ROSMAP-DLPFC supercluster
labels on a random sample of the known-good nuclei. High agreement corroborates
both the harness and the 1.6.1 version stamp empirically (beyond the operator's
confirmation recorded by ``verify_annotation_provenance.py``).

The harness mirrors the METHOD in
``configs/MapMyCells/config_celltypemapper_ROSMAP.yaml``:
``FromSpecifiedMarkersRunner(input_data=cfg, args=[]).run()`` with
``type_assignment.normalization = "raw"`` and ``bootstrap_factor = 0.5``. No
method or parameter is substituted.

Reference files: the deployed config's ``precomputed_stats.path`` and
``query_markers.serialized_lookup`` point at ``data/mapmycells/`` inside the
repo, which no longer exists. The live Siletti reference copies are under
``neurodegeneration-connectome/data/mapmycells/`` (used here). The versioned
marker filename ``query_markers.n10.20240221800.json`` is identical to the one
the in-repo config referenced, strongly indicating these are the same artifacts
that produced the deployed labels. This gate corroborates that empirically: the
run records the reference paths + sizes + mtimes, and high agreement confirms
both the harness AND that these references match the deployed run.

Gene identifiers: the ROSMAP query h5ad var index (``ensg_ids``) already holds
ENSG IDs, so ``map_to_ensembl`` stays at its default (False) and no
symbol-to-ENSG conversion is performed.

Interpreting a shortfall (do NOT pre-attribute it to a single cause): a
below-1.0 agreement can arise from (a) bootstrap stochasticity at borderline
nuclei (``cell_type_mapper`` bootstraps marker sets at ``bootstrap_factor 0.5``
and the deployed run's ``rng_seed`` is unknown, so low-confidence nuclei may
flip), (b) a reference-file mismatch vs the deployed run, or (c) a genuine
pipeline difference. The confidence-stratified agreement + confusion table are
recorded so the operator can distinguish these. Coverage (the fraction of the
sample the runner actually re-annotated) is also gated. The final PASS/REVIEW
call is advisory and left to the human operator, so this script ALWAYS exits 0.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from cell_type_mapper.cli.from_specified_markers import FromSpecifiedMarkersRunner

_ROOT = Path(__file__).resolve().parents[3]
# Stable, gitignored work/tmp under outputs/ (portable across sessions). The
# runner writes multi-GB intermediates here; outputs/ is not committed.
_DEFAULT_WORK = _ROOT / "outputs/replication/provenance/_preflight_work"
_DEFAULT_TMP = _ROOT / "outputs/replication/provenance/_preflight_tmp"

# Verified sources (absolute; they live outside the repo).
DEFAULT_QUERY_H5AD = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC.h5ad"
)
DEFAULT_LABELS_H5AD = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
)
DEFAULT_PRECOMPUTED_STATS = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells/precomputed_stats.siletti.training.h5"
)
DEFAULT_QUERY_MARKERS = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells/query_markers.n10.20240221800.json"
)

# Deployed confidence strata. The last bin is closed on the right so that a
# bootstrapping probability of exactly 1.0 is counted.
_CONF_BINS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]


def _count_comment_lines(csv_path: Path) -> int:
    """Count leading ``#``-prefixed metadata lines in a runner output.csv.

    Robust to the metadata-line count changing across cell_type_mapper versions.
    NOT ``pd.read_csv(comment="#")``: cell_id values can themselves contain ``#``
    (e.g. ``231019KelA_PHC1#AAACAGCC-1``), which that option would truncate.
    """
    n = 0
    with csv_path.open("r") as fh:
        for line in fh:
            if line.startswith("#"):
                n += 1
            else:
                break
    return n


def _ref_stat(path: Path) -> dict:
    """Record a reference file's identity (path, size, mtime) for provenance."""
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {
        "path": str(p),
        "exists": True,
        "size_bytes": int(st.st_size),
        "mtime_iso": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(
            timespec="seconds"
        ),
    }


def compute_agreement(assigned: pd.Series, deployed: pd.Series) -> dict:
    """Compare re-annotated vs deployed ``supercluster_name`` labels.

    ``assigned`` and ``deployed`` are indexed by nucleus barcode / cell_id. The
    two series are aligned on their shared index (inner). Comparison is EXACT
    string match: no category normalization, relabeling, or fuzzy matching is
    applied, so a re-annotated label absent from the deployed label set simply
    counts as a mismatch.

    Returns a dict with:
    - ``overall_agreement``: mean(assigned == deployed) over the shared index.
    - ``n``: number of nuclei compared.
    - ``per_ct``: per DEPLOYED supercluster, ``{n, agreement}`` where agreement
      is recall (fraction of that deployed CT re-annotated to the same CT).
    - ``confusion_top``: up to the top-15 (deployed -> assigned) mismatch pairs
      with counts, sorted by count descending.
    """
    common = assigned.index.intersection(deployed.index)
    a = assigned.loc[common].astype(str)
    d = deployed.loc[common].astype(str)
    n = int(len(common))
    if n == 0:
        return {"overall_agreement": None, "n": 0, "per_ct": {}, "confusion_top": []}

    match = a.values == d.values
    overall = float(match.mean())

    frame = pd.DataFrame(
        {"deployed": d.values, "assigned": a.values, "match": match}
    )
    per_ct: dict[str, dict] = {}
    for ct, grp in frame.groupby("deployed"):
        per_ct[str(ct)] = {
            "n": int(len(grp)),
            "agreement": float(grp["match"].mean()),
        }

    confusion_top: list[dict] = []
    mism = frame.loc[~frame["match"]]
    if len(mism):
        pair_counts = (
            mism.groupby(["deployed", "assigned"]).size().reset_index(name="count")
        )
        pair_counts = pair_counts.sort_values(
            ["count", "deployed", "assigned"], ascending=[False, True, True]
        ).head(15)
        confusion_top = [
            {
                "deployed": str(row["deployed"]),
                "assigned": str(row["assigned"]),
                "count": int(row["count"]),
            }
            for _, row in pair_counts.iterrows()
        ]

    return {
        "overall_agreement": overall,
        "n": n,
        "per_ct": per_ct,
        "confusion_top": confusion_top,
    }


def _confidence_stratified(
    agree_mask: np.ndarray, conf: pd.Series
) -> dict:
    """Agreement stratified by deployed bootstrapping probability.

    ``agree_mask`` is a boolean array aligned to ``conf`` (deployed confidence
    for the same nuclei). Returns per-bin ``{n, agreement}`` plus the mean
    deployed confidence overall and among agreements vs disagreements.
    """
    conf_values = conf.to_numpy(dtype=float)
    per_bin: dict[str, dict] = {}
    for lo, hi in _CONF_BINS:
        if hi >= 1.0:
            in_bin = (conf_values >= lo) & (conf_values <= hi)
            label = f"[{lo},{hi}]"
        else:
            in_bin = (conf_values >= lo) & (conf_values < hi)
            label = f"[{lo},{hi})"
        n_bin = int(in_bin.sum())
        per_bin[label] = {
            "n": n_bin,
            "agreement": float(agree_mask[in_bin].mean()) if n_bin else None,
        }

    n_agree = int(agree_mask.sum())
    n_dis = int((~agree_mask).sum())
    return {
        "bins": per_bin,
        "mean_deployed_confidence_overall": float(conf_values.mean()),
        "mean_deployed_confidence_agreements": (
            float(conf_values[agree_mask].mean()) if n_agree else None
        ),
        "mean_deployed_confidence_disagreements": (
            float(conf_values[~agree_mask].mean()) if n_dis else None
        ),
    }


def _sample_query(
    query_path: Path, sample_size: int, sample_seed: int
) -> tuple[anndata.AnnData, bool]:
    """Draw a sorted random row sample from the backed query h5ad.

    Rows are sampled without replacement then sorted ascending for efficient
    backed CSR slicing. Returns the in-memory sample and a boolean flag for
    whether the sampled counts are integer-valued (raw counts expected).
    """
    backed = anndata.read_h5ad(query_path, backed="r")
    n_obs = backed.n_obs
    if sample_size > n_obs:
        raise ValueError(
            f"sample_size {sample_size} exceeds query n_obs {n_obs}"
        )
    rng = np.random.default_rng(sample_seed)
    sorted_idx = np.sort(rng.choice(n_obs, size=sample_size, replace=False))
    sample = backed[sorted_idx].to_memory()
    backed.file.close()
    del backed

    var_names = sample.var_names.astype(str)
    if not bool(np.all(var_names.str.startswith("ENSG"))):
        offenders = [v for v in var_names[:20] if not v.startswith("ENSG")]
        raise ValueError(
            "query var_names are not ENSG IDs (map_to_ensembl must stay False "
            f"and no gene conversion is done); first offenders: {offenders}"
        )

    check = sample.X[: min(1000, sample.n_obs)]
    data = check.data if sp.issparse(check) else np.asarray(check).ravel()
    is_integer = bool(data.size == 0 or np.allclose(data, np.rint(data)))
    return sample, is_integer


def _run_mapper(
    sample_path: Path,
    work_dir: Path,
    tmp_dir: Path,
    precomputed_stats: Path,
    query_markers: Path,
    n_processors: int,
    runner_seed: int,
) -> Path:
    """Run FromSpecifiedMarkersRunner mirroring the deployed ROSMAP config.

    Returns the path to the written csv result. Any pre-existing csv/json at the
    target paths is removed first, since the runner may refuse to clobber.
    """
    csv_path = work_dir / "preflight_output.csv"
    json_path = work_dir / "preflight_output.json"
    for stale in (csv_path, json_path):
        if stale.exists():
            stale.unlink()

    cfg = {
        "query_path": str(sample_path),
        "extended_result_path": str(json_path),
        "csv_result_path": str(csv_path),
        "cloud_safe": False,
        "tmp_dir": str(tmp_dir),
        "query_markers": {"serialized_lookup": str(query_markers)},
        "precomputed_stats": {"path": str(precomputed_stats)},
        "type_assignment": {
            "normalization": "raw",
            "bootstrap_factor": 0.5,
            "n_processors": n_processors,
            "rng_seed": runner_seed,
        },
    }
    FromSpecifiedMarkersRunner(input_data=cfg, args=[]).run()
    return csv_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dlpfc-query-h5ad", type=Path, default=DEFAULT_QUERY_H5AD)
    parser.add_argument("--dlpfc-labels-h5ad", type=Path, default=DEFAULT_LABELS_H5AD)
    parser.add_argument(
        "--precomputed-stats", type=Path, default=DEFAULT_PRECOMPUTED_STATS
    )
    parser.add_argument("--query-markers", type=Path, default=DEFAULT_QUERY_MARKERS)
    parser.add_argument("--sample-size", type=int, default=20000)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument(
        "--runner-seed",
        type=int,
        default=1234,
        help=(
            "type_assignment.rng_seed for the re-annotation. The DEPLOYED run's "
            "seed is unknown, so bootstrap stochasticity makes <100%% agreement "
            "at borderline nuclei expected, not a failure."
        ),
    )
    parser.add_argument("--n-processors", type=int, default=14)
    parser.add_argument("--tmp-dir", type=Path, default=_DEFAULT_TMP)
    parser.add_argument("--work-dir", type=Path, default=_DEFAULT_WORK)
    parser.add_argument(
        "--coverage-tol",
        type=float,
        default=0.02,
        help=(
            "Max fraction of the sample the runner may drop before the gate is "
            "forced to REVIEW."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "outputs/replication/provenance/reannotation_preflight.json",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Advisory gate threshold; the human operator decides PASS/REVIEW.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample the raw-counts query in backed mode.
    sample, is_integer = _sample_query(
        args.dlpfc_query_h5ad, args.sample_size, args.sample_seed
    )
    barcodes = sample.obs_names.astype(str)
    if not barcodes.is_unique:
        raise ValueError("sampled query barcodes are not unique")

    # 2. Read the deployed labels for the SAME barcodes (row-aligned file).
    labels = anndata.read_h5ad(args.dlpfc_labels_h5ad, backed="r")
    dep_all = labels.obs["supercluster_name"].astype(str)
    depconf_all = labels.obs["supercluster_bootstrapping_probability"].astype(float)
    dep_all.index = dep_all.index.astype(str)
    depconf_all.index = depconf_all.index.astype(str)
    labels.file.close()
    del labels

    missing = [bc for bc in barcodes if bc not in dep_all.index]
    if missing:
        raise ValueError(
            f"{len(missing)} sampled barcodes absent from labels file "
            f"(expected row-aligned); first missing: {missing[:5]}"
        )
    deployed = dep_all.loc[barcodes]
    dep_conf = depconf_all.loc[barcodes]
    if not deployed.index.is_unique:
        raise ValueError("deployed labels index (barcodes) is not unique")

    # 3. Persist the sample so the runner can read it (cell_id round-trips).
    sample_path = args.work_dir / "preflight_query_sample.h5ad"
    sample.obs_names = barcodes
    sample.write_h5ad(sample_path)

    # 4. Re-annotate mirroring the deployed config.
    csv_path = _run_mapper(
        sample_path,
        args.work_dir,
        args.tmp_dir,
        args.precomputed_stats,
        args.query_markers,
        args.n_processors,
        args.runner_seed,
    )

    # 5. Load the re-annotation and align to the deployed labels.
    n_comment = _count_comment_lines(csv_path)
    assigned_frame = pd.read_csv(csv_path, skiprows=n_comment)
    assigned_frame["cell_id"] = assigned_frame["cell_id"].astype(str)
    assigned = assigned_frame.set_index("cell_id")["supercluster_name"].astype(str)
    if not assigned.index.is_unique:
        raise ValueError("re-annotation cell_id index is not unique")

    common = assigned.index.intersection(deployed.index)
    n_joined = int(len(common))

    # 6. Agreement (pure, unit-tested).
    agreement = compute_agreement(assigned, deployed)

    # 7. Confidence-stratified agreement.
    a_common = assigned.loc[common].astype(str)
    d_common = deployed.loc[common].astype(str)
    conf_common = dep_conf.loc[common]
    agree_mask = a_common.to_numpy() == d_common.to_numpy()
    confidence_stratified = _confidence_stratified(agree_mask, conf_common)

    overall = agreement["overall_agreement"]
    coverage = n_joined / float(args.sample_size) if args.sample_size else 0.0
    n_dropped = int(args.sample_size) - n_joined
    gate_notes: list[str] = []
    passes = overall is not None and overall >= args.threshold
    if overall is None:
        gate_notes.append("no nuclei compared")
    elif overall < args.threshold:
        gate_notes.append(
            f"agreement {overall:.4f} < threshold {args.threshold:.4f}"
        )
    if coverage < 1.0 - args.coverage_tol:
        passes = False
        gate_notes.append(
            f"coverage {coverage:.4f} below 1 - tol "
            f"({1.0 - args.coverage_tol:.4f}); runner dropped "
            f"{n_dropped}/{args.sample_size} nuclei"
        )
    if not is_integer:
        passes = False
        gate_notes.append(
            "sampled query X is not integer-valued; normalization='raw' "
            "assumes raw counts"
        )
    recommended = "PASS" if passes else "REVIEW"

    # 8. Assemble and write the record.
    record = {
        "gate": "Task2.0_reannotation_preflight",
        "phase": "SEA-AD moderation replication, Phase 2",
        "date": datetime.date.today().isoformat(),
        "sample_size": int(args.sample_size),
        "sample_seed": int(args.sample_seed),
        "runner_seed": int(args.runner_seed),
        "n_processors": int(args.n_processors),
        "n_joined": n_joined,
        "coverage": coverage,
        "n_dropped": n_dropped,
        "coverage_tol": float(args.coverage_tol),
        "sample_counts_integer_valued": is_integer,
        "type_assignment": {"normalization": "raw", "bootstrap_factor": 0.5},
        "paths": {
            "dlpfc_query_h5ad": str(args.dlpfc_query_h5ad),
            "dlpfc_labels_h5ad": str(args.dlpfc_labels_h5ad),
            "precomputed_stats": str(args.precomputed_stats),
            "query_markers": str(args.query_markers),
            "query_sample_h5ad": str(sample_path),
            "reannotation_csv": str(csv_path),
        },
        "reference_files": {
            "precomputed_stats": _ref_stat(args.precomputed_stats),
            "query_markers": _ref_stat(args.query_markers),
        },
        "overall_agreement": overall,
        "per_ct": agreement["per_ct"],
        "confusion_top": agreement["confusion_top"],
        "confidence_stratified": confidence_stratified,
        "threshold": float(args.threshold),
        "recommended_gate": recommended,
        "gate_notes": gate_notes,
        "scope_note": (
            "Validates the Green-2024 DLPFC component (26/31 superclusters "
            "present, 450/516 deployed subjects are PFC-only-DLPFC). The "
            "Xiong-2025 multiregion component uses the identical pipeline but "
            "is not separately re-run here."
        ),
        "stochasticity_note": (
            "cell_type_mapper bootstraps (bootstrap_factor 0.5); the deployed "
            "run's rng_seed is unknown, so <100% agreement at borderline nuclei "
            "is expected and is not a pipeline failure."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")

    agree_str = "n/a" if overall is None else f"{overall:.4f}"
    print("=" * 60)
    print("Task 2.0 re-annotation pre-flight")
    print(f"  overall_agreement : {agree_str}  (n_joined={n_joined})")
    print(f"  coverage          : {coverage:.4f}  (dropped {n_dropped}/{args.sample_size})")
    print(f"  threshold         : {args.threshold:.4f}")
    print(f"  recommended_gate  : {recommended}")
    for note in gate_notes:
        print(f"    - {note}")
    print(f"  wrote             : {args.output}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
