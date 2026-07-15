"""Task 2.1: re-annotate a SEA-AD region to the Siletti-31 supercluster taxonomy.

Phase 2 of the SEA-AD moderation replication. To make the SEA-AD labels
cross-cohort-comparable with the deployed ROSMAP labels, each SEA-AD region is
re-annotated with MapMyCells / ``cell_type_mapper`` 1.6.1 using the SAME Siletti
reference (``precomputed_stats`` + ``query_markers``) and the SAME method config
that produced the deployed ROSMAP labels: ``FromSpecifiedMarkersRunner`` with
``type_assignment.normalization = "raw"`` and ``bootstrap_factor = 0.5``, the
full gene set (the mapper selects markers internally), and ``map_to_ensembl`` at
its default (False). A pre-flight (``reannotate_preflight.py``) already validated
that this harness reproduces the deployed ROSMAP labels at ~99.5% agreement. No
method or parameter is substituted here: the estimand downstream depends on the
labels being produced by the identical procedure.

One region per invocation via ``--region`` (any of the 10 SEA-AD regions in
``REGION_INPUTS``; ``DFC`` primary).

Data-layout note (both SEA-AD regions, verified on-disk): ``X`` is normalized
(log-scaled floats) and the RAW integer counts live in ``layers['UMIs']``. The
runner reads ``X`` and expects raw counts (``normalization="raw"``), so the query
h5ad we build must have ``X`` = the UMIs matrix; feeding the normalized ``X``
would silently mis-assign every nucleus. The ``var`` index holds gene symbols
while the ``gene_ids`` column holds unversioned ENSG IDs, so we use ``gene_ids``
as the query ``var_names`` (matching how the deployed ROSMAP run fed ENSG IDs,
which keeps ``map_to_ensembl`` False). The UMIs CSR is tens of GB, so it is never
loaded into Python memory: the query is assembled by an HDF5-level streamed copy
(see ``build_query_h5ad``).
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from cell_type_mapper.cli.from_specified_markers import FromSpecifiedMarkersRunner

_ROOT = Path(__file__).resolve().parents[3]

# Region -> SEA-AD "final-nuclei" raw-counts h5ad (2026-06-22 release).
REGION_INPUTS: dict[str, Path] = {
    "DFC": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/PFC/"
        "SEAAD_DFC_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "MTG": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/MTG/"
        "SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "MEC": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/MEC/"
        "SEAAD_MEC_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "AnG": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/AnG/"
        "SEAAD_AnG_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "FI": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/FI/"
        "SEAAD_FI_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "HIP": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/HIP/"
        "SEAAD_HIP_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "ITG": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/ITG/"
        "SEAAD_ITG_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "LEC": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/LEC/"
        "SEAAD_LEC_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "STG": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/STG/"
        "SEAAD_STG_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
    "V1C": Path(
        "/host/milan/tank/Joon/__datasets/SEA-AD/snRNAseq/V1C/"
        "SEAAD_V1C_RNAseq_final-nuclei.2026-06-22.h5ad"
    ),
}

# Siletti reference (connectome copies) mirrored from the deployed ROSMAP config.
DEFAULT_PRECOMPUTED_STATS = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells/precomputed_stats.siletti.training.h5"
)
DEFAULT_QUERY_MARKERS = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells/query_markers.n10.20240221800.json"
)

# Resilience-substrate superclusters (Siletti-31 ``supercluster_name`` values,
# from ``src/data/constants.py``). Task 2.2 flags sparse donor x CT cells among
# these, so their per-donor counts are recorded here.
SUBSTRATE_SUPERCLUSTERS: list[str] = [
    "Upper-layer intratelencephalic",
    "Deep-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b",
    "Deep-layer near-projecting",
    "MGE interneuron",
    "CGE interneuron",
    "LAMP5-LHX6 and Chandelier",
    "Splatter",
]

# Native SEA-AD obs categoricals kept for downstream QC + pseudobulk, mapped to
# the parquet column names.
_NATIVE_OBS_COLS: dict[str, str] = {
    "Donor ID": "donor_id",
    "Subclass": "native_subclass",
    "Supertype": "native_supertype",
    "Class": "native_class",
}

# Columns of the compact per-nucleus parquet, in order.
_PARQUET_COLUMNS: list[str] = [
    "cell_id",
    "donor_id",
    "supercluster_name",
    "supercluster_bootstrapping_probability",
    "cluster_name",
    "subcluster_name",
    "native_subclass",
    "native_supertype",
    "native_class",
]

# Number of leading stored values sampled for the raw-vs-normalized integer
# check. One gzip chunk is enough to tell integer counts from log-scaled floats.
_SANITY_SLICE = 4096


def _decode_str_array(values) -> list[str]:
    """Decode an h5py string-array (bytes or str objects) to Python ``str``."""
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def _read_h5_obs_column(fin: h5py.File, col: str) -> pd.Series:
    """Read one obs column, handling categorical or plain string-array encoding.

    Categorical columns are stored as ``categories`` + ``codes`` (code -1 marks a
    missing value, which becomes NaN). Plain string-array columns are decoded
    directly. Returned as an object-dtype Series (positional, source obs order).
    """
    obj = fin["obs"][col]
    if isinstance(obj, h5py.Group):  # anndata categorical encoding
        categories = _decode_str_array(obj["categories"][:])
        codes = obj["codes"][:]
        cat = pd.Categorical.from_codes(codes, categories=categories)
        return pd.Series(cat).astype(object)
    return pd.Series(_decode_str_array(obj[:]), dtype=object)


def _slice_is_integer(dataset: h5py.Dataset, n: int = _SANITY_SLICE) -> bool:
    """True if the first ``n`` stored values are integer-valued (raw counts)."""
    vals = np.asarray(dataset[:n], dtype=float)
    return bool(vals.size == 0 or np.allclose(vals, np.rint(vals)))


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


def _count_comment_lines(csv_path: Path) -> int:
    """Count leading ``#``-prefixed metadata lines in a runner output.csv.

    Robust to the metadata-line count changing across cell_type_mapper versions.
    NOT ``pd.read_csv(comment="#")``: cell_id values can themselves contain ``#``
    (e.g. ``231019KelA_PHC1#AAACAGCC-1``), which that option would truncate.
    """
    n = 0
    with Path(csv_path).open("r") as fh:
        for line in fh:
            if line.startswith("#"):
                n += 1
            else:
                break
    return n


def build_query_h5ad(src_h5ad: Path, dst_h5ad: Path) -> dict:
    """Assemble the runner query h5ad memory-safely from a SEA-AD region file.

    The runner needs RAW counts with ENSG ``var_names``. In the SEA-AD files
    ``X`` is normalized and the raw integer counts live in ``layers['UMIs']``, so
    the query's ``X`` must be the UMIs matrix. The UMIs CSR is tens of GB, so it
    is never materialized in Python: an anndata skeleton with the correct
    obs/var encodings and an EMPTY ``X`` is written first, then that empty ``X``
    group is deleted and ``layers/UMIs`` is copied into its place with
    ``h5py.File.copy`` (an HDF5-level streamed copy that carries over the
    ``data``/``indices``/``indptr`` datasets and the ``csr_matrix`` attrs while
    preserving chunking + gzip, so no dense or CSR array ever touches RAM).

    Returns ``{n_obs, n_var, n_ensg}`` for the built query.
    """
    src_h5ad = Path(src_h5ad)
    dst_h5ad = Path(dst_h5ad)

    with h5py.File(src_h5ad, "r") as fin:
        if "layers/UMIs" not in fin:
            raise ValueError(
                f"{src_h5ad} has no layers/UMIs group (raw counts expected there)"
            )
        x_shape = tuple(int(v) for v in fin["X"].attrs["shape"])
        umi_shape = tuple(int(v) for v in fin["layers/UMIs"].attrs["shape"])
        if x_shape != umi_shape:
            raise ValueError(
                f"X shape {x_shape} != layers/UMIs shape {umi_shape}"
            )
        n_obs, n_var = x_shape

        ensg = _decode_str_array(fin["var/gene_ids"][:])
        if len(ensg) != n_var:
            raise ValueError(
                f"var/gene_ids length {len(ensg)} != n_var {n_var}"
            )
        offenders = [g for g in ensg if not g.startswith("ENSG")]
        if offenders:
            raise ValueError(
                "var/gene_ids are not all ENSG IDs (map_to_ensembl must stay "
                f"False and no gene conversion is done); first offenders: "
                f"{offenders[:5]}"
            )
        if len(set(ensg)) != len(ensg):
            raise ValueError("var/gene_ids contains duplicate ENSG IDs")

        barcodes = _decode_str_array(fin["obs/exp_component_name"][:])
        if len(barcodes) != n_obs:
            raise ValueError(
                f"obs/exp_component_name length {len(barcodes)} != n_obs {n_obs}"
            )
        if len(set(barcodes)) != len(barcodes):
            raise ValueError("obs/exp_component_name (barcodes) are not unique")

        # Raw-vs-normalized guard: UMIs must be integer counts, X must not be
        # (feeding the normalized X to normalization="raw" would mis-assign).
        umis_integer = _slice_is_integer(fin["layers/UMIs/data"])
        x_integer = _slice_is_integer(fin["X/data"])
        if not umis_integer:
            raise ValueError(
                "layers/UMIs data slice is not integer-valued; expected raw "
                "counts for normalization='raw'"
            )
        if x_integer:
            raise ValueError(
                "X data slice is integer-valued but was expected to be "
                "normalized; raw counts must come from layers/UMIs, not X"
            )

    # Skeleton guarantees correct obs/var encoding without the big matrix.
    skeleton = anndata.AnnData(
        X=sp.csr_matrix((n_obs, n_var), dtype="float64"),
        obs=pd.DataFrame(index=pd.Index(barcodes, name="cell_id")),
        var=pd.DataFrame(index=pd.Index(ensg, name="ensg")),
    )
    dst_h5ad.parent.mkdir(parents=True, exist_ok=True)
    if dst_h5ad.exists():
        dst_h5ad.unlink()
    skeleton.write_h5ad(dst_h5ad)

    # Streamed HDF5-level swap: empty X -> real raw UMIs counts.
    with h5py.File(dst_h5ad, "a") as fout, h5py.File(src_h5ad, "r") as fin:
        del fout["X"]
        fin.copy("layers/UMIs", fout, name="X")

    # Verify the built query is raw-counts + ENSG + barcode-aligned.
    check = anndata.read_h5ad(dst_h5ad, backed="r")
    try:
        if tuple(check.X.shape) != (n_obs, n_var):
            raise ValueError(
                f"built query X shape {tuple(check.X.shape)} != {(n_obs, n_var)}"
            )
        head_vars = [str(v) for v in check.var_names[:3]]
        if not all(v.startswith("ENSG") for v in head_vars):
            raise ValueError(f"built query var_names are not ENSG: {head_vars}")
        head_obs = [str(v) for v in check.obs_names[:3]]
        if head_obs != barcodes[:3]:
            raise ValueError(
                f"built query obs_names {head_obs} != source barcodes "
                f"{barcodes[:3]}"
            )
        head_x = check.X[: min(64, n_obs)]
        data = head_x.data if sp.issparse(head_x) else np.asarray(head_x).ravel()
        if not (data.size == 0 or np.allclose(data, np.rint(data))):
            raise ValueError(
                "built query X is not integer-valued; UMIs swap failed"
            )
    finally:
        check.file.close()

    return {"n_obs": int(n_obs), "n_var": int(n_var), "n_ensg": int(len(ensg))}


def _run_mapper(
    query_path: Path,
    output_dir: Path,
    tmp_dir: Path,
    precomputed_stats: Path,
    query_markers: Path,
    n_processors: int,
    rng_seed: int,
    force_rerun: bool = False,
) -> tuple[Path, Path, dict]:
    """Run FromSpecifiedMarkersRunner mirroring the deployed ROSMAP config.

    Returns ``(csv_path, json_path, cfg)`` where ``cfg`` is the exact config that
    ran (single source of truth for the provenance record). ``map_to_ensembl`` is
    set explicitly to False (not left to the runner default) so the recorded
    provenance is guaranteed true and the ENSG ``var_names`` are never re-mapped.

    Resume: this run costs hours, so an existing ``output.csv`` is reused (the
    mapper is skipped) unless ``force_rerun`` is set. This prevents a post-run
    failure + re-invocation from destroying a completed multi-hour result.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "output.csv"
    json_path = output_dir / "output.json"

    cfg = {
        "query_path": str(query_path),
        "extended_result_path": str(json_path),
        "csv_result_path": str(csv_path),
        "cloud_safe": False,
        "map_to_ensembl": False,
        "tmp_dir": str(tmp_dir),
        "query_markers": {"serialized_lookup": str(query_markers)},
        "precomputed_stats": {"path": str(precomputed_stats)},
        "type_assignment": {
            "normalization": "raw",
            "bootstrap_factor": 0.5,
            "n_processors": n_processors,
            "rng_seed": rng_seed,
        },
    }

    if csv_path.is_file() and not force_rerun:
        print(
            f"[resume] existing {csv_path} found; skipping the mapper run "
            "(pass --force-rerun to redo)"
        )
        return csv_path, json_path, cfg

    for stale in (csv_path, json_path):
        if stale.exists():
            stale.unlink()
    FromSpecifiedMarkersRunner(input_data=cfg, args=[]).run()
    if not csv_path.is_file():
        raise RuntimeError(f"runner did not produce {csv_path}")
    return csv_path, json_path, cfg


def _read_native_obs(src_h5ad: Path) -> pd.DataFrame:
    """Read the native SEA-AD obs categoricals indexed by cell_id (barcode).

    Reads only the obs index + the kept columns via h5py (avoids materializing
    the ~140-column obs frame). The source obs is row-aligned to the barcodes we
    fed the runner as cell_id, so the returned frame is indexed by cell_id; the
    downstream join is on cell_id (order-independent), not positional.
    """
    with h5py.File(Path(src_h5ad), "r") as fin:
        cell_id = _decode_str_array(fin["obs/exp_component_name"][:])
        data = {
            out: _read_h5_obs_column(fin, native).to_numpy()
            for native, out in _NATIVE_OBS_COLS.items()
        }
    return pd.DataFrame(data, index=pd.Index(cell_id, name="cell_id"))


def join_annotation(assigned: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """Join runner assignments to native SEA-AD obs on cell_id.

    ``assigned`` is indexed by cell_id (from output.csv) with the supercluster /
    cluster / subcluster columns; ``native`` is indexed by cell_id (barcode) with
    ``donor_id`` + the ``native_*`` categoricals. Every assigned cell_id must be
    present in ``native``; a missing one signals a cell_id-alignment break and
    raises. Returns the compact table with ``_PARQUET_COLUMNS`` in order.
    """
    if not assigned.index.is_unique:
        raise ValueError("assigned cell_id index is not unique")
    if not native.index.is_unique:
        raise ValueError("native cell_id index is not unique")

    # Guard on key membership (not donor_id NaN): a legitimately-missing Donor ID
    # category (code -1 -> NaN) is a valid value, not a broken join.
    missing = assigned.index[~assigned.index.isin(native.index)]
    if len(missing):
        raise ValueError(
            f"{len(missing)} annotated cell_ids have no native obs row "
            "(cell_id alignment broke between runner output and source h5ad); "
            f"first: {list(missing[:5])}"
        )
    joined = assigned.join(native, how="left")
    joined = joined.rename_axis("cell_id").reset_index()
    return joined[_PARQUET_COLUMNS]


def summarize_annotation(table: pd.DataFrame, region: str) -> dict:
    """Compute the region annotation summary from the compact per-nucleus table.

    Includes the supercluster_name value counts, mean + median supercluster
    bootstrapping probability, per-substrate-CT nucleus counts, and a
    per-donor x substrate-CT nucleus-count matrix (dict of dicts) so Task 2.2 can
    flag sparse donor x CT cells.
    """
    conf = pd.to_numeric(
        table["supercluster_bootstrapping_probability"], errors="coerce"
    )
    counts = table["supercluster_name"].value_counts()
    supercluster_counts = {str(k): int(v) for k, v in counts.items()}
    substrate_counts = {
        ct: int((table["supercluster_name"] == ct).sum())
        for ct in SUBSTRATE_SUPERCLUSTERS
    }

    substrate = table[table["supercluster_name"].isin(SUBSTRATE_SUPERCLUSTERS)]
    grouped = substrate.groupby(["donor_id", "supercluster_name"]).size()
    donors = sorted(str(d) for d in table["donor_id"].dropna().unique())
    per_donor = {
        donor: {
            ct: int(grouped.get((donor, ct), 0)) for ct in SUBSTRATE_SUPERCLUSTERS
        }
        for donor in donors
    }

    return {
        "region": region,
        "n_nuclei": int(len(table)),
        "n_donors": int(table["donor_id"].nunique()),
        "supercluster_name_counts": supercluster_counts,
        "mean_supercluster_bootstrapping_probability": float(conf.mean()),
        "median_supercluster_bootstrapping_probability": float(conf.median()),
        "substrate_supercluster_counts": substrate_counts,
        "per_donor_substrate_ct_matrix": per_donor,
    }


def build_compact_table(
    csv_path: Path,
    src_h5ad: Path,
    region: str,
    output_dir: Path,
    n_obs_expected: int,
) -> tuple[dict, Path]:
    """Build the per-nucleus parquet + return the annotation summary.

    Reads the runner output.csv (dynamic ``#``-header skip), joins to the native
    SEA-AD obs on cell_id, writes ``per_nucleus_annotation.parquet``, and returns
    ``(summary, parquet_path)`` where ``summary`` comes from
    ``summarize_annotation`` plus coverage fields. ``n_obs_expected`` is the query
    nucleus count: if the runner emitted fewer rows (dropped nuclei) the summary
    flags ``coverage_ok=False`` so a silent, possibly count-biased drop is
    surfaced (the artifacts are still written for inspection).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_comment = _count_comment_lines(csv_path)
    raw = pd.read_csv(csv_path, skiprows=n_comment)
    raw["cell_id"] = raw["cell_id"].astype(str)
    needed = [
        "cell_id",
        "supercluster_label",
        "supercluster_name",
        "supercluster_bootstrapping_probability",
        "cluster_name",
        "subcluster_name",
    ]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"runner output.csv missing expected columns: {missing}")
    assigned_cols = [c for c in needed if c != "supercluster_label"]
    assigned = raw[assigned_cols].set_index("cell_id")

    n_assigned = int(len(assigned))
    n_dropped = int(n_obs_expected) - n_assigned
    coverage = n_assigned / n_obs_expected if n_obs_expected else 0.0

    native = _read_native_obs(src_h5ad)
    table = join_annotation(assigned, native)

    parquet_path = output_dir / "per_nucleus_annotation.parquet"
    table.to_parquet(parquet_path, index=False)

    summary = summarize_annotation(table, region)
    summary["n_query_nuclei"] = int(n_obs_expected)
    summary["coverage"] = coverage
    summary["n_dropped"] = n_dropped
    summary["coverage_ok"] = bool(n_dropped == 0)
    summary["low_confidence_warning"] = bool(
        summary["mean_supercluster_bootstrapping_probability"] < 0.5
    )
    return summary, parquet_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--region",
        choices=["DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"],
        required=True,
    )
    parser.add_argument(
        "--precomputed-stats", type=Path, default=DEFAULT_PRECOMPUTED_STATS
    )
    parser.add_argument("--query-markers", type=Path, default=DEFAULT_QUERY_MARKERS)
    parser.add_argument("--n-processors", type=int, default=16)
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=1234,
        help="type_assignment.rng_seed for reproducible bootstrap sampling.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default outputs/replication/seaad/annotation/<REGION> under repo root.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=_ROOT / "outputs/replication/seaad/_work",
        help="Holds the built query h5ad (large; ~20 GB gzip per region).",
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=_ROOT / "outputs/replication/seaad/_tmp",
        help="Runner scratch (it copies the query + precomputed_stats here).",
    )
    parser.add_argument(
        "--keep-query",
        action="store_true",
        help="Keep the built query h5ad instead of deleting it after mapping.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-run the mapper even if an output.csv exists (default resumes).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    region = args.region
    src_h5ad = REGION_INPUTS[region]
    if not src_h5ad.is_file():
        raise FileNotFoundError(f"SEA-AD {region} input h5ad not found: {src_h5ad}")
    for ref in (args.precomputed_stats, args.query_markers):
        if not Path(ref).is_file():
            raise FileNotFoundError(f"reference file not found: {ref}")

    # Fail fast (before the multi-hour run) if the native obs columns the compact
    # table needs are absent.
    with h5py.File(src_h5ad, "r") as fin:
        obs_keys = set(fin["obs"].keys())
    missing_native = [c for c in _NATIVE_OBS_COLS if c not in obs_keys]
    if missing_native:
        raise ValueError(
            f"SEA-AD {region} obs is missing native columns {missing_native}"
        )

    output_dir = args.output_dir or (
        _ROOT / "outputs/replication/seaad/annotation" / region
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build the raw-counts + ENSG query h5ad (memory-safe streamed swap).
    # Skip the large query build when resuming from an existing output.csv.
    query_path = args.work_dir / f"seaad_{region}_query.h5ad"
    csv_exists = (output_dir / "output.csv").is_file()
    if args.force_rerun or not csv_exists:
        build_info = build_query_h5ad(src_h5ad, query_path)
        print(
            f"[build] {region} query: n_obs={build_info['n_obs']} "
            f"n_var={build_info['n_var']} n_ensg={build_info['n_ensg']} "
            f"-> {query_path}"
        )
    else:
        with h5py.File(src_h5ad, "r") as fin:
            shape = tuple(int(v) for v in fin["X"].attrs["shape"])
        build_info = {"n_obs": shape[0], "n_var": shape[1], "n_ensg": shape[1]}
        print(f"[resume] {region}: existing output.csv, skipping query build")

    # 2. Re-annotate mirroring the deployed ROSMAP config (resumes if csv exists).
    csv_path, json_path, run_cfg = _run_mapper(
        query_path,
        output_dir,
        args.tmp_dir,
        args.precomputed_stats,
        args.query_markers,
        args.n_processors,
        args.rng_seed,
        force_rerun=args.force_rerun,
    )

    # 3. Compact per-nucleus table + summary (with coverage vs the query count).
    summary, parquet_path = build_compact_table(
        csv_path, src_h5ad, region, output_dir, build_info["n_obs"]
    )
    summary.update(
        {
            "task": "Task2.1_reannotate_seaad",
            "phase": "SEA-AD moderation replication, Phase 2",
            "date": datetime.date.today().isoformat(),
            "type_assignment": {
                **run_cfg["type_assignment"],
                "map_to_ensembl": run_cfg["map_to_ensembl"],
            },
            "query_build": build_info,
            "paths": {
                "source_h5ad": str(src_h5ad),
                "query_h5ad": str(query_path),
                "reannotation_csv": str(csv_path),
                "reannotation_json": str(json_path),
                "per_nucleus_parquet": str(parquet_path),
                "precomputed_stats": str(args.precomputed_stats),
                "query_markers": str(args.query_markers),
            },
            "reference_files": {
                "precomputed_stats": _ref_stat(args.precomputed_stats),
                "query_markers": _ref_stat(args.query_markers),
            },
        }
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    # 4. Reclaim the large query unless asked to keep it.
    if not args.keep_query and query_path.exists():
        query_path.unlink()

    print("=" * 64)
    print(f"Task 2.1 re-annotation complete: SEA-AD {region}")
    print(f"  n_nuclei          : {summary['n_nuclei']}")
    print(f"  n_donors          : {summary['n_donors']}")
    print(
        f"  coverage          : {summary['coverage']:.4f}  "
        f"(dropped {summary['n_dropped']}/{summary['n_query_nuclei']})"
    )
    print(
        "  mean confidence   : "
        f"{summary['mean_supercluster_bootstrapping_probability']:.4f}"
    )
    if not summary["coverage_ok"]:
        print("  WARNING: runner dropped nuclei (coverage < 1.0); inspect before QC")
    if summary["low_confidence_warning"]:
        print("  WARNING: mean confidence < 0.5; possible gene-space mismatch")
    print("  substrate supercluster nucleus counts:")
    for ct in SUBSTRATE_SUPERCLUSTERS:
        print(f"    {ct:<38s} {summary['substrate_supercluster_counts'][ct]}")
    print(f"  parquet           : {parquet_path}")
    print(f"  summary           : {summary_path}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
