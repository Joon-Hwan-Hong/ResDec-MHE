"""Re-annotate PsychAD's 6.32M nuclei to the Siletti-31 superclusters the model consumes.

WHY A SIBLING RATHER THAN A FLAG ON THE SEA-AD SCRIPT. `reannotate_seaad.py` produced labels that
downstream results already depend on, so it is left untouched and its `_run_mapper` is imported here.
That function carries the EXACT deployed config, and importing it is what guarantees PsychAD is
annotated by the same procedure as ROSMAP and SEA-AD rather than by a re-typed copy of it.

THE ONE THING THAT DIFFERS IS THE FILE LAYOUT, and getting it wrong is silent.

    SEA-AD    raw counts in `layers/UMIs`,   ENSG in `var/gene_ids`,  barcodes in `obs/exp_component_name`
    PsychAD   raw counts in `layers/counts`, ENSG in `var/gene_id`,   barcodes in `obs/barcodekey`

**PsychAD's `X` IS LOG-NORMALISED**, values 1.2984 to 9.0183 and not integer-valued, while
`layers/counts` holds integers 1 to 966 over the identical sparsity pattern (both 24,623,569,980
nonzeros). The deployed config sets `type_assignment.normalization = "raw"`, so the query's `X` must
be the COUNTS layer. Feeding the normalised matrix would run to completion, take the same wall clock
and mis-assign every nucleus, which is why the guards below refuse rather than warn.

THE GENE SPACE WAS CHECKED BEFORE ANY OF THIS RAN: 8,167 of the reference's 8,377 marker genes are
present in PsychAD's `var`, 97.5 percent, and the 34,890 ids are unversioned unique ENSG so
`map_to_ensembl` stays False exactly as it does for ROSMAP and SEA-AD.

MEMORY. The counts CSR is tens of GB and is never materialised in Python: an anndata skeleton with an
empty `X` is written, that group is deleted, and `layers/counts` is copied into its place at the HDF5
level, preserving chunking and compression. `--limit` takes the first N nuclei instead, as a
contiguous CSR block small enough to build in memory, for the confidence pilot.

RUN THE PILOT FIRST. `--limit 20000` keeps its labels and reports the mean bootstrapping probability.
A gene-space or normalisation mismatch shows up there in minutes rather than after the full pass.
**THE ACCEPTANCE BAR IS THE DEPLOYED SEA-AD DFC RUN, WHICH REACHED 0.9871** over 1,357,145 nuclei,
not the 0.5 the SEA-AD script warns below. A pilot landing near 0.5 has a gene-space problem even
though nothing raised.

    .venv/bin/python -u scripts/resdec_mhe/resilience_ops/reannotate_psychad.py --limit 20000
    .venv/bin/python -u scripts/resdec_mhe/resilience_ops/reannotate_psychad.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.reannotate_seaad import (  # noqa: E402
    _decode_str_array, _run_mapper, _slice_is_integer,
)

SRC = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
MMC = Path("/host/milan/tank/Joon/neurodegeneration-connectome/data/mapmycells")
STATS = MMC / "precomputed_stats.siletti.training.h5"
MARKERS = MMC / "query_markers.n10.20240221800.json"
WORK = _ROOT / "outputs/canonical/psychad_reannotation"

COUNTS_LAYER = "layers/counts"
GENE_FIELD = "var/gene_id"
BARCODE_FIELD = "obs/barcodekey"
DONOR_FIELD = "obs/SubID_export_synapse"


def _read_inputs(limit: int | None) -> dict:
    """Every field the query needs, with the guards that make a silent mis-assignment impossible."""
    with h5py.File(SRC, "r") as fin:
        if COUNTS_LAYER not in fin:
            raise RuntimeError(f"{SRC} has no {COUNTS_LAYER}; raw counts are required for "
                               "normalization='raw'")
        n_obs_all, n_var = (int(v) for v in fin[COUNTS_LAYER].attrs["shape"])
        if tuple(int(v) for v in fin["X"].attrs["shape"]) != (n_obs_all, n_var):
            raise RuntimeError("X and the counts layer disagree on shape")

        # THE RAW-VERSUS-NORMALISED GUARD, in both directions. PsychAD is the mirror of SEA-AD:
        # here the LAYER must be integer and X must not be.
        if not _slice_is_integer(fin[f"{COUNTS_LAYER}/data"]):
            raise RuntimeError(f"{COUNTS_LAYER} is not integer-valued; it is not raw counts and "
                               "normalization='raw' would mis-assign every nucleus")
        if _slice_is_integer(fin["X/data"]):
            raise RuntimeError("X is integer-valued but PsychAD's X is expected to be normalised; "
                               "the layout assumption in this script no longer holds, so refusing")

        genes = _decode_str_array(fin[GENE_FIELD][:])
        if len(genes) != n_var:
            raise RuntimeError(f"{GENE_FIELD} length {len(genes)} != n_var {n_var}")
        bad = [g for g in genes if not g.startswith("ENSG")]
        if bad:
            raise RuntimeError(f"{GENE_FIELD} are not all ENSG ids; first offenders {bad[:5]}")
        if len(set(genes)) != len(genes):
            raise RuntimeError(f"{GENE_FIELD} contains duplicates")

        n_obs = n_obs_all if limit is None else min(limit, n_obs_all)
        barcodes = _decode_str_array(fin[BARCODE_FIELD][:n_obs])
        if len(set(barcodes)) != len(barcodes):
            raise RuntimeError(f"{BARCODE_FIELD} are not unique")

        d = fin[DONOR_FIELD]
        cats = _decode_str_array(d["categories"][:])
        donors = [cats[c] if 0 <= c < len(cats) else "" for c in d["codes"][:n_obs]]

    return {"n_obs": n_obs, "n_obs_all": n_obs_all, "n_var": n_var,
            "genes": genes, "barcodes": barcodes, "donors": donors}


def build_query(dst: Path, meta: dict, limit: int | None) -> float:
    """Query h5ad whose X is the RAW COUNTS layer, built without materialising the matrix."""
    t0 = time.time()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    skeleton = anndata.AnnData(
        X=sp.csr_matrix((meta["n_obs"], meta["n_var"]), dtype="float32"),
        obs=pd.DataFrame(index=pd.Index(meta["barcodes"], name="cell_id")),
        var=pd.DataFrame(index=pd.Index(meta["genes"], name="ensg")))
    skeleton.write_h5ad(dst)

    if limit is None:
        # HDF5-level streamed copy: no dense or CSR array ever reaches Python memory.
        with h5py.File(dst, "a") as fout, h5py.File(SRC, "r") as fin:
            del fout["X"]
            fin.copy(COUNTS_LAYER, fout, name="X")
    else:
        with h5py.File(SRC, "r") as fin:
            g = fin[COUNTS_LAYER]
            indptr = g["indptr"][: meta["n_obs"] + 1]
            lo, hi = int(indptr[0]), int(indptr[-1])
            X = sp.csr_matrix((g["data"][lo:hi], g["indices"][lo:hi], indptr - indptr[0]),
                              shape=(meta["n_obs"], meta["n_var"]))
        a = anndata.AnnData(X=X,
                            obs=pd.DataFrame(index=pd.Index(meta["barcodes"], name="cell_id")),
                            var=pd.DataFrame(index=pd.Index(meta["genes"], name="ensg")))
        dst.unlink(missing_ok=True)
        a.write_h5ad(dst)

    # The built query is verified rather than assumed: raw counts, ENSG vars, aligned barcodes.
    check = anndata.read_h5ad(dst, backed="r")
    try:
        if tuple(check.X.shape) != (meta["n_obs"], meta["n_var"]):
            raise RuntimeError(f"built query shape {tuple(check.X.shape)} is wrong")
        if not all(str(v).startswith("ENSG") for v in check.var_names[:3]):
            raise RuntimeError("built query var_names are not ENSG")
        if [str(v) for v in check.obs_names[:3]] != meta["barcodes"][:3]:
            raise RuntimeError("built query obs_names do not match the source barcodes")
        head = check.X[: min(64, meta["n_obs"])]
        vals = head.data if sp.issparse(head) else np.asarray(head).ravel()
        if vals.size and not np.allclose(vals, np.rint(vals)):
            raise RuntimeError("built query X is not integer-valued; the counts swap failed")
    finally:
        check.file.close()
    return time.time() - t0


def summarise(csv_path: Path, meta: dict) -> dict:
    """Label distribution and assignment confidence, the two things a mismatch shows up in."""
    skip = 0
    with csv_path.open() as fh:
        for line in fh:
            if line.startswith("#"):
                skip += 1
            else:
                break
    df = pd.read_csv(csv_path, skiprows=skip)
    name_col = next(c for c in df.columns if c.endswith("_name") or c == "supercluster_name")
    prob_col = next((c for c in df.columns if "bootstrapping_probability" in c), None)
    conf = float(df[prob_col].mean()) if prob_col else float("nan")
    counts = df[name_col].value_counts()
    return {"n_rows": int(len(df)), "n_labels": int(counts.size),
            "mean_bootstrapping_probability": round(conf, 4),
            "label_column": name_col,
            "top_labels": {str(k): int(v) for k, v in counts.head(12).items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="annotate only the first N nuclei; the confidence pilot")
    # THE DEPLOYED SEA-AD ANNOTATION'S OWN VALUES, read from its summary.json rather than chosen
    # here: n_processors 16 and rng_seed 1234. The pricing pilot ran at 8 and 42, so its 2.98 h
    # projection is an upper bound on the mapper term rather than a prediction of it.
    ap.add_argument("--n-processors", type=int, default=16,
                    help="matches the deployed SEA-AD annotation")
    ap.add_argument("--rng-seed", type=int, default=1234,
                    help="matches the deployed SEA-AD annotation")
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()

    for p in (SRC, STATS, MARKERS):
        if not p.exists():
            raise RuntimeError(f"pipeline input missing: {p}")

    tag = "full" if args.limit is None else f"pilot{args.limit}"
    out_dir = WORK / tag
    query = out_dir / "query.h5ad"
    t_start = time.time()

    meta = _read_inputs(args.limit)
    print(f"PsychAD {tag}: {meta['n_obs']:,} of {meta['n_obs_all']:,} nuclei x "
          f"{meta['n_var']:,} genes; counts layer verified integer, X verified normalised",
          flush=True)

    if query.exists() and not args.force_rerun:
        print(f"[resume] {query} exists; reusing it (pass --force-rerun to rebuild)", flush=True)
        t_query = 0.0
    else:
        t_query = build_query(query, meta, args.limit)
        print(f"  query built in {t_query/60:.2f} min, {query.stat().st_size/1e9:.1f} GB",
              flush=True)

    csv_path, json_path, cfg = _run_mapper(
        query_path=query, output_dir=out_dir, tmp_dir=out_dir / "tmp",
        precomputed_stats=STATS, query_markers=MARKERS,
        n_processors=args.n_processors, rng_seed=args.rng_seed,
        force_rerun=args.force_rerun)
    t_map = time.time() - t_start - t_query
    summary = summarise(csv_path, meta)
    print(f"  mapped in {t_map/60:.2f} min; {summary['n_labels']} distinct labels over "
          f"{summary['n_rows']:,} nuclei", flush=True)
    print(f"  MEAN BOOTSTRAPPING PROBABILITY {summary['mean_bootstrapping_probability']:.4f}"
          f"{'   WARNING: below 0.5, suspect a gene-space mismatch' if summary['mean_bootstrapping_probability'] < 0.5 else ''}",
          flush=True)
    for k, v in list(summary["top_labels"].items())[:8]:
        print(f"    {k:44s} {v:,}")

    (out_dir / "provenance.json").write_text(json.dumps({
        "when": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": str(SRC), "counts_layer": COUNTS_LAYER,
        "gene_field": GENE_FIELD, "barcode_field": BARCODE_FIELD,
        "why_the_layer_and_not_X": "PsychAD's X is log-normalised (1.2984 to 9.0183, "
                                   "non-integer) while layers/counts holds integers over the "
                                   "identical sparsity pattern; the deployed config is "
                                   "normalization='raw'",
        "config_that_ran": cfg,
        "config_source": "scripts/resdec_mhe/resilience_ops/reannotate_seaad.py::_run_mapper, "
                         "imported rather than retyped so the procedure matches ROSMAP and SEA-AD",
        "n_obs": meta["n_obs"], "n_obs_all": meta["n_obs_all"], "n_var": meta["n_var"],
        "query_build_min": round(t_query / 60, 2), "map_min": round(t_map / 60, 2),
        "summary": summary,
    }, indent=1) + "\n")

    # Donor assignment is written beside the labels so the pseudobulk build needs no second read.
    pd.DataFrame({"cell_id": meta["barcodes"], "donor": meta["donors"]}).to_csv(
        out_dir / "cell_to_donor.csv", index=False)
    print(f"\n[WROTE] {out_dir.relative_to(_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
