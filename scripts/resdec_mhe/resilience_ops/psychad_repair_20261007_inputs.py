"""Explicit target/substrate/LIANA stages for the PsychAD repair; not run on import."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from scripts.resdec_mhe.resilience_ops import psychad_repair_20261007_common as C


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def validate_consumed_magnitudes(result: pd.DataFrame):
    """Reject invalid consumed ranks before the unchanged edge serializer.

    Empty original results are valid. Nonfinite unconsumed logFC/specificity
    columns are retained; no rank is clipped, filled or silently discarded.
    """
    if not len(result):
        return
    if "magnitude_rank" not in result:
        raise ValueError("Nonempty LIANA result lacks consumed magnitude_rank")
    ranks = result["magnitude_rank"].to_numpy(dtype=float)
    if not np.isfinite(ranks).all() or np.any(ranks < 0) or np.any(ranks > 1):
        raise ValueError("Consumed LIANA magnitude ranks must all be finite within original rank range0–1")


def build_targets(out: Path, decision: dict, resume: bool = False):
    """Correct Stage IV/VI, then execute the original intended sklearn OLS target."""
    from sklearn.linear_model import LinearRegression

    from scripts.resdec_mhe.resilience_ops.run_psychad_fullstack import (
        gpath_mirror_from_staging,
    )

    ids = C.roster()
    meta = C.metadata(ids)
    prefix = out / "targets"
    prefix.mkdir(parents=True, exist_ok=True)
    path = prefix / "external_targets.npz"
    identity = {"metadata_sha256": C.sha(C.METADATA), "donor_ids": ids,
                "namespace_decision": decision, "parser": C.BRAAK}
    record_path = prefix / "target_contract.json"
    if path.exists():
        record = C.read_json(record_path)
        if not resume or record["identity"] != identity or record["npz_sha256"] != C.sha(path):
            raise FileExistsError("Existing target stage differs or --resume was not selected")
        return
    stage_counts = meta["Braak"].value_counts().to_dict()
    if stage_counts.get("Stage IV") != 68 or stage_counts.get("Stage VI") != 290:
        raise ValueError("Corrected literal Stage IV/VI counts disagree with frozen762 source")
    P = meta[["braak_n", "cerad_n"]].to_numpy(float)
    raw = meta["cdr_oriented"].to_numpy(float)
    cdr = -raw
    fit = LinearRegression().fit(P, cdr)
    residual = -(cdr - fit.predict(P))
    proxy = gpath_mirror_from_staging(P[:, 0], P[:, 1])
    if not np.isfinite(residual).all() or not np.isfinite(proxy).all():
        raise ValueError("Corrected target/proxy is nonfinite")
    np.savez(path, val_subject_ids=np.array(ids, dtype=object),
             raw=raw.astype(np.float32), copath=residual.astype(np.float32),
             braak=P[:, 0], cerad=P[:, 1], gpath_proxy=proxy)
    C.write_json(record_path, {"identity": identity, "npz_sha256": C.sha(path),
        "definition": "Negate CDR minus sklearn LinearRegression fit/prediction on numeric Braak and CERAD across the frozen762 donors; exact intended original procedure",
        "parser_correction": "Exact literal Stage0/I/II/III/IV/V/VI dictionary; legacy prefix regex collapsed IV to I and VI to V",
        "literal_braak_counts": stage_counts,
        "donor_roster_changed": False, "raw_CDR_orientation_changed": False,
        "coefficients": fit.coef_.tolist(), "intercept": float(fit.intercept_),
        "gpath_proxy": "Original Braak/CERAD nanmean/nanstd z-average, then0.6319 scale and0.7613 location; only numeric stage parsing corrected",
        "legacy_wrong_target": {"path": str(C.OLD_TARGET), "sha256": C.sha(C.OLD_TARGET),
                                "role": "Historical legacy-parser result; never primary target"}})


def stream_donors(decision: dict, requested_ids: list[str]):
    """One exact label join and one complete donor count block per selected donor."""
    from scripts.resdec_mhe.resilience_ops.build_psychad_cell_tensors import (
        donor_blocks,
    )
    from scripts.resdec_mhe.resilience_ops.build_psychad_pseudobulk import (
        _decode,
        read_labels,
    )
    from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
        map_cell_type_indices,
    )

    wanted = set(requested_ids)
    if len(wanted) != len(requested_ids) or not wanted.issubset(set(C.roster())):
        raise ValueError("Requested count stream must use distinct frozen scoring donors")
    labels = read_labels(C.ANNOTATION)
    ct_indices, unknown = map_cell_type_indices(labels["supercluster_name"].to_numpy())
    if unknown:
        raise ValueError(f"Unexpected labels outside the frozen31 population vocabulary: {unknown}")
    with h5py.File(C.H5AD, "r") as source:
        counts = source["layers/counts"]
        n_obs, n_var = [int(x) for x in counts.attrs["shape"]]
        if len(labels) != n_obs:
            raise ValueError("Original annotation must cover the entire source count row axis")
        barcodes = _decode(source["obs/barcodekey"][:])
        if barcodes != labels["cell_id"].astype(str).tolist():
            raise ValueError("Count barcodes and canonical annotation disagree in order")
        var_names = _decode(source["var/gene_id"][:])
        panel, cols, present, missing, coverage = C.panel_mapping(var_names, decision)
        donor = source["obs/SubID_export_synapse"]
        codes = donor["codes"][:]
        categories = _decode(donor["categories"][:])
        blocks = {d: (lo, hi) for d, lo, hi in donor_blocks(codes, categories)}
        if any(d not in blocks for d in requested_ids):
            raise ValueError("A frozen scoring donor lacks its source count block")
        for d in requested_ids:
            lo, hi = blocks[d]
            if not np.all(labels["donor"].iloc[lo:hi].astype(str).to_numpy() == d):
                raise ValueError("Canonical annotation donor join differs from source donor block")
            ip = counts["indptr"][lo:hi+1]
            begin, end = int(ip[0]), int(ip[-1])
            block = sp.csr_matrix((counts["data"][begin:end], counts["indices"][begin:end], ip-ip[0]),
                                  shape=(hi-lo, n_var))[:, cols]
            if not np.isfinite(block.data).all() or np.any(block.data < 0) or not np.array_equal(block.data, np.rint(block.data)):
                raise ValueError("Selected layers/counts block is not finite nonnegative integer UMI counts")
            yield d, block, ct_indices[lo:hi], barcodes[lo:hi], panel, present, missing, coverage


def graph_for_donor(out: Path, donor: str, counts, ct, barcodes, panel, present,
                    decision: dict, n_jobs: int, resume: bool):
    """Call the exact original LIANA1.7.1 caller; failures never become empty graphs."""
    start = time.perf_counter()
    from importlib.metadata import version

    import anndata as ad
    import scanpy as sc

    from scripts.data.run_liana import run_liana_single_subject
    from src.data.constants import CELL_TYPE_ORDER, CELLCHATDB_PATH
    from src.data.liana_processing import build_subject_ccc_features

    if version("liana") != "1.7.1" or not CELLCHATDB_PATH.is_file():
        raise RuntimeError("LIANA1.7.1 and the canonical CellChatDB category file are required")
    prefix = out / "graphs"
    prefix.mkdir(parents=True, exist_ok=True)
    graph_path, parquet_path = prefix / f"{donor}.npz", prefix / f"liana_{donor}.parquet"
    record_path = prefix / f"{donor}.json"
    identity = {"namespace_decision": decision, "donor": donor,
                "raw_selected_counts": {"data": array_sha(counts.data),
                    "indices": array_sha(counts.indices), "indptr": array_sha(counts.indptr)},
                "cell_labels_sha256": array_sha(ct),
                "barcodes_sha256": hashlib.sha256(json.dumps(barcodes).encode()).hexdigest(),
                "caller_sha256": C.sha(C.ROOT / "scripts/data/run_liana.py"),
                "serializer_sha256": C.sha(C.ROOT / "src/data/liana_processing.py"),
                "database_sha256": C.sha(CELLCHATDB_PATH),
                "recipe": C.graph_recipe(n_jobs)}
    if graph_path.exists():
        old = C.read_json(record_path)
        if not resume or old["identity"] != identity or old["status"] not in ("success_nonempty", "success_empty"):
            raise FileExistsError("Existing graph stage differs or --resume was not selected")
        if C.sha(graph_path) != old["graph_sha256"] or C.sha(parquet_path) != old["parquet_sha256"]:
            raise ValueError("Existing graph artifact changed")
        return old
    coo = counts.tocoo()
    full = sp.coo_matrix((coo.data.astype(np.float32), (coo.row, present[coo.col])),
                         shape=(counts.shape[0], 4785)).tocsr()
    labels = np.asarray(CELL_TYPE_ORDER, dtype=object)[ct]
    obs = pd.DataFrame({"supercluster_name": labels, "donor_id": donor}, index=pd.Index(barcodes))
    var = pd.DataFrame(index=pd.Index(panel))
    a = ad.AnnData(X=full, obs=obs, var=var)
    a.raw = a.copy()  # Original consumed count scale, not log-normalized .raw.
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    try:
        result = run_liana_single_subject(a, cell_type_column="supercluster_name",
            resource_name="CellChatDB", min_cells=10, n_perms=100, seed=42, n_jobs=n_jobs)
        result["subject_id"] = donor
        result.to_parquet(parquet_path)
        validate_consumed_magnitudes(result)
        graph = build_subject_ccc_features(result, CELL_TYPE_ORDER, compute_adjacency=False)
        if len(result) and graph["n_edges"] == 0:
            raise ValueError("LIANA returned interactions but no valid consumed graph edges; this is not a naturally empty result")
        np.savez(graph_path, edge_index=graph["edge_index"], edge_type=graph["edge_type"],
                 edge_attr=graph["edge_attr"], donor_id=np.array(donor),
                 cell_type_order=np.asarray(CELL_TYPE_ORDER, dtype=object))
        valid_types = int(np.sum(np.bincount(ct, minlength=31) >= 10))
        record = {"identity": identity, "status": "success_nonempty" if graph["n_edges"] else "success_empty",
                  "valid_empty_reason": None if graph["n_edges"] else ("fewer_than_two_min10_populations" if valid_types < 2 else "original_LIANA_returned_zero_interactions"),
                  "n_nuclei": len(ct), "n_min10_populations": valid_types,
                  "liana_rows": len(result), "n_edges": graph["n_edges"],
                  "graph_sha256": C.sha(graph_path), "parquet_sha256": C.sha(parquet_path),
                  "elapsed_seconds_including_hash_and_serialization": time.perf_counter()-start,
                  "recipe": identity["recipe"],
                  "nonfinite_magnitude_rows": 0,
                  "zero_unavailable_channels": "Width adaptation for explicitly unavailable source channels; no measured biological-zero claim"}
        C.write_json(record_path, record)
        return record
    except Exception as error:
        C.write_json(record_path, {"status": "failed", "identity": identity,
                                  "error_type": type(error).__name__, "error": str(error)})
        raise


def build_inputs(out: Path, decision: dict, *, substrate: bool, graphs: bool,
                 graph_donors: list[str] | None = None, n_jobs: int = 1, resume: bool = False):
    """One selected762-subset pass can regenerate both substrate and graph inputs."""
    start = time.perf_counter()
    from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
        PseudobulkAccumulator,
        assemble_full_output,
        normalize_present_chunk,
    )
    from src.analysis.replication.seaad_cell_tensors import build_cell_data
    from src.data.constants import CELL_TYPE_ORDER

    ids = C.roster()
    if substrate and graph_donors is not None:
        raise ValueError("Substrate regeneration must cover the full frozen762 roster")
    requested = ids if substrate or graph_donors is None else graph_donors
    prefix = out / "substrate"
    cell_root = prefix / "cell_tensors"
    if substrate:
        if decision["choice"] != "source_verified":
            raise ValueError("Recorded mapping reuses original canonical substrates")
        cell_root.mkdir(parents=True, exist_ok=True)
    summaries, graph_records = {}, []
    for donor, counts, ct, barcodes, panel, present, missing, coverage in stream_donors(decision, requested):
        if substrate:
            accumulator = PseudobulkAccumulator(len(present))
            accumulator.update(counts, np.full(len(ct), donor, dtype=object), ct)
            means, numbers = accumulator.finalize()
            assembled = assemble_full_output(means, numbers, present, missing, 4785)[donor]
            normalized = np.asarray(normalize_present_chunk(counts).todense(), dtype=np.float32)
            by_type = {}
            for k, name in enumerate(CELL_TYPE_ORDER):
                rows = np.flatnonzero(ct == k)
                if len(rows):
                    full = np.zeros((len(rows), 4785), dtype=np.float32)
                    full[:, present] = normalized[rows]
                    by_type[name] = full
            cd, offsets = build_cell_data(by_type, min_cells_threshold=50,
                                         max_cells_per_type=1000, seed=42, n_genes=4785)
            cell_path = cell_root / f"{donor}.pt"
            identity = {"namespace_decision": decision, "donor_id": donor,
                        "counts_sha256": array_sha(counts.data),
                        "indices_sha256": array_sha(counts.indices),
                        "indptr_sha256": array_sha(counts.indptr), "labels_sha256": array_sha(ct)}
            cell_record = cell_root / f"{donor}.json"
            if cell_path.exists():
                old = C.read_json(cell_record)
                if not resume or old["identity"] != identity or C.sha(cell_path) != old["sha256"]:
                    raise FileExistsError(f"Staged nucleus source changed or --resume absent: {cell_path}")
                cached = torch.load(cell_path, map_location="cpu", weights_only=False, mmap=True)
                if not np.array_equal(np.asarray(cached["cell_data"]), cd) or not np.array_equal(np.asarray(cached["cell_offsets"]), offsets):
                    raise ValueError("Regenerated original-rule nucleus input differs from its staged cache")
            else:
                torch.save({"cell_data": torch.from_numpy(cd), "cell_offsets": torch.from_numpy(offsets),
                            "donor_id": donor, "region": "PFC", "n_cells_kept": int(offsets[-1]),
                            "cell_type_order": list(CELL_TYPE_ORDER)}, cell_path)
                C.write_json(cell_record, {"identity": identity, "sha256": C.sha(cell_path)})
            summaries[donor] = assembled
        if graphs:
            graph_records.append(graph_for_donor(out, donor, counts, ct, barcodes, panel,
                                                 present, decision, n_jobs, resume))
        print(f"inputs {donor}: nuclei={len(ct)} substrate={substrate} graph={graphs}", flush=True)
    if substrate:
        if list(summaries) != ids:
            raise ValueError("Regenerated substrate did not preserve the exact762 ordered roster")
        pb_path = prefix / "psychad_pseudobulk.npz"
        np.savez_compressed(pb_path, pseudobulk=np.stack([summaries[d]["pseudobulk"] for d in ids]),
            subject_ids=np.asarray(ids, dtype=object), cell_counts=np.stack([summaries[d]["cell_counts"] for d in ids]),
            cell_type_mask=np.stack([summaries[d]["cell_type_mask"] for d in ids]),
            gene_names=np.asarray(panel, dtype=object), cell_types=np.asarray(CELL_TYPE_ORDER, dtype=object))
        np.save(cell_root / "gene_names.npy", np.asarray(panel, dtype=object))
        C.write_json(prefix / "manifest.json", {"namespace_decision": decision, "donor_ids": ids,
            "pseudobulk": str(pb_path), "pseudobulk_sha256": C.sha(pb_path),
            "cell_tensors": str(cell_root), "coverage": coverage,
            "elapsed_seconds_including_join_and_graphs": time.perf_counter()-start,
            "recipe": "Original PseudobulkAccumulator+assemble_full_output+normalize_present_chunk; original nucleus sampler min50/cap1000/seed42 per donor",
            "normalization_changed": "Verified recovered genes add counts to the panel denominator; all normalized feature identities are new",
            "cell_inputs": {d: C.sha(cell_root / f"{d}.pt") for d in ids}})
    if graphs:
        C.write_json(out / "graphs/manifest.json", {"namespace_decision": decision,
            "requested_donor_ids": requested, "full_frozen_roster": requested == ids,
            "records": graph_records, "raw_source": C.source_identity(C.H5AD),
            "elapsed_seconds_including_join_and_optional_substrate": time.perf_counter()-start,
            "annotation_sha256": C.sha(C.ANNOTATION / "output.csv"),
            "donor_join_sha256": C.sha(C.ANNOTATION / "cell_to_donor.csv")})
