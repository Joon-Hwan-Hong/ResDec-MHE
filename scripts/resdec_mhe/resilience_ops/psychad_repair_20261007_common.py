"""Frozen input/target contracts for the separately staged PsychAD repair.

This module reads existing inputs. Scientific execution is only in explicit
substrate, graph, base and forward entry points. It never modifies old outputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".scratchpad/psychad_repair_20261007"
SOURCE_CONTRACT = WORK / "source_contract"
PANEL = ROOT / "data/precomputed/gene_names.npy"
PB = ROOT / "outputs/canonical/psychad_pseudobulk.npz"
CELLS = ROOT / "outputs/replication/psychad/cell_tensors"
TRANSPORT = ROOT / "outputs/canonical/psychad_transport.json"
OLD_TARGET = ROOT / "outputs/replication/psychad/efficacy_transport/base/raw/tabpfn_outer_fold0.npz"
H5AD = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
ANNOTATION = ROOT / "outputs/canonical/psychad_reannotation/full"
CROSSWALK = ROOT / "outputs/monocyte_quant/_matrix/gene_id_to_symbol.csv"
METADATA = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata/NPS-AD_individual_metadata.csv")
ROSMAP_METADATA = ROOT / "data/metadata_ROSMAP/metadata.csv"
ROUTES = ("raw", "copath")
MODES = ("composite", "zeros")
FOLDS = tuple(range(5))
BRAAK = {"Stage 0": 0, "Stage I": 1, "Stage II": 2, "Stage III": 3,
         "Stage IV": 4, "Stage V": 5, "Stage VI": 6}
CERAD = {"None/No AD/C0": 0, "Sparse/Possible/C1": 1,
         "Moderate/Probable/C2": 2, "Frequent/Definite/C3": 3}


def sha(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def staged_root(path) -> Path:
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / ".scratchpad"):
        raise ValueError("Repair outputs must remain under project .scratchpad")
    path.mkdir(parents=True, exist_ok=True)
    return path


def roster() -> list[str]:
    ids = [str(x) for x in read_json(TRANSPORT)["donor_ids"]]
    if len(ids) != 762 or len(set(ids)) != 762:
        raise ValueError("Frozen PsychAD roster must contain exactly762 unique donors")
    return ids


def namespace_decision(path: Path) -> dict:
    decision = read_json(path)
    if decision.get("approved") is not True:
        raise ValueError("Namespace method choice is awaiting explicit author approval")
    if decision.get("choice") not in ("recorded", "source_verified"):
        raise ValueError("Namespace choice must be recorded or source_verified")
    source = SOURCE_CONTRACT / "namespace_readback.json"
    if decision.get("source_namespace_sha256") != sha(source):
        raise ValueError("Namespace decision does not bind the audited source mapping")
    if decision["choice"] == "source_verified":
        mapping = Path(decision["recovery_map_path"])
        if not mapping.is_absolute():
            mapping = ROOT / mapping
        if sha(mapping) != decision["recovery_map_sha256"]:
            raise ValueError("Source-verified recovery mapping changed")
    return decision


def panel_mapping(var_names: list[str], decision: dict):
    """Apply only exact source-verified, explicitly approved training/assay gene IDs."""
    from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
        resolve_panel_columns,
    )

    panel = [str(x) for x in np.load(PANEL, allow_pickle=True)]
    audit = read_json(SOURCE_CONTRACT / "namespace_readback.json")
    if sha(PANEL) != audit["panel_sha256"] or sha(CROSSWALK) != audit["crosswalk_sha256"]:
        raise ValueError("Panel/crosswalk changed since namespace audit")
    rows = audit["rows"]
    if [x["symbol"] for x in rows] != panel:
        raise ValueError("Namespace audit panel order differs from frozen4785 symbols")
    selected = [x["recorded_first_id"] for x in rows]
    recovered = []
    if decision["choice"] == "source_verified":
        mapping_path = Path(decision["recovery_map_path"])
        if not mapping_path.is_absolute():
            mapping_path = ROOT / mapping_path
        mapping = read_json(mapping_path)
        if mapping["panel_symbols"] != panel or mapping["panel_sha256"] != sha(PANEL):
            raise ValueError("Verified training-source map has the wrong panel identity")
        if any(mapping[k] for k in ("source_id_conflicts", "duplicate_panel_source_ids", "duplicate_psychad_var_ids")):
            raise ValueError("Training/assay gene identity is unresolved or nonunique")
        verified = mapping["rows"]
        if len(verified) != 4785 or len(mapping["panel_gene_ids"]) != 4785:
            raise ValueError("Verified namespace must retain every fixed panel axis")
        if [x["panel_index"] for x in verified] != list(range(4785)):
            raise ValueError("Verified namespace rows are not in fixed panel order")
        if any(x["symbol"] != panel[i] or x["source_ensembl_id"] != mapping["panel_gene_ids"][i]
               or x["dlpfc_ensg"] != x["source_ensembl_id"]
               or x["multiregion_ensg"] != x["source_ensembl_id"] for i, x in enumerate(verified)):
            raise ValueError("Training-source IDs do not match the claimed panel identity")
        if not all(x["source_agreement"] for x in verified):
            raise ValueError("Every selected source ID must be verified in both training resources")
        for change in mapping["changes"]:
            index = int(change["panel_index"])
            if panel[index] != change["symbol"] or selected[index] != change["old_id"]:
                raise ValueError("Approved recovery row does not match the recorded panel mapping")
            recovered.append(change)
        selected = mapping["panel_gene_ids"]
        for row in verified:
            column = row["psychad_var_column"]
            # This audit field denotes PsychAD availability, not proof that
            # the source locus was measured in ROSMAP. All training-source
            # IDs are separately checked against both original resources.
            if row["training_source_measured"] != row["available"] or row["available"] != (column is not None):
                raise ValueError("Verified assay availability fields disagree")
            if column is not None and (not isinstance(column, int) or column < 0
                                      or column >= len(var_names)
                                      or var_names[column] != row["source_ensembl_id"]):
                raise ValueError("Actual assay column differs from independently verified source mapping")
            if column is None and row["source_ensembl_id"] in var_names:
                raise ValueError("Claimed unavailable source ID is present in the assay")
    columns, present, _unavailable, missing = resolve_panel_columns(var_names, selected)
    expected = int(decision["n_available"]) if decision["choice"] == "source_verified" else 4430
    if len(panel) != 4785 or len(columns) != expected:
        raise ValueError("Selected namespace coverage disagrees with audited source")
    coverage = {"choice": decision["choice"], "n_panel": 4785,
                "n_available": len(columns), "n_unavailable": len(missing),
                "n_namespace_unmapped": 0 if decision["choice"] == "source_verified" else audit["unmapped_symbol"],
                "recovered": recovered, "remaining_unavailable_symbols": [panel[i] for i in missing],
                "training_locus_identity": "Recovery is restricted to independently verified exact training-source and assay IDs",
                "meaning": "Unavailable channels are namespace/assay-availability adaptations, not biological absence"}
    return panel, columns, present, missing, coverage


def metadata(ids: list[str]) -> pd.DataFrame:
    """Read original endpoint/covariates without fitting its pathology residual again."""
    frame = pd.read_csv(METADATA, low_memory=False)
    if not frame["individualID"].astype(str).is_unique:
        raise ValueError("Duplicate PsychAD individual metadata rows")
    frame = frame.set_index(frame["individualID"].astype(str)).reindex(ids)
    # Exact literal mapping corrects the legacy prefix-regex IV->I / VI->V bug.
    frame["braak_n"] = frame["Braak"].astype(str).map(BRAAK)
    frame["cerad_n"] = frame["amyCerad"].astype(str).map(CERAD)
    frame["cdr_oriented"] = -pd.to_numeric(frame["CDR"], errors="coerce")
    for column in ("sex", "ageDeath", "braak_n", "cerad_n", "cdr_oriented"):
        if frame[column].isna().any():
            raise ValueError(f"Frozen roster has missing {column}; no new imputation is authorized")
    return frame


def metadata_aliases(ids: list[str], frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Alias observed PsychAD fields for the unchanged trained metadata loader.

    APOE codes are passed as the original numeric allele-pair values. The
    upstream loader sets allele PRESENCE bits (44 has e4=1), not dosage.
    """
    from scripts.resdec_mhe.resilience_ops.run_psychad_fullstack import psychad_age

    frame = metadata(ids) if frame is None else frame
    if frame.index.astype(str).tolist() != ids:
        raise ValueError("Metadata aliases must retain exact external donor order")
    sex = frame["sex"].astype(str).str.lower().map({"male": 1.0, "female": 0.0})
    if sex.isna().any():
        raise ValueError("Unrecognized PsychAD sex value")
    source_apoe = frame["apoeGenotype"].astype("string")
    valid = source_apoe.isna() | source_apoe.isin(["22", "23", "24", "33", "34", "44", "missing or unknown"])
    if not valid.all():
        raise ValueError("Unrecognized PsychAD APOE genotype; no inferred code is authorized")
    apoe = source_apoe.map({str(n): float(n) for n in (22, 23, 24, 33, 34, 44)})
    age = psychad_age(frame["ageDeath"].to_numpy())
    if not np.isfinite(age).all():
        raise ValueError("Nonfinite observed age in fixed scoring roster")
    return pd.DataFrame({"ROSMAP_IndividualID": ids,
                         "apoe_genotype": apoe.to_numpy(dtype=float, na_value=np.nan),
                         "msex": sex.to_numpy(float), "age_death": age})


def metadata_csv(out: Path, ids: list[str]) -> Path:
    """Stage immutable source aliases; execution remains in explicit stages."""
    frame = metadata_aliases(ids)
    path = out / "metadata/film_source.csv"
    payload = frame.to_csv(index=False)
    if path.exists() and path.read_text() != payload:
        raise FileExistsError("Staged metadata aliases differ from the observed source")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(payload)
    return path


def metadata_vectors(ids: list[str], path: Path, age_mean: float, age_std: float) -> np.ndarray:
    """Invoke the exact original presence-bit/missingness/age constructor."""
    from src.data.tabpfn_input import METADATA_FIELDS, load_metadata_vector

    values = []
    for donor in ids:
        vector, fields = load_metadata_vector(donor, path, age_mean=age_mean, age_std=age_std)
        if fields != METADATA_FIELDS:
            raise ValueError("Original trained metadata field order changed")
        values.append(vector.numpy())
    return np.stack(values)


def graph_reference_files() -> list[Path]:
    """Pin installed LIANA sources and the actual preprocessing functions."""
    import inspect

    import liana
    import scanpy as sc

    package = Path(inspect.getfile(liana)).parent
    files = list(package.rglob("*.py"))
    files += [Path(inspect.getfile(sc.pp.normalize_total)),
              Path(inspect.getfile(sc.pp.log1p))]
    return sorted(set(files))


def graph_recipe(n_jobs: int) -> dict:
    """Complete original caller settings and installed runtime identities."""
    from importlib.metadata import version

    return {"liana": "1.7.1", "use_raw": True,
            "raw_units": "integer UMI counts stored float32", "panel_width": 4785,
            "cell_type_column": "supercluster_name", "expr_prop": 0.1,
            "min_cells": 10, "n_perms": 100, "seed": 42,
            "n_jobs": n_jobs, "resource": "CellChatDB",
            "normalization_of_X_only": "normalize_total(target_sum=10000) then log1p; raw remains counts",
            "default_methods": "Unchanged original LIANA rank_aggregate defaults",
            "library_versions": {name: version(name) for name in
                                 ("liana", "scanpy", "anndata", "numpy", "pandas", "scipy")},
            "reference_sha256": {str(p): sha(p) for p in graph_reference_files()}}


def external_target(route: str, ids: list[str], out: Path) -> np.ndarray:
    if route not in ROUTES:
        raise ValueError(route)
    target_path = out / "targets/external_targets.npz"
    with np.load(target_path, allow_pickle=True) as z:
        got = [str(x) for x in z["val_subject_ids"]]
        if got != ids:
            raise ValueError("Corrected target cache is not in frozen762 order")
        y = np.asarray(z["raw" if route == "raw" else "copath"], dtype=np.float32).copy()
    if not np.isfinite(y).all():
        raise ValueError("Corrected external target has nonfinite values")
    return y


def route_context(route: str, fold: int):
    record = read_json(SOURCE_CONTRACT / "fold_cache_readback.json")[fold]["routes"][route]
    path = ROOT / record["path"]
    if sha(path) != record["hash"]:
        raise ValueError("Frozen fold context cache changed")
    with np.load(path, allow_pickle=True) as z:
        ids = [str(x) for x in z["subject_ids"]]
        y = np.asarray(z["y_true"], dtype=np.float32).copy()
    if ids != record["IDs"] or len(ids) != (412 if fold == 0 else 413):
        raise ValueError("Fold context IDs/order must remain exactly as recorded")
    if not np.isfinite(y).all():
        raise ValueError("Frozen ROSMAP context labels are not finite")
    return ids, y, path


def checkpoint(route: str, fold: int):
    records = read_json(SOURCE_CONTRACT / "checkpoint_pin_readback.json")
    record = next(x for x in records if x["target_route"] == route and x["fold"] == fold)
    path = ROOT / record["path"]
    config = Path(record["config"])
    if not config.is_absolute():
        config = ROOT / config
    if sha(path) != record["sha256"]:
        raise ValueError("A frozen checkpoint changed")
    return path, config


def input_locations(out: Path, decision: dict):
    if decision["choice"] == "recorded":
        return PB, CELLS
    manifest = read_json(out / "substrate/manifest.json")
    if manifest["namespace_decision"] != decision or manifest["donor_ids"] != roster():
        raise ValueError("Recovered substrate has a different decision/roster")
    if sha(manifest["pseudobulk"]) != manifest["pseudobulk_sha256"]:
        raise ValueError("Staged recovered expression artifact changed")
    return Path(manifest["pseudobulk"]), Path(manifest["cell_tensors"])


def query_inputs(out: Path, decision: dict, ids: list[str]):
    pb_path, cells = input_locations(out, decision)
    with np.load(pb_path, allow_pickle=True) as z:
        source_ids = [str(x) for x in z["subject_ids"]]
        pos = {s: i for i, s in enumerate(source_ids)}
        if len(pos) != len(source_ids) or any(s not in pos for s in ids):
            raise ValueError("Expression donor identity mismatch")
        rows = [pos[s] for s in ids]
        pb = np.asarray(z["pseudobulk"], dtype=np.float32)[rows].copy()
        masks = np.asarray(z["cell_type_mask"], dtype=bool)[rows].copy()
        genes = [str(x) for x in z["gene_names"]]
        cell_types = [str(x) for x in z["cell_types"]]
    from src.data.constants import CELL_TYPE_ORDER
    if genes != [str(x) for x in np.load(PANEL, allow_pickle=True)] or cell_types != CELL_TYPE_ORDER:
        raise ValueError("Neural panel/cell-population identity mismatch")
    if [str(x) for x in np.load(cells / "gene_names.npy", allow_pickle=True)] != genes:
        raise ValueError("Nucleus gene order differs from the expression/model panel")
    if pb.shape != (762, 31, 4785) or masks.shape != (762, 31):
        raise ValueError("Frozen neural dimensions changed")
    present_missing = np.isnan(pb)[masks]
    unavailable = present_missing.all(axis=0)
    if np.any(present_missing != unavailable[None, :]):
        raise ValueError("Scattered missing expression is not the approved gene-aligned adaptation")
    expected = 4785-int(decision["n_available"]) if decision["choice"] == "source_verified" else 355
    if int(unavailable.sum()) != expected:
        raise ValueError("Unavailable neural-channel count differs from namespace decision")
    # Preserve the original selected-feature NaN rule, including legitimate
    # structural zero rows for populations absent from the entire external cohort.
    unavailable_flat = np.isnan(pb).any(axis=0).reshape(-1)
    # Only known unavailable channels are zero coded; infinities are never repaired.
    pb[:, :, unavailable] = 0.0
    if not np.isfinite(pb).all():
        raise ValueError("Nonfinite consumed expression inputs")
    return pb, masks, unavailable, unavailable_flat, cells, pb_path


def source_identity(path: Path) -> dict:
    """Record large immutable input identity without claiming a whole-file content hash."""
    s = path.stat()
    return {"path": str(path), "size_bytes": s.st_size, "mtime_ns": s.st_mtime_ns,
            "identity_type": "path/size/mtime; donor count matrices are content-hashed separately"}
