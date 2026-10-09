"""Target-matched base fitting and frozen neural forwards; explicit execution only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.resdec_mhe.resilience_ops import psychad_repair_20261007_common as C


def metrics(prediction, target):
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import r2_score
    p, y = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if p.shape != (762,) or y.shape != p.shape or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Evaluation requires all762 finite ordered predictions/targets")
    # Undefined correlation is reported, never used to reject or alter predictions.
    values = {"spearman": float(spearmanr(p, y).statistic),
              "pearson": float(pearsonr(p, y).statistic), "R2": float(r2_score(y, p))}
    return {"n_donors": 762, **{k: v if np.isfinite(v) else None for k, v in values.items()},
            "uncertainty_or_hypothesis_tests": "None added"}


def build_bases(out: Path, decision: dict, device: str, resume: bool = False):
    from scripts.resdec_mhe.cogn_residual.build_rf_cache_cogn_residual import (
        _make_rf,
        _rf_predict_with_sigma,
    )
    from scripts.resdec_mhe.cogn_residual.build_stacked_cache_cogn_residual import (
        _stack_cache,
    )
    from scripts.resdec_mhe.tabpfn._helpers import (
        resolve_tabpfn_cache_dir,
        top_k_filename,
    )
    from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k
    from src.analysis.replication.base_transport import select_top_k, transport_one_fold
    from src.baselines.rf_defaults import RF_KWARGS
    from src.data.feature_loaders import load_flat_features

    resolve_tabpfn_cache_dir(default="/host/milan/tank/Joon/__external_programs/tabpfn")
    ids = C.roster()
    pb, _masks, _missing, missing_flat, _cells, pb_path = C.query_inputs(out, decision, ids)
    Xq_full = pb.reshape(762, 31*4785)
    contexts = {(r, f): C.route_context(r, f) for r in C.ROUTES for f in C.FOLDS}
    all_ids = list(dict.fromkeys(s for context, _y, _path in contexts.values() for s in context))
    features = load_flat_features(C.ROOT / "data/precomputed", all_ids)
    if set(features) != set(all_ids):
        raise ValueError("A recorded ROSMAP training-context donor lacks its feature vector")
    records = []
    for route in C.ROUTES:
        y_external = C.external_target(route, ids, out)
        prefix = out / "base" / route
        prefix.mkdir(parents=True, exist_ok=True)
        for fold in C.FOLDS:
            train_ids, y_train, context_path = contexts[(route, fold)]
            selection = top_k_filename(C.ROOT / "data/canonical", 2000, fold, "A")
            top = np.asarray(load_validated_top_k(selection, 31*4785, "A"), dtype=np.int64)
            selected = top[~missing_flat[top]]
            if not len(selected):
                raise ValueError("No source-available selected foundation features")
            Xc = select_top_k(np.stack([features[s] for s in train_ids]).astype(np.float32), selected)
            Xq = select_top_k(Xq_full, selected).astype(np.float32)
            if not np.isfinite(Xc).all() or not np.isfinite(Xq).all():
                raise ValueError("Nonfinite foundation context/query; no imputation is authorized")
            path = prefix / f"tabpfn_outer_fold{fold}.npz"
            record_path = prefix / f"fold{fold}.json"
            identity = {"namespace_decision": decision, "target_route": route, "fold": fold,
                "context_ids": train_ids, "context_cache_sha256": C.sha(context_path),
                "target_array_sha256": __import__('hashlib').sha256(y_train.tobytes()).hexdigest(),
                "external_targets_sha256": C.sha(out / "targets/external_targets.npz"),
                "pseudobulk_sha256": C.sha(pb_path), "top_k_sha256": C.sha(selection),
                "selected_indices": selected.tolist(), "raw_bracket": True, "device": device}
            if path.exists():
                old = C.read_json(record_path)
                if not resume or old["identity"] != identity or C.sha(path) != old["npz_sha256"]:
                    raise FileExistsError("Existing base differs or --resume was not selected")
                records.append(old)
                continue
            # Exact original V2_6 factory, median and quantile-spread extraction.
            tab, tab_sigma = transport_one_fold(Xc, y_train, Xq, seed=42,
                                                bracket="raw", device=device)
            tab_path = prefix / f"tabpfn_component_fold{fold}.npz"
            np.savez(tab_path, val_subject_ids=np.asarray(ids, dtype=object), y_true=y_external,
                     y_tabpfn=np.asarray(tab, np.float32), sigma_tabpfn=np.asarray(tab_sigma, np.float32),
                     train_n=np.int64(len(train_ids)))
            if route == "copath":
                # Original100-tree/depth16/seed42 RF and its unmodified spread helper.
                rf = _make_rf(dict(RF_KWARGS))
                rf.fit(Xc, y_train)
                rf_mean, rf_sigma = _rf_predict_with_sigma(rf, Xq)
                rf_path = prefix / f"rf_component_fold{fold}.npz"
                np.savez(rf_path, val_subject_ids=np.asarray(ids, dtype=object), y_true=y_external,
                         y_tabpfn=rf_mean, sigma_tabpfn=rf_sigma, train_n=np.int64(len(train_ids)))
                _stack_cache(tab_path, rf_path, path, sids_key="val_subject_ids",
                             y_key="y_tabpfn", sigma_key="sigma_tabpfn", extra_keys=("train_n",))
            else:
                # Preserve the component bytes rather than numerically reserialize them.
                import shutil
                shutil.copyfile(tab_path, path)
            with np.load(path, allow_pickle=True) as saved:
                pred = np.asarray(saved["y_tabpfn"], dtype=np.float64)
                sigma = np.asarray(saved["sigma_tabpfn"], dtype=np.float64)
            if not np.isfinite(pred).all() or not np.isfinite(sigma).all():
                raise ValueError("Original base producer returned nonfinite point/spread")
            record = {"identity": identity, "npz_sha256": C.sha(path),
                      "metrics": metrics(pred, y_external),
                      "base": "TabPFN2.6 median" if route == "raw" else "Original equal TabPFN-median/RF-mean with max component spread",
                      "original_spread_floors": "Retained only inside the imported unchanged reference producers"}
            C.write_json(record_path, record)
            records.append(record)
            print(f"base {route}/fold{fold}: context={len(train_ids)}, features={len(selected)}", flush=True)
    C.write_json(out / "base/manifest.json", {"records": records, "namespace_decision": decision,
                                               "foundation_contexts": "Recorded412/413 IDs/order and labels; no PsychAD outcome enters fitting"})


def load_graph(out: Path, donor: str, decision: dict):
    record = C.read_json(out / "graphs" / f"{donor}.json")
    path = out / "graphs" / f"{donor}.npz"
    if record["status"] not in ("success_nonempty", "success_empty"):
        raise ValueError("Missing/failed communication cache cannot become an empty graph")
    if record["identity"]["namespace_decision"] != decision or C.sha(path) != record["graph_sha256"]:
        raise ValueError("Graph input namespace or artifact identity changed")
    with np.load(path, allow_pickle=True) as z:
        if str(z["donor_id"]) != donor:
            raise ValueError("Communication cache donor identity changed")
        ei, et, ea = [np.asarray(z[k]).copy() for k in ("edge_index", "edge_type", "edge_attr")]
        graph_cell_types = [str(x) for x in z["cell_type_order"]]
    from src.data.constants import ALL_EDGE_TYPES, CELL_TYPE_ORDER
    if graph_cell_types != CELL_TYPE_ORDER:
        raise ValueError("Communication population-node order differs from the model")
    if ei.shape != (2, len(et)) or ea.shape != (len(et), 1):
        raise ValueError("Communication arrays violate the original serialized shape contract")
    if (len(et) and (ei.min() < 0 or ei.max() >= len(CELL_TYPE_ORDER))) or not np.isfinite(ea).all():
        raise ValueError("Invalid consumed communication indices/weights")
    if len(et) and (et.min() < 0 or et.max() >= len(ALL_EDGE_TYPES)):
        raise ValueError("Communication category order/indices changed")
    return {"ccc_edge_index": torch.from_numpy(ei).long(),
            "ccc_edge_type": torch.from_numpy(et).long(),
            "ccc_edge_attr": torch.from_numpy(ea).float()}


def chunk_batches(out, decision, ids, pb, masks, cells, pathology, metadata, donor_chunk):
    """CPU-resident encoder chunks carrying the exact real donor CCC triples."""
    from scripts.resdec_mhe.resilience_ops.run_fullstack_transport import (
        _collate_cell_tensors,
    )
    from src.analysis.replication.seaad_batch import build_seaad_batch
    from src.analysis.replication.seaad_model_inputs import build_region_pseudobulk
    from src.data.collate import _collate_edges
    from src.data.constants import CELL_TYPE_ORDER

    for lo in range(0, len(ids), donor_chunk):
        hi = min(lo+donor_chunk, len(ids))
        cd, offsets, samples = [], [], []
        for i, donor in enumerate(ids[lo:hi], lo):
            tensor = torch.load(cells / f"{donor}.pt", map_location="cpu", weights_only=False, mmap=True)
            if str(tensor["donor_id"]) != donor or tensor["cell_type_order"] != CELL_TYPE_ORDER:
                raise ValueError("Nucleus cache donor/population identity changed")
            data = np.asarray(tensor["cell_data"], dtype=np.float32)
            if not np.isfinite(data).all() or data.ndim != 2 or data.shape[1] != 4785:
                raise ValueError("Invalid nucleus input; no numerical repair is authorized")
            cd.append(data)
            offsets.append(np.asarray(tensor["cell_offsets"], dtype=np.int64))
            samples.append({"pseudobulk": torch.from_numpy(pb[i]), **load_graph(out, donor, decision)})
        region_pb, region_mask = build_region_pseudobulk({"DFC": pb[lo:hi]}, primary="DFC")
        data, cumulative = _collate_cell_tensors(cd, offsets)
        batch = build_seaad_batch(region_pb, region_mask, data, cumulative,
                                 pathology[lo:hi], masks[lo:hi], metadata[lo:hi])
        ei, et, ea = _collate_edges(samples, 31)
        batch.update(ccc_edge_index=ei, ccc_edge_type=et, ccc_edge_attr=ea,
                     subject_id=ids[lo:hi])
        yield batch


def run_forwards(out: Path, decision: dict, device: str, donor_chunk: int, resume: bool = False):
    from scripts.resdec_mhe.resilience_ops.run_fullstack_transport import (
        fold_age_stats,
        load_fold_module,
    )
    from src.analysis.replication.seaad_batch import (
        build_seaad_pathology_vector,
    )
    from src.analysis.whole_model.occlusion import deployed_residual_forward_chunked
    from src.utils.provenance import pick_max_r2_ckpt

    if donor_chunk < 1:
        raise ValueError("Encoder chunk size must be positive; the head roster is always762")
    ids = C.roster()
    graphs = C.read_json(out / "graphs/manifest.json")
    if graphs["requested_donor_ids"] != ids or not graphs["full_frozen_roster"]:
        raise ValueError("Full-framework inference requires all762 verified donor graph caches")
    pb, masks, _unavailable, _flat, cells, pb_path = C.query_inputs(out, decision, ids)
    if decision["choice"] == "source_verified":
        substrate = C.read_json(out / "substrate/manifest.json")
        if any(C.sha(cells / f"{d}.pt") != substrate["cell_inputs"][d] for d in ids):
            raise ValueError("A regenerated nucleus cache changed before the frozen forward")
    meta_source = C.metadata_csv(out, ids)
    with np.load(out / "targets/external_targets.npz", allow_pickle=True) as z:
        if [str(x) for x in z["val_subject_ids"]] != ids:
            raise ValueError("Corrected pathology proxy order changed")
        proxy = np.asarray(z["gpath_proxy"], dtype=float).copy()
    records = []
    for route in C.ROUTES:
        y = C.external_target(route, ids, out)
        for mode in C.MODES:
            prefix = out / "full" / route / mode
            prefix.mkdir(parents=True, exist_ok=True)
            fold_predictions, fold_sigmas = [], []
            for fold in C.FOLDS:
                base_path = out / "base" / route / f"tabpfn_outer_fold{fold}.npz"
                with np.load(base_path, allow_pickle=True) as z:
                    if [str(x) for x in z["val_subject_ids"]] != ids or not np.array_equal(z["y_true"], y):
                        raise ValueError("Target-specific base does not match the external target/roster")
                    base, sigma = [np.asarray(z[k], dtype=np.float64).copy() for k in ("y_tabpfn", "sigma_tabpfn")]
                weight, config = C.checkpoint(route, fold)
                ckpt_root = weight.parents[2]
                if pick_max_r2_ckpt(ckpt_root / f"fold{fold}/checkpoints") != weight:
                    raise ValueError("Checkpoint resolver differs from the frozen source checkpoint")
                train_ids, _labels, _cache = C.route_context(route, fold)
                age_mean, age_std = fold_age_stats(C.ROSMAP_METADATA, train_ids)
                meta = C.metadata_vectors(ids, meta_source, age_mean, age_std)
                pathology = build_seaad_pathology_vector(proxy, mode)
                path, rp = prefix / f"fold{fold}.npz", prefix / f"fold{fold}.json"
                identity = {"route": route, "pathology_mode": mode, "fold": fold,
                    "namespace_decision": decision, "weights_sha256": C.sha(weight),
                    "config_sha256": C.sha(config), "base_sha256": C.sha(base_path),
                    "targets_sha256": C.sha(out / "targets/external_targets.npz"),
                    "graphs_manifest_sha256": C.sha(out / "graphs/manifest.json"),
                    "pseudobulk_sha256": C.sha(pb_path), "donor_ids": ids,
                    "metadata_aliases_sha256": C.sha(meta_source),
                    "metadata_encoding": "Original load_metadata_vector: observed APOE allele presence + missingness, real sex, original 90+->90 age with ROSMAP fold-training scaling",
                    "head_context_n": 762, "encoder_chunk": donor_chunk, "device": device}
                if path.exists():
                    old = C.read_json(rp)
                    if not resume or old["identity"] != identity or C.sha(path) != old["npz_sha256"]:
                        raise FileExistsError("Existing forward differs or --resume was not selected")
                    with np.load(path) as z:
                        composite = np.asarray(z["composite"], dtype=np.float64)
                else:
                    module = load_fold_module(ckpt_root, fold, config,
                                             C.ROOT / "configs/default.yaml", device)
                    batches = chunk_batches(out, decision, ids, pb, masks, cells, pathology, meta, donor_chunk)
                    correction = np.asarray(deployed_residual_forward_chunked(module, batches,
                                               device=torch.device(device)), dtype=np.float64)
                    if correction.shape != (762,) or not np.isfinite(correction).all():
                        raise ValueError("Frozen full-cohort head returned invalid correction")
                    composite = base + correction
                    np.savez(path, val_subject_ids=np.asarray(ids, dtype=object), y_true=y,
                             base=base, correction=correction, composite=composite, sigma_base=sigma)
                    C.write_json(rp, {"identity": identity, "npz_sha256": C.sha(path),
                                      "metrics": metrics(composite, y),
                                      "CCC_keys_attached": True, "one_full762_head": True})
                    del module
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                fold_predictions.append(composite)
                fold_sigmas.append(sigma)
                print(f"full {route}/{mode}/fold{fold}: one762 head, realCCC", flush=True)
            all_pred = np.stack(fold_predictions)
            mean = all_pred.mean(axis=0)
            original_spread = np.sqrt(np.square(np.stack(fold_sigmas)).mean(axis=0) + all_pred.var(axis=0))
            ensemble = prefix / "ensemble.npz"
            # Match the original driver: aggregate in float64, serialize float32,
            # and score that saved point quantity rather than a different precision.
            saved_mean = mean.astype(np.float32)
            np.savez(ensemble, val_subject_ids=np.asarray(ids, dtype=object), y_true=y,
                     prediction=saved_mean, fold_composites=all_pred.astype(np.float32),
                     original_ensemble_spread=original_spread.astype(np.float32))
            records.append({"route": route, "pathology_mode": mode, "path": str(ensemble),
                            "sha256": C.sha(ensemble), "metrics": metrics(saved_mean, y),
                            "aggregation": "Five model predictions averaged per donor; same762 people",
                            "head_context_n": 762})
    C.write_json(out / "full/manifest.json", {"records": records,
        "namespace_decision": decision, "schedule": "2target routes x2pathology modes x5frozen fold models",
        "scope": "No encoder training, epoch selection, new uncertainty/null or attribution analysis"})
