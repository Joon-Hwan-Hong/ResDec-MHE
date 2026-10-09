"""Explicit staged PsychAD repair: prerequisites/targets/inputs/base/forward.

Writing this script does not execute any scientific stage. The root launches the
reviewed schedule. All original canonical substrates, models and results remain
immutable; every new artifact is under a separate .scratchpad output root.
"""
from __future__ import annotations

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.resilience_ops import (
    psychad_repair_20261007_common as C,
)


def prerequisites(out, decision, decision_path):
    """Source/config/roster validation only; no model or outcome fit is executed."""
    import h5py

    from scripts.resdec_mhe.resilience_ops.build_psychad_pseudobulk import _decode
    from scripts.resdec_mhe.tabpfn._helpers import top_k_filename
    from src.data.constants import CELL_TYPE_ORDER, CELLCHATDB_PATH
    from src.data.feature_loaders import flat_cache_path

    ids = C.roster()
    lineage = C.read_json(C.SOURCE_CONTRACT / "all_canonical_graph_lineage.json")
    if lineage["n"] != 516 or lineage["all_exact"] is not True:
        raise ValueError("Full training communication lineage must be resolved")
    if version("liana") != "1.7.1":
        raise RuntimeError("Frozen LIANA version1.7.1 is required; no version substitution")
    with h5py.File(C.H5AD, "r") as source:
        var_names = _decode(source["var/gene_id"][:])
        _panel, _columns, _present, _missing, coverage = C.panel_mapping(var_names, decision)
        counts_shape = [int(x) for x in source["layers/counts"].attrs["shape"]]
    if len(CELL_TYPE_ORDER) != 31:
        raise ValueError("Frozen31 population schema changed")
    frame = C.metadata(ids)
    aliases = C.metadata_aliases(ids, frame)
    eligibility_path = C.SOURCE_CONTRACT / "apoe_global_eligibility_readback.json"
    eligibility = C.read_json(eligibility_path)
    global_roster = eligibility["global_eligibility"]
    if (eligibility["metadata_sha256"] != C.sha(C.METADATA)
            or global_roster["eligible_after_global_literal_parse"] != 762
            or not global_roster["same762_set"] or not global_roster["same_order"]
            or global_roster["additional_eligible_ids"] or global_roster["excluded_cached_ids"]):
        raise ValueError("Independent global literal-stage eligibility proof differs from frozen roster")
    stage_counts = frame["Braak"].value_counts().to_dict()
    if stage_counts.get("Stage IV") != 68 or stage_counts.get("Stage VI") != 290:
        raise ValueError("Literal Braak source counts changed")
    weights = []
    contexts = []
    for route in C.ROUTES:
        for fold in C.FOLDS:
            path, config = C.checkpoint(route, fold)
            ctx_ids, _target, cache = C.route_context(route, fold)
            weights.append({"route": route, "fold": fold, "path": str(path),
                            "sha256": C.sha(path), "config": str(config), "config_sha256": C.sha(config)})
            contexts.append({"route": route, "fold": fold, "IDs": ctx_ids,
                             "cache": str(cache), "cache_sha256": C.sha(cache)})
    sources = [C.PANEL, C.CROSSWALK, C.TRANSPORT, C.OLD_TARGET, C.METADATA,
               C.ROSMAP_METADATA, CELLCHATDB_PATH,
               C.ROOT / "scripts/data/run_liana.py", C.ROOT / "src/data/liana_processing.py",
               C.ROOT / "scripts/resdec_mhe/tabpfn/_helpers.py",
               C.ROOT / "scripts/resdec_mhe/tabpfn/compute_oof.py",
               C.ROOT / "scripts/resdec_mhe/cogn_residual/build_rf_cache_cogn_residual.py",
               C.ROOT / "scripts/resdec_mhe/cogn_residual/build_stacked_cache_cogn_residual.py",
               C.ROOT / "scripts/resdec_mhe/resilience_ops/build_seaad_pseudobulk.py",
               C.ROOT / "scripts/resdec_mhe/resilience_ops/build_psychad_pseudobulk.py",
               C.ROOT / "scripts/resdec_mhe/resilience_ops/build_psychad_cell_tensors.py",
               C.ROOT / "scripts/resdec_mhe/resilience_ops/run_fullstack_transport.py",
               C.ROOT / "scripts/resdec_mhe/resilience_ops/run_psychad_fullstack.py",
               C.ROOT / "src/analysis/replication/base_transport.py",
               C.ROOT / "src/baselines/rf_defaults.py",
               C.ROOT / "src/data/tabpfn_input.py",
               C.ROOT / "src/data/feature_loaders.py",
               C.ROOT / "src/analysis/replication/seaad_batch.py",
               C.ROOT / "src/analysis/replication/seaad_model_inputs.py",
               C.ROOT / "src/analysis/replication/seaad_cell_tensors.py",
               C.ROOT / "src/data/collate.py", C.ROOT / "src/analysis/whole_model/occlusion.py",
               C.ROOT / "configs/default.yaml", decision_path,
               C.SOURCE_CONTRACT / "namespace_readback.json",
               C.SOURCE_CONTRACT / "fold_cache_readback.json",
               C.SOURCE_CONTRACT / "checkpoint_pin_readback.json",
               C.SOURCE_CONTRACT / "all_canonical_graph_lineage.json",
               eligibility_path,
               C.ANNOTATION / "output.csv", C.ANNOTATION / "cell_to_donor.csv"]
    if decision["choice"] == "source_verified":
        mapping = Path(decision["recovery_map_path"])
        sources.append(mapping if mapping.is_absolute() else ROOT / mapping)
    sources += C.graph_reference_files()
    sources += [Path(w["config"]) for w in weights]
    sources += [Path(w["path"]) for w in weights]
    sources += [Path(c["cache"]) for c in contexts]
    sources += [top_k_filename(C.ROOT / "data/canonical", 2000, f, "A") for f in C.FOLDS]
    sources += list(Path(__file__).parent.glob("psychad_repair_20261007*.py"))
    training_ids = sorted({s for context in contexts for s in context["IDs"]})
    large_sources = [C.H5AD, C.ROOT / "data/precomputed"]
    feature_cache = flat_cache_path(C.ROOT / "data/precomputed")
    if feature_cache.exists():
        large_sources.append(feature_cache)
    large_sources += [C.ROOT / "data/precomputed" / f"{s}.pt" for s in training_ids]
    record = {"namespace_decision": decision, "donor_ids": ids, "coverage": coverage,
        "counts_source": C.source_identity(C.H5AD), "counts_shape": counts_shape,
        "source_sha256": {str(p): C.sha(p) for p in sources},
        "large_input_stat_identity": {str(p): C.source_identity(p) for p in large_sources},
        "training_graph_lineage_sha256": C.sha(C.SOURCE_CONTRACT / "all_canonical_graph_lineage.json"),
        "checkpoints": weights, "contexts": contexts, "literal_braak_counts": stage_counts,
        "metadata": {"APOE_observed": int(aliases["apoe_genotype"].notna().sum()),
                     "APOE_missing": int(aliases["apoe_genotype"].isna().sum()),
                     "APOE_genotype_counts": {str(int(k)): int(v) for k, v in aliases["apoe_genotype"].value_counts().items()},
                     "constructor": "Original load_metadata_vector, allele-presence bits; observed sex and original censored age coding/fold scaling",
                     "legacy_omission_corrected": "SEA helper had treated all PsychAD APOE as missing"},
        "target_fix": "Correct358 legacy prefix misparses using exact stage literals; intended originalOLS(Braak,CERAD) and staging proxy",
        "schedule": "One762-subset substrate+CCC pass;10target-matched bases;20frozen forwards (2targets x2pathology modes x5models)",
        "head_context": "One full762 donor head; independent encoder chunks only",
        "scientific_execution": False}
    C.write_json(out / "prerequisites.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["prerequisites", "targets", "inputs", "graphs", "base", "forward", "all"])
    parser.add_argument("--out-root", type=Path, default=C.WORK / "run_source_verified")
    parser.add_argument("--namespace-decision", type=Path,
                        default=C.SOURCE_CONTRACT / "namespace_decision.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoder-chunk", type=int, default=40)
    parser.add_argument("--liana-jobs", type=int, default=1)
    parser.add_argument("--graph-donors", nargs="+", default=None,
                        help="Explicit complete donor graph builds for a priced pilot; no reduced method/genes/cells")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse only source-identical successful staged artifacts; never old canonical results")
    args = parser.parse_args()
    if args.liana_jobs < 1:
        raise ValueError("LIANA worker count must be positive")
    if args.graph_donors is not None and args.stage != "graphs":
        raise ValueError("A graph pilot must use --stage graphs; full-substrate/all schedule remains762")
    out = C.staged_root(args.out_root)
    decision = C.namespace_decision(args.namespace_decision)
    before = prerequisites(out, decision, args.namespace_decision)
    if args.stage == "prerequisites":
        print(f"Prerequisites written to {out}; no scientific stage executed", flush=True)
        return
    from scripts.resdec_mhe.resilience_ops.psychad_repair_20261007_inputs import (
        build_inputs,
        build_targets,
    )
    from scripts.resdec_mhe.resilience_ops.psychad_repair_20261007_models import (
        build_bases,
        run_forwards,
    )
    if args.stage in ("targets", "all"):
        build_targets(out, decision, args.resume)
    if args.stage in ("inputs", "all"):
        build_inputs(out, decision, substrate=decision["choice"] == "source_verified", graphs=True,
                     n_jobs=args.liana_jobs, resume=args.resume)
    if args.stage == "graphs":
        build_inputs(out, decision, substrate=False, graphs=True, graph_donors=args.graph_donors,
                     n_jobs=args.liana_jobs, resume=args.resume)
    if args.stage in ("base", "all"):
        build_bases(out, decision, args.device, args.resume)
    if args.stage in ("forward", "all"):
        run_forwards(out, decision, args.device, args.encoder_chunk, args.resume)
    if any(C.sha(p) != h for p, h in before["source_sha256"].items()):
        raise ValueError("An implementation/reference/source changed during the scheduled stage")
    if any(C.source_identity(Path(p)) != identity for p, identity in before["large_input_stat_identity"].items()):
        raise ValueError("A large source input changed during the scheduled stage")
    print(f"Completed explicit {args.stage} stage under {out}", flush=True)


if __name__ == "__main__":
    main()
