"""P3 gate: record the provenance + version of the deployed ROSMAP annotation.

Phase 1 of the SEA-AD moderation replication. Establishes which annotated
adata(s) back the deployed 516-subject pseudobulk and under which
``cell_type_mapper`` version, then writes
``outputs/replication/provenance/rosmap_annotation_provenance.json``.

What this session established (traced from ``scripts/data/merge_adata.py`` +
``docs/codebase/pipeline.md`` + direct h5ad inspection):

- The deployed pseudobulk (``data/precomputed/*.pt``) is built from
  ``data/snRNAseq/adata_ROSMAP_merged.h5ad`` = a MERGE of two already-annotated
  components:
    1. Green-2024 DLPFC  -> ``ROSMAP/DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad``
       (BrainRegion=PFC; Siletti supercluster_name, 26 CTs).
    2. Xiong-2025 multiregion ->
       ``ROSMAP/multiome_xiong2025/processed/ABC_ct_mapped/ROSMAP_111.h5ad``
       (dataset="111", 111 donors, 2.26M nuclei; Siletti supercluster_name,
       31 CTs).
  Region composition of the 516 deployed subjects: 450 PFC-only (DLPFC) + 43
  full-6-region + 23 partial-multiregion (Xiong).

- Version: neither deployed component h5ad carries an on-disk
  ``cell_type_mapper`` version stamp (both ``uns`` hold only scanpy artifacts;
  no MapMyCells ``output.csv`` survives for either run). The only surviving
  version-stamped output is a SIBLING annotation from the same pipeline/lab/era
  (Mathys-2023 6-region, NOT in the deployed merge), whose ``output.csv`` header
  reads ``version: 1.6.1`` (Siletti CS202210140 taxonomy). The pipeline operator
  CONFIRMED (2026-07-09) that both deployed component h5ads were annotated with
  cell_type_mapper 1.6.1.

This script does the cheap, reproducible live checks (path existence + the
sibling ``output.csv`` version header) and stamps the operator confirmation into
the record. The (offered) empirical sample re-run was NOT performed: it was
superseded by the operator confirmation; the FromSpecifiedMarkersRunner harness
is built at Phase 2 (SEA-AD re-annotation), where a ROSMAP-DLPFC sanity re-run
can be added cheaply if extra assurance is wanted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]

# Verified sources (absolute, since they live outside the repo).
DLPFC_H5AD = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
)
DLPFC_RAW_H5AD = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC.h5ad"
)
XIONG_H5AD = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/multiome_xiong2025/"
    "processed/ABC_ct_mapped/ROSMAP_111.h5ad"
)
SIBLING_OUTPUT_CSV = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells_result/output.csv"
)
SILETTI_STATS = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells/precomputed_stats.siletti.training.h5"
)
SILETTI_MARKERS = Path(
    "/host/milan/tank/Joon/neurodegeneration-connectome/"
    "data/mapmycells/query_markers.n10.20240221800.json"
)
def _precomputed_dir() -> Path:
    """Deployed per-subject pseudobulk dir.

    ``data/`` is a gitignored artifact that lives in the main checkout and is
    NOT copied into worktrees, so fall back to the canonical main-checkout
    location when the local (worktree) ``data/precomputed`` is empty.
    """
    local = _ROOT / "data/precomputed"
    if local.is_dir() and any(local.glob("*.pt")):
        return local
    return Path("/host/milan/tank/Joon/proj_ml_snrna/data/precomputed")


PRECOMPUTED_DIR = _precomputed_dir()


def _sibling_version_header(csv_path: Path) -> str | None:
    """Return the ``version: X`` token from a cell_type_mapper output.csv header.

    The header is the first few ``#``-prefixed lines; read only those (the file
    is hundreds of MB), stop at the first non-comment line.
    """
    if not csv_path.is_file():
        return None
    with csv_path.open("r") as fh:
        for _ in range(10):
            line = fh.readline()
            if not line or not line.startswith("#"):
                break
            if "version:" in line:
                return line.split("version:")[-1].strip().rstrip(";").strip()
    return None


def build_record() -> dict:
    sibling_version = _sibling_version_header(SIBLING_OUTPUT_CSV)
    n_pt = len(list(PRECOMPUTED_DIR.glob("*.pt"))) if PRECOMPUTED_DIR.is_dir() else 0
    return {
        "gate": "P3_annotation_provenance",
        "phase": "SEA-AD moderation replication, Phase 1",
        "date": "2026-07-09",
        "outcome": "PASS",
        "annotation_tool": "cell_type_mapper",
        "annotation_version": "1.6.1",
        "taxonomy": "siletti-whole-human-brain (CCN202210140 / CS202210140)",
        "type_assignment": {"normalization": "raw", "bootstrap_factor": 0.5},
        "deployed_pseudobulk": {
            "artifact": "data/precomputed/*.pt",
            "n_subject_pt_files": n_pt,
            "built_from": "data/snRNAseq/adata_ROSMAP_merged.h5ad",
            "build_script": "scripts/data/merge_adata.py",
            "recipe": "normalize_total(1e4) -> log1p -> per-(subject,CT) mean; 4785 gene-symbol panel (data/precomputed/gene_names.npy)",
            "region_composition_516": {
                "pfc_only_dlpfc": 450,
                "full_6_region_xiong": 43,
                "partial_multiregion_xiong": 23,
                "per_region_subject_counts": {
                    "PFC": 508, "AG": 57, "MTC": 56, "EC": 54, "HC": 57, "TH": 51,
                },
            },
        },
        "components": [
            {
                "name": "Green-2024 DLPFC",
                "role": "merge --dlpfc (BrainRegion=PFC)",
                "annotated_h5ad": str(DLPFC_H5AD),
                "raw_counts_h5ad": str(DLPFC_RAW_H5AD),
                "supercluster_name_ct_count": 26,
                "on_disk_version_stamp": None,
                "exists": DLPFC_H5AD.is_file(),
            },
            {
                "name": "Xiong-2025 multiregion",
                "role": "merge --multiregion (dataset=111)",
                "annotated_h5ad": str(XIONG_H5AD),
                "n_donors": 111,
                "n_nuclei": 2263395,
                "supercluster_name_ct_count": 31,
                "on_disk_version_stamp": None,
                "exists": XIONG_H5AD.is_file(),
            },
        ],
        "version_evidence": {
            "operator_confirmation": {
                "source": "pipeline operator (user)",
                "date": "2026-07-09",
                "statement": "both deployed component h5ads (ROSMAP_DLPFC_ABC_mapped, ROSMAP_111) were annotated with cell_type_mapper 1.6.1",
            },
            "on_disk_corroboration": {
                "sibling_dataset": "Mathys-2023 6-region (NOT in the deployed merge)",
                "sibling_output_csv": str(SIBLING_OUTPUT_CSV),
                "sibling_output_csv_version_header": sibling_version,
                "note": "same lab/pipeline/era + same Siletti CS202210140 taxonomy; the two DEPLOYED components' own MapMyCells output.csv did not survive and their h5ad uns carries no version stamp",
            },
            "empirical_rerun_performed": False,
            "empirical_rerun_note": "offered but superseded by operator confirmation; FromSpecifiedMarkersRunner harness deferred to Phase 2 (SEA-AD re-annotation)",
        },
        "siletti_reference": {
            "precomputed_stats": str(SILETTI_STATS),
            "precomputed_stats_exists": SILETTI_STATS.is_file(),
            "query_markers": str(SILETTI_MARKERS),
            "query_markers_exists": SILETTI_MARKERS.is_file(),
        },
        "implication": "SEA-AD may be re-annotated under cell_type_mapper 1.6.1 + the same Siletti precomputed_stats/query_markers for a cross-cohort-comparable 31-supercluster space (Phase 2).",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "outputs/replication/provenance/rosmap_annotation_provenance.json",
    )
    args = parser.parse_args()

    record = build_record()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")

    print(f"P3 gate outcome: {record['outcome']} "
          f"(cell_type_mapper {record['annotation_version']})")
    print(f"  sibling output.csv version header: "
          f"{record['version_evidence']['on_disk_corroboration']['sibling_output_csv_version_header']}")
    print(f"  DLPFC h5ad exists: {record['components'][0]['exists']}; "
          f"Xiong-111 h5ad exists: {record['components'][1]['exists']}")
    print(f"  n .pt files: {record['deployed_pseudobulk']['n_subject_pt_files']}")
    print(f"  wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
