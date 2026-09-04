"""Measure the ROSMAP genotype modality's donor overlap with the 516-subject model cohort.

The last unmeasured modality in the EXP-141 sweep. The sample lists come from the PLINK `.fam`
files (column 2 is the IID, plain text), which is enough for a donor count and needs no index.
`bcftools` 1.22, `tabix` (htslib 1.22) and PLINK v2.0.0-a.7.1 are all installed under
`__external_programs/`, so a VCF-header or dosage read is available to any script that needs the
variants themselves. Three genotype products are on disk:

  array_raw_plink_grch37      ROSMAP_arrayGenotype.{bed,bim,fam}
  array_imputed_affy_grch37   AMP-AD_..._AffymetrixGenechip6_Imputed.fam (+ per-chr dosage.gz)
  wgs_ampad_joint_b37         per-chromosome joint-called VCFs, no .fam

The `.fam` IIDs are ROSMAP *specimenIDs*, not individualIDs, so the join runs
specimenID -> individualID through ROSMAP_biospecimen_metadata.csv, then individualID against
the model cohort's own subject_ids (which are individualIDs, verified from the residual-target
cache). The WGS arm is counted from the biospecimen/assay metadata instead, and that count is
reported as an ANNOTATION-derived upper bound, distinct from the .fam-derived measurements.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
GENO = Path("/host/milan/tank/Joon/__datasets/ROSMAP/genotype")
CACHE = Path(
    "/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual/copath_all/cache"
)
OUT = Path(__file__).resolve().parent / "genotype_overlap.json"

FAMS = {
    "array_raw_plink_grch37": GENO / "array_raw_plink_grch37" / "ROSMAP_arrayGenotype.fam",
    "array_imputed_affy_grch37": GENO
    / "array_imputed_affy_grch37"
    / "AMP-AD_ROSMAP_Rush-Broad_AffymetrixGenechip6_Imputed.fam",
}


def read_fam_iids(path: Path) -> list[str]:
    """Column 2 of a PLINK .fam is the within-family sample ID."""
    fam = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    return fam[1].tolist()


def main() -> None:
    cohort = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    subjects = set(str(s) for s in cohort["subject_ids"])

    bio = pd.read_csv(META / "ROSMAP_biospecimen_metadata.csv", low_memory=False)
    # specimenID is not unique across assays, so build the map per assay.
    spec_to_ind: dict[str, str] = {}
    for _, row in bio.iterrows():
        sid = str(row["specimenID"])
        if sid not in spec_to_ind:
            spec_to_ind[sid] = str(row["individualID"])

    report: dict[str, object] = {
        "n_cohort": len(subjects),
        "cohort_id_space": "individualID (verified from residual_target_fold0.npz subject_ids)",
        "products": {},
    }

    for name, fam_path in FAMS.items():
        iids = read_fam_iids(fam_path)
        uniq = sorted(set(iids))
        mapped = {i: spec_to_ind[i] for i in uniq if i in spec_to_ind}
        inds = set(mapped.values())
        overlap = subjects & inds
        report["products"][name] = {
            "fam": str(fam_path),
            "n_fam_rows": len(iids),
            "n_unique_iid": len(uniq),
            "n_iid_mapped_to_individualID": len(mapped),
            "n_unmapped_iid": len(uniq) - len(mapped),
            "n_distinct_individualID": len(inds),
            "overlap_with_cohort": len(overlap),
            "overlap_fraction": round(len(overlap) / len(subjects), 4),
            "example_unmapped": [i for i in uniq if i not in spec_to_ind][:5],
        }

    # WGS: no .fam on disk. Count from the assay metadata (annotation-derived, upper bound).
    wgs = pd.read_csv(META / "ROSMAP_assay_wholeGenomeSeq_metadata.csv", low_memory=False)
    wgs_specs = set(str(s) for s in wgs["specimenID"].dropna())
    wgs_inds = {spec_to_ind[s] for s in wgs_specs if s in spec_to_ind}
    # WGS specimenIDs are themselves R-prefixed; count the direct-match case too.
    wgs_direct = wgs_specs & subjects
    report["products"]["wgs_ampad_joint_b37"] = {
        "source": "ROSMAP_assay_wholeGenomeSeq_metadata.csv (annotation, NOT a VCF sample list)",
        "n_specimen": len(wgs_specs),
        "n_distinct_individualID_via_biospecimen": len(wgs_inds),
        "overlap_via_biospecimen": len(wgs_inds & subjects),
        "overlap_specimenID_matches_individualID_directly": len(wgs_direct),
        "caveat": (
            "annotation-derived: a specimen listed in the assay table is not proof that its "
            "sample column is present in the joint-called VCFs on disk"
        ),
    }

    # snpArray assay table, for the same annotation-vs-artifact comparison.
    snp = pd.read_csv(META / "ROSMAP_assay_snpArray_metadata.csv", low_memory=False)
    snp_specs = set(str(s) for s in snp["specimenID"].dropna())
    snp_inds = {spec_to_ind[s] for s in snp_specs if s in spec_to_ind}
    report["snpArray_assay_table"] = {
        "n_specimen": len(snp_specs),
        "n_distinct_individualID": len(snp_inds),
        "overlap_with_cohort": len(snp_inds & subjects),
    }

    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
