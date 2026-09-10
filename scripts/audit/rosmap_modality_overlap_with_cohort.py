"""How many of the 516 modelling donors each ROSMAP modality actually covers.

WHY THIS EXISTS. The project's own record says the neuroimaging overlap is zero and that the same
recipe has never been run for the multi-region snRNA, chromatin and multiome objects, which are
therefore UNKNOWN rather than absent. An unknown overlap silently becomes a scoping boundary the
next reader stops questioning, and this replaces the guess with a number.

WHAT IT MEASURES. For each object it recovers the donor set WITHOUT loading a count matrix, maps it
to `projid` through `ROSMAP_clinical.csv`, and intersects with the 516 in `outputs/splits.json`.
Beside each overlap it prints the chance overlap the cohort sizes alone predict, because a small
intersection between two sub-studies of one cohort is only informative against that expectation:
zero out of a thousand directories is disjointness BY DESIGN where zero out of ten is nothing.

THE RECIPE IS VERIFIED BY A MODALITY WHOSE ANSWER IS ALREADY KNOWN. The targeted SRM panel has a
recorded overlap of 487 and reproduces exactly here, so a zero from an unmeasured object is a
property of that object rather than of this script's join. The bulk RNA-seq and TMT rows count
REGISTERED donors across every brain region, which is a wider quantity than the acquired matrices
reach: the DLPFC FPKM file resolves 438 and the 400-channel TMT matrix holds 188. Both numbers are
right about different things and the note beside each row says which.

RUN: .venv/bin/python -u scripts/audit/rosmap_modality_overlap_with_cohort.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CLINICAL = DS / "metadata/synapse_canonical/ROSMAP_clinical.csv"
BIOSPEC = DS / "metadata/synapse_canonical/ROSMAP_biospecimen_metadata.csv"
SPLITS = ROOT / "outputs/splits.json"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/rosmap_modality_overlap_with_cohort.json"

# The whole cohort a chance overlap is computed against. ROSMAP_clinical.csv is the widest donor
# list the project holds, and it is the frame both sub-studies were drawn from.


def cohort_projids() -> tuple[set[int], dict[str, int], int]:
    """The 516 modelling donors as projids, the individualID map, and the cohort frame size."""
    clin = pd.read_csv(CLINICAL, low_memory=False)
    clin["pid"] = pd.to_numeric(clin["projid"], errors="coerce")
    ind2pid = {str(k): int(v) for k, v in zip(clin["individualID"], clin["pid"]) if pd.notna(v)}
    splits = json.loads(SPLITS.read_text())

    def walk(o) -> set[str]:
        out: set[str] = set()
        if isinstance(o, dict):
            for v in o.values():
                out |= walk(v)
        elif isinstance(o, list):
            for v in o:
                out.add(v) if isinstance(v, str) else out.update(walk(v))
        return out

    ids = walk(splits)
    meta = pd.read_csv(META, low_memory=False)
    meta["pid"] = pd.to_numeric(meta["projid"], errors="coerce")
    c = {int(p) for p in meta.loc[meta["ROSMAP_IndividualID"].isin(ids), "pid"].dropna()}
    if len(c) != len(ids):
        raise RuntimeError(f"{len(ids)} donors in splits.json mapped to {len(c)} projids; a partial "
                           f"map would make every overlap below an undercount")
    return c, ind2pid, int(clin["pid"].nunique())


def h5ad_obs_column(path: Path, candidates: tuple[str, ...]) -> tuple[str, np.ndarray]:
    """One obs column from an h5ad, read through the header alone.

    Loading X for a 400 GB object to count donors would be absurd, and anndata's own reader pulls
    more than the column asked for, so this walks the HDF5 group directly and materialises the
    categories rather than the per-cell codes wherever the column is categorical.
    """
    import h5py

    with h5py.File(path, "r") as f:
        obs = f["obs"]
        name = next((c for c in candidates if c in obs), None)
        if name is None:
            raise KeyError(f"{path.name}: none of {candidates} in obs; obs has {list(obs)[:40]}")
        node = obs[name]
        if isinstance(node, h5py.Group) and "categories" in node:
            vals = node["categories"][:]
        else:
            vals = np.unique(node[:])
        return name, vals


def h5ad_donors_by_region(path: Path, donor_col: str) -> dict[str, list]:
    """Donor labels per brain region, from the per-cell codes rather than the categories.

    The union across regions is on record at 111 and it is not the number a design pays: a
    complete-case six-region analysis is n=43 for snRNA and n=11 for snATAC. What decides whether a
    SINGLE-region analysis is viable is the per-region donor count, and that is what this returns.
    """
    import h5py

    region_names = ("BrainRegion", "region", "Region")
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        rcol = next((c for c in region_names if c in obs), None)
        if rcol is None or donor_col not in obs:
            return {}

        def codes_and_cats(name):
            node = obs[name]
            if isinstance(node, h5py.Group) and "categories" in node:
                return node["codes"][:], node["categories"][:]
            return None, None

        rc, rcats = codes_and_cats(rcol)
        dc, dcats = codes_and_cats(donor_col)
        if rc is None or dc is None:
            return {}
        out: dict[str, list] = {}
        for i, rname in enumerate(rcats):
            sel = rc == i
            if not sel.any():
                continue
            key = rname.decode() if isinstance(rname, bytes) else str(rname)
            out[key] = [dcats[j] for j in np.unique(dc[sel])]
        return out


def as_projids(values, ind2pid: dict[str, int]) -> set[int]:
    """Donor labels of any of the three shapes ROSMAP uses, resolved to numeric projid."""
    out: set[int] = set()
    for v in values:
        s = v.decode() if isinstance(v, bytes) else str(v)
        s = s.strip()
        if s in ind2pid:
            out.add(ind2pid[s])
            continue
        if re.fullmatch(r"R\d+", s) or s.startswith("R"):
            continue                      # an R-number the clinical table does not carry
        try:
            out.add(int(float(s)))
        except ValueError:
            continue
    return out


def biospecimen_donors(assay: str | None, organ: str | None, ind2pid: dict[str, int]) -> set[int]:
    """Donors carrying an assay, from the canonical biospecimen table."""
    b = pd.read_csv(BIOSPEC, low_memory=False)
    sel = pd.Series(True, index=b.index)
    if assay is not None:
        sel &= b["assay"].astype(str).str.lower().eq(assay.lower())
    if organ is not None:
        sel &= b["organ"].astype(str).str.lower().eq(organ.lower())
    return as_projids(b.loc[sel, "individualID"].dropna().unique(), ind2pid)


def scan_dir_projids(root: Path, pattern: str) -> set[int]:
    """Numeric projids parsed out of directory names."""
    out: set[int] = set()
    if not root.exists():
        return out
    for d in root.iterdir():
        m = re.fullmatch(pattern, d.name)
        if m:
            out.add(int(m.group(1)))
    return out


def main() -> int:
    cohort, ind2pid, frame = cohort_projids()
    print(f"cohort {len(cohort)} donors; ROSMAP_clinical frame {frame} donors\n")

    rows: list[dict] = []

    def record(label: str, donors: set[int], note: str = "") -> None:
        ov = donors & cohort
        chance = len(donors) * len(cohort) / frame if frame else float("nan")
        rows.append({"modality": label, "donors_in_object": len(donors),
                     "overlap_with_516": len(ov), "chance_overlap": round(chance, 1),
                     "note": note})
        print(f"  {label:38s} donors {len(donors):5d}   overlap {len(ov):4d}   "
              f"chance {chance:6.1f}   {note}")

    print("POSITIVE CONTROLS, whose answers are already on record")
    record("DLPFC bulk RNA-seq", biospecimen_donors("rnaSeq", "brain", ind2pid),
           "all brain regions; the acquired DLPFC FPKM file reaches 438")
    record("brain proteomics, targeted SRM",
           biospecimen_donors("label free mass spectrometry", "brain", ind2pid), "expect 487")
    record("brain proteomics, TMT discovery",
           biospecimen_donors("TMT quantitation", "brain", ind2pid),
           "registered donors; the ACQUIRED 400-channel matrix holds 188 of them")

    print("\nRE-DERIVED, recorded as zero")
    record("resting-state fMRI, preprocessed",
           scan_dir_projids(DS / "neuroimaging_dataset877", r"\d{6}_\d{2}_(\d{8})"),
           "1048 sessions")

    print("\nMULTI-REGION AND CHROMATIN, whose UNION overlaps are on record and whose\n  PER-REGION counts are not; the per-region count is what decides viability, because a\n  complete-case six-region design is n=43 snRNA and n=11 snATAC")
    six = DS / ("snRNA_6region/snRNAseq_ROSMAP_6region/"
                "all_brain_regions_filt_preprocessed_scanpy_norm.final_noMB.cell_labels.tsv")
    if six.exists():
        lab = pd.read_csv(six, sep="\t", usecols=["projid", "region"])
        donors = {int(p) for p in lab["projid"].dropna().unique()}
        regions = sorted(lab["region"].dropna().unique())
        record("snRNA 6-region (Mathys 2023)", donors, f"regions {','.join(map(str, regions))}")
        per_region = {}
        for r in regions:
            d = {int(p) for p in lab.loc[lab["region"] == r, "projid"].dropna().unique()}
            per_region[str(r)] = {"donors": len(d), "overlap_with_516": len(d & cohort)}
        rows[-1]["per_region"] = per_region
        for r, v in per_region.items():
            print(f"      region {r:6s} donors {v['donors']:4d}  overlap {v['overlap_with_516']:4d}")

    for label, path, cands in (
        ("multiome snRNA (Liu 2025)",
         DS / "multiome_xiong2025/snRNA_Matrix.2263395_Cells_July7_2025.h5ad",
         ("projid", "ROSMAP_IndividualID", "individualID", "individual_id", "donor_id")),
        ("multiome snATAC (Liu 2025)",
         DS / "multiome_xiong2025/snATAC_cCRE_Matrix.1217165_Cells×1010153_cCREs_July7_2025.h5ad",
         ("projid", "ROSMAP_IndividualID", "individualID", "individual_id", "donor_id")),
        ("COMPASS harmonized RNA atlas",
         DS / "COMPASS/m19-v2-m23-v2--m23-m24-b22-djg24-multiome-fixed-annotated_compressed_"
              "restricted_metadata.h5ad",
         ("projid", "individual_id", "individualID")),
    ):
        if not path.exists():
            print(f"  {label:38s} OBJECT ABSENT at {path}")
            continue
        try:
            col, vals = h5ad_obs_column(path, cands)
            record(label, as_projids(vals, ind2pid), f"obs column '{col}'")
            per = h5ad_donors_by_region(path, col)
            if per:
                rows[-1]["per_region"] = {
                    r: {"donors": len(as_projids(d, ind2pid)),
                        "overlap_with_516": len(as_projids(d, ind2pid) & cohort)}
                    for r, d in per.items()}
                for r, v in rows[-1]["per_region"].items():
                    print(f"      region {r:6s} donors {v['donors']:4d}  "
                          f"overlap {v['overlap_with_516']:4d}")
        except Exception as exc:                                    # noqa: BLE001
            print(f"  {label:38s} UNREADABLE: {type(exc).__name__}: {exc}")
            rows.append({"modality": label, "error": f"{type(exc).__name__}: {exc}"})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "cohort_size": len(cohort), "clinical_frame": frame, "rows": rows,
        "how_to_read": ("chance_overlap is what two independent draws from the clinical frame would "
                        "give; an overlap far below it is disjointness by design and an overlap near "
                        "it is an unselected sub-study"),
    }, indent=2) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
