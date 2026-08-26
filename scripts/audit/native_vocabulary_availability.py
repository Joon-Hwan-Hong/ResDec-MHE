"""What fraction of each cell type could a ROSMAP-NATIVE relabel actually cover?

WHY THIS EXISTS. The open vocabulary decision was framed as a choice between ROSMAP's two native
vocabularies. That framing assumes both attach to the modelling cohort's cells. This measures whether
they do, per cell type, because the answer decides whether the choice is a choice.

TWO SEPARATE QUESTIONS, and they have different answers.

1. The DLPFC component's `class`/`subset`/`state`. Its cells ARE the cohort's cells, so coverage is
   just the DLPFC share per cell type. That share is wildly uneven and it is WORST where the headline
   lives.

2. The multiregion component's 76-level `cell_type_high_resolution`, found in a sidecar TSV. Its
   barcodes do not join the merged object AT ALL, so it cannot relabel those cells; it is a different
   assay run on an overlapping donor set. Joining it would require another label TRANSFER, which is
   the operation the decision exists to question.

The DLPFC count is validated against a stored figure computed by a different producer: Splatter's
912 of 18,627 must reproduce `residual_celltype_characterisation.json`'s `join_coverage`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import collections

import h5py
import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SPLITS = ROOT / "outputs/splits.json"
MERGED = ROOT / "data/snRNAseq/adata_ROSMAP_merged.h5ad"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
TSV = Path("/host/milan/tank/Joon/__datasets/ROSMAP/snRNA_6region/snRNAseq_ROSMAP_6region"
           "/all_brain_regions_filt_preprocessed_scanpy_norm.final_noMB.cell_labels.tsv")
CHARACTERISATION = ROOT / "outputs/canonical/interpretability/residual_celltype_characterisation.json"
OUT = ROOT / "outputs/canonical/interpretability/native_vocabulary_availability.json"


def categorical(obs, name):
    g = obs[name]
    return [c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]], g["codes"][:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--barcode-sample", type=int, default=20000,
                    help="cells sampled from the multiregion component to test the TSV join "
                         "(a full join needs no more: a real join matches nearly all of a sample, "
                         "and coincidental 16-mer collisions across libraries match a few percent)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the DLPFC count disagrees with the stored characterisation")
    args = ap.parse_args()

    with h5py.File(MERGED, "r") as f:
        obs = f["obs"]
        index = obs[obs.attrs["_index"]]
        dcats, dcodes = categorical(obs, "dataset")
        scats, scodes = categorical(obs, "supercluster_name")
        icats, icodes = categorical(obs, "ROSMAP_IndividualID")
        is_dlpfc = dcodes == dcats.index("DLPFC")
        mr = np.flatnonzero(dcodes == dcats.index("multiregion"))
        per_type = {}
        for lvl, name in enumerate(scats):
            m = scodes == lvl
            total = int(m.sum())
            if total == 0:
                continue
            in_dlpfc = int((m & is_dlpfc).sum())
            per_type[name] = {"cells": total, "in_dlpfc": in_dlpfc,
                              "native_annotatable": in_dlpfc / total}
        donors = {n: sorted({icats[c] for c in np.unique(icodes[dcodes == i])})
                  for i, n in enumerate(dcats)}
        # THE COST OF A NATIVE REBUILD IS A DONOR COST, NOT A CELL COST. The model is fitted per
        # donor, so the cell-level 4.9% coverage does NOT describe what the analysis loses. Quoting
        # it as though it did overstated the price by an order of magnitude.
        def ids_in(o, acc):
            if isinstance(o, dict):
                for v in o.values():
                    ids_in(v, acc)
            elif isinstance(o, list):
                for v in o:
                    ids_in(v, acc) if not isinstance(v, str) else acc.add(v)
            return acc
        cohort = ids_in(json.loads(SPLITS.read_text()), set())
        dl_donors = set(donors["DLPFC"])
        mr_donors = set(donors["multiregion"])
        code_of = {n: i for i, n in enumerate(icats)}
        cohort_dl = sorted(cohort & dl_donors)
        donor_level = {
            "cohort_donors": len(cohort),
            "cohort_in_dlpfc_component": len(cohort & dl_donors),
            "cohort_multiregion_only": len(cohort & mr_donors - dl_donors),
            "cohort_in_neither": len(cohort - dl_donors - mr_donors),
            "donors_lost_by_a_native_rebuild": len(cohort) - len(cohort & dl_donors),
            "reading": ("The cell-level coverage and the donor-level cost are DIFFERENT NUMBERS and "
                        "the analysis is per donor. Restricting to the DLPFC component keeps the "
                        "present roster intact and the per-donor medians nearly unchanged."),
        }
        medians = {}
        is_dl_arr = is_dlpfc
        for lvl, name in enumerate(scats):
            m = scodes == lvl
            if not m.any():
                continue
            c_all = collections.Counter(icodes[m].tolist())
            c_dl = collections.Counter(icodes[m & is_dl_arr].tolist())
            med_all = float(np.median([c_all.get(code_of[d], 0) for d in sorted(cohort)]))
            med_dl = float(np.median([c_dl.get(code_of[d], 0) for d in cohort_dl])) if cohort_dl else 0.0
            medians[name] = {
                "median_per_donor_full": med_all,
                "median_per_donor_dlpfc_only": med_dl,
                "present_full": med_all >= 1.0,
                "present_dlpfc_only": med_dl >= 1.0,
                "cohort_donors_with_zero_in_dlpfc":
                    sum(1 for d in cohort_dl if c_dl.get(code_of[d], 0) == 0),
            }
        donor_level["present_roster_full"] = sum(1 for v in medians.values() if v["present_full"])
        donor_level["present_roster_dlpfc_only"] = sum(
            1 for v in medians.values() if v["present_full"] and v["present_dlpfc_only"])

        rng = np.random.default_rng(0)
        take = np.sort(rng.choice(mr, size=min(args.barcode_sample, mr.size), replace=False))
        sample_full = {index[int(i)].decode() for i in take}

    bare = {b.split("#")[-1].split("_")[-1] for b in sample_full}
    tsv_bare, tsv_projid = set(), set()
    with open(TSV) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        bi, pi = header.index("barcode"), header.index("projid")
        n_rows = 0
        for line in fh:
            cells = line.rstrip("\n").split("\t")
            n_rows += 1
            tsv_bare.add(cells[bi].split("_")[-1])
            tsv_projid.add(cells[pi].strip())

    p2r = {}
    with open(META) as fh:
        for row in csv.DictReader(fh):
            if row.get("projid") and row.get("ROSMAP_IndividualID"):
                p2r[row["projid"].strip()] = row["ROSMAP_IndividualID"].strip()
    tsv_donors = {p2r[p] for p in tsv_projid if p in p2r}

    payload = {
        "per_cell_type": per_type,
        "component_cells": {n: int((dcodes == i).sum()) for i, n in enumerate(dcats)},
        "component_donors": {n: len(v) for n, v in donors.items()},
        "multiregion_tsv_join": {
            "tsv_rows": n_rows,
            "tsv_donors": len(tsv_projid),
            "tsv_donors_resolved_to_individual_id": len(tsv_donors),
            "tsv_donors_in_merged_multiregion": len(tsv_donors & set(donors["multiregion"])),
            "sampled_multiregion_cells": len(sample_full),
            "full_barcode_matches": len(sample_full & tsv_bare),
            "bare_barcode_matches": len(bare & tsv_bare),
            "reading": ("Same PEOPLE, different CELLS. Every TSV donor is in the multiregion "
                        "component, and no barcode joins: the bare-barcode rate is the collision "
                        "floor for independent 10x libraries, not a join. So this vocabulary cannot "
                        "relabel the cohort's cells without a second label TRANSFER."),
        },
        "estimand": ("Per ABC supercluster, the share of the merged object's cells that sit in the "
                     "DLPFC component and therefore could carry ROSMAP's native class/subset/state. "
                     "This is an UPPER BOUND on native relabelling coverage, not a measured join."),
    }

    payload["donor_level"] = donor_level
    payload["per_donor_medians"] = medians
    stored = json.loads(CHARACTERISATION.read_text())["readings"]["Splatter"]
    got = per_type["Splatter"]["native_annotatable"]
    payload["cross_check"] = {
        "splatter_join_coverage_stored": stored["join_coverage"],
        "splatter_native_annotatable_here": got,
        "agree_to_6dp": round(stored["join_coverage"], 6) == round(got, 6),
        "why": ("A different producer computed the stored figure by actually joining the DLPFC "
                "annotation. If the component share reproduces it, `in DLPFC` is the right proxy "
                "for `annotatable`."),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    d = payload["donor_level"]
    print(f"DONOR-LEVEL COST of a native (DLPFC) rebuild: "
          f"{d['donors_lost_by_a_native_rebuild']} of {d['cohort_donors']} donors; "
          f"present roster {d['present_roster_full']} -> {d['present_roster_dlpfc_only']}")
    sp = payload["per_donor_medians"]["Splatter"]
    print(f"  Splatter median cells/donor: {sp['median_per_donor_full']:.0f} full -> "
          f"{sp['median_per_donor_dlpfc_only']:.0f} DLPFC-only "
          f"({sp['cohort_donors_with_zero_in_dlpfc']} cohort donors at zero)\n")
    for name, v in sorted(per_type.items(), key=lambda kv: kv[1]["native_annotatable"]):
        flag = "  <-- carries H2" if name == "Splatter" else ""
        print(f"{name:38s} {v['cells']:>9,} {v['in_dlpfc']:>9,} "
              f"{v['native_annotatable']:>8.1%}{flag}")
    print(f"\ncross-check vs stored join_coverage: {payload['cross_check']['agree_to_6dp']}")
    print(f"wrote {OUT}")
    if args.strict and not payload["cross_check"]["agree_to_6dp"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
