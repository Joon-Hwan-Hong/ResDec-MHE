"""Prepare the inputs for a partition comparison on the prefrontal component.

THE QUESTION. The deployed results sit on the Allen supercluster partition, and ROSMAP's own
annotation isolates the leading population better. Whether the ablation ordering survives the
partition is the thing the Introduction's granularity claim needs and nothing on disk answers.

WHY THE PREFRONTAL COMPONENT AND NOT THE COHORT. No native vocabulary covers both components above
seven classes. `rosmap_dlpfc_state_95` is ROSMAP's 95 `state` labels for the prefrontal component
stitched to ONE bin holding every multiregion cell, and the multiregion rosters are its mirror
image. Run on all 516 donors it would move the partition and the cohort composition together. On
the donors whose only tissue is prefrontal cortex, `state` is a real 95-way annotation and the
partition is the only thing that differs from the Allen arm.

WHAT THE ARMS SHARE. The frozen fold assignment, restricted rather than redrawn, so no donor moves
folds. The gene panel. And the absence of a communication graph, because the LIANA cache is keyed
on Allen labels and a native rebuild would make the arms differ in two variables at once.

Writes the label vector, the roster and the restricted splits. Runs no model.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREPROC = ROOT / "data/snRNAseq/adata_ROSMAP_preprocessed.h5ad"
DLPFC = Path("/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad")
SPLITS = ROOT / "outputs/splits.json"
OUT = ROOT / "data/precomputed_native"
UNMAPPED = "UNMAPPED"


def decode(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])


def cat(obs, name):
    g = obs[name]
    if isinstance(g, h5py.Group):
        return decode(g["categories"][:]).tolist(), g["codes"][:]
    v = decode(g[:])
    names = sorted(set(v.tolist()))
    lut = {n: i for i, n in enumerate(names)}
    return names, np.array([lut[x] for x in v], dtype=np.int64)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    with h5py.File(DLPFC, "r") as f:
        d_index = decode(f["obs"][f["obs"].attrs["_index"]][:])
        state_names, state_codes = cat(f["obs"], "state")
    n_d = d_index.size

    with h5py.File(PREPROC, "r") as f:
        o = f["obs"]
        g_index = decode(o[o.attrs["_index"]][:])
        don_names, don_codes = cat(o, "ROSMAP_IndividualID")
        ds_names, ds_codes = cat(o, "dataset")

    # The stitch is positional, so it is only meaningful if the merged object IS the concatenation.
    # The alternative to checking is relabelling every cell by an offset and never finding out.
    if not np.array_equal(g_index[:n_d], d_index):
        raise SystemExit("the merged object's first block is not the prefrontal source file")

    labels = np.full(g_index.size, UNMAPPED, dtype=object)
    labels[:n_d] = np.array(state_names, dtype=object)[state_codes]
    roster = list(state_names) + [UNMAPPED]

    dlpfc_code = ds_names.index("DLPFC")
    donors = np.array(don_names, dtype=object)[don_codes]
    is_dlpfc = ds_codes == dlpfc_code
    per_donor_components = {}
    for d, flag in zip(donors, is_dlpfc):
        per_donor_components.setdefault(d, set()).add(bool(flag))
    dlpfc_only = sorted(d for d, s in per_donor_components.items() if s == {True})

    splits = json.loads(SPLITS.read_text())
    keep = set(dlpfc_only)
    restricted = {
        "train_val_pool": [s for s in splits["train_val_pool"] if s in keep],
        "holdout_test": [s for s in splits.get("holdout_test", []) if s in keep],
        "folds": [{"train": [s for s in f["train"] if s in keep],
                   "val": [s for s in f["val"] if s in keep]} for f in splits["folds"]],
        "metadata": {
            "derived_from": "outputs/splits.json",
            "restriction": "donors whose only sampled component is the prefrontal one",
            "note": "fold membership is inherited, never redrawn, so no donor changes fold",
        },
    }

    np.save(OUT / "state95_labels.npy", labels)
    (OUT / "state95_roster.json").write_text(json.dumps(roster, indent=1) + "\n")
    (OUT / "dlpfc_only_splits.json").write_text(json.dumps(restricted, indent=1) + "\n")

    covered = sum(len(f["val"]) for f in restricted["folds"])
    print(f"cells                 {g_index.size}")
    print(f"prefrontal block      {n_d}")
    print(f"roster                {len(roster)} labels, {len(state_names)} native plus {UNMAPPED}")
    print(f"prefrontal-only donors {len(dlpfc_only)}")
    print(f"restricted folds      {[len(f['val']) for f in restricted['folds']]}  total {covered}")
    print(f"wrote {OUT}/state95_labels.npy, state95_roster.json, dlpfc_only_splits.json")


if __name__ == "__main__":
    main()
