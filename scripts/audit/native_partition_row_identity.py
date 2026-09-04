"""Does a NATIVE partition produce a row that carries the sparse SST/NPY/NOS1 signature?

WHY THIS EXISTS. The headline per-cell-type result rests on the ABC/Siletti row named `Splatter`, whose
deployed row leads on SST, NPY and NOS1 in 82.6, 82.6 and 80.4 percent of the DLPFC-component donors.
The open question is whether that is a property of the biology or of the ABC label. Both ROSMAP
components carry their own expert annotation on the same cells, so the test is direct: cut the
pseudobulk by each native vocabulary and ask whether any of its rows carries the same signature.

WHAT IS MEASURED, PER PARTITION. For every label in the roster, over the donors that HAVE that label,
the share of donors whose row leads on each marker among the rows that donor has. The winning label is
the one that leads on the three target markers, and it is reported with what it costs: its roster size,
its median cells per donor, and the chance rate implied by the donors' roster sizes.

THE COMPARISON IS CHANCE-NORMALISED BECAUSE THE ROSTERS DIFFER. A rank-1 share of 80 percent among 17
present rows and among 74 present rows are not the same achievement. The lift over chance, share divided
by the mean of 1 over the donor's present-roster size, makes them comparable, and both are reported so
neither can stand in for the other.

THE NEGATIVE MARKERS ARE THE DISCRIMINATION. A row that leads on SST, NPY, NOS1 and also on PVALB, VIP
and LAMP5 is the interneuron row, not the sparse long-range projecting population. Every winning label is
reported with its negative-marker shares beside it.

THE CONTROL. The same instrument is run on markers whose cell type nobody disputes. If a partition
cannot recover PLP1 on an oligodendrocyte row or CSF1R on a microglial row, that partition's rows are
what failed, not its interneuron biology.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT / "scripts/audit"))

from splatter_marker_identity_deployed import CONTEXT, NEGATIVE, TARGET  # noqa: E402

PRE = ROOT / "data/precomputed"
NATIVE = ROOT / "data/precomputed_native"
OUT = ROOT / "outputs/canonical/interpretability/native_partition_row_identity.json"

CONTROL_MARKERS = ("PLP1", "CSF1R", "GFAP", "SLC17A7")
# A component-native partition labels only its own component's cells. The other component's cells are
# collected in one bin, which would then be a single enormous row that outranks every real one and
# would make the partition look like it had no cell types at all. The bin is dropped from the ranking
# and the donor pool is cut to donors with NO cells in it, so what is scored is a partition of that
# donor's whole transcriptome rather than a partition plus a remainder.
UNMAPPED_PREFIX = "<no native label"


def score_partition(files: list[str], gi: dict[str, int]) -> dict:
    """Per label, the share of its donors whose row leads on each marker, plus the roster context."""
    order = None
    lead = None
    have = None
    n_present_per_donor: list[int] = []
    counts_per_donor: list[np.ndarray] = []
    unmapped_idx: np.ndarray | None = None
    n_donors_dropped = 0
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        if order is None:
            order = list(d["cell_type_order"])
            lead = {m: np.zeros(len(order), dtype=np.int64) for m in gi}
            have = np.zeros(len(order), dtype=np.int64)
            unmapped_idx = np.array([i for i, n in enumerate(order)
                                     if n.startswith(UNMAPPED_PREFIX)
                                     or n.split(":", 1)[-1].startswith(UNMAPPED_PREFIX)],
                                    dtype=np.int64)
        elif list(d["cell_type_order"]) != order:
            raise RuntimeError(f"{f}: roster differs from the first donor's")
        pb, cnt = d["pseudobulk"].numpy(), d["cell_counts"].numpy()
        if unmapped_idx.size and cnt[unmapped_idx].sum() > 0:
            n_donors_dropped += 1
            continue
        present = np.flatnonzero(cnt > 0)
        if present.size == 0:
            continue
        n_present_per_donor.append(int(present.size))
        counts_per_donor.append(cnt)
        have[present] += 1
        for m, idx in gi.items():
            top = present[np.argmax(pb[present, idx])]
            # A row of exactly zero never wins: argmax over an all-zero column would hand rank 1 to
            # whichever row happens to come first, which would be an artifact of the roster order.
            if pb[top, idx] > 0:
                lead[m][top] += 1
    med_counts = np.median(np.stack(counts_per_donor), axis=0) if counts_per_donor else None
    chance = float(np.mean([1.0 / n for n in n_present_per_donor])) if n_present_per_donor else None
    return {"order": order, "lead": lead, "have": have, "median_counts": med_counts,
            "chance_rank1": chance, "n_donors": len(n_present_per_donor),
            "n_donors_dropped_for_unlabelled_cells": n_donors_dropped,
            "median_present_rows": float(np.median(n_present_per_donor)) if n_present_per_donor
            else None}


def summarise(sc: dict, markers) -> dict:
    """Per marker, the label that leads in the most donors, with its support and its lift."""
    out = {}
    for m in markers:
        share = np.divide(sc["lead"][m], np.maximum(sc["have"], 1))
        # Only labels a reasonable number of donors actually carry can win: a label present in three
        # donors that leads in all three is a roster artifact, not an identity.
        eligible = sc["have"] >= max(10, 0.05 * sc["n_donors"])
        share_e = np.where(eligible, share, -1.0)
        i = int(np.argmax(share_e))
        out[m] = {
            "label": sc["order"][i],
            "share_of_its_donors_leading": float(share[i]),
            "donors_with_this_label": int(sc["have"][i]),
            "median_cells_per_donor": float(sc["median_counts"][i]),
            "lift_over_chance": (float(share[i] / sc["chance_rank1"])
                                 if sc["chance_rank1"] else None),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partitions", nargs="*", default=None,
                    help="subdirectories of data/precomputed_native to score (default: all)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the deployed ABC tree does not put PLP1 on Oligodendrocyte")
    args = ap.parse_args()

    genes = [str(x) for x in np.load(PRE / "gene_names.npy", allow_pickle=True)]
    markers = [m for m in list(TARGET) + list(NEGATIVE) + list(CONTEXT) + list(CONTROL_MARKERS)
               if m in genes]
    gi = {m: genes.index(m) for m in dict.fromkeys(markers)}

    trees = {"deployed_abc_31": sorted(glob.glob(str(PRE / "*.pt")))}
    names = args.partitions or sorted(p.name for p in NATIVE.iterdir() if p.is_dir())
    for name in names:
        files = sorted(glob.glob(str(NATIVE / name / "*.pt")))
        if files:
            trees[name] = files

    payload = {"estimand": (
        "Per cell-type partition, the label whose per-donor pseudobulk row most often leads on each "
        "marker among the rows that donor has. The row is what leave-one-cell-type-out zeroes; our "
        "LOCO is zero-out ablation at inference with no refitting."), "partitions": {}}

    for name, files in trees.items():
        sc = score_partition(files, gi)
        blk = {
            "n_donors": sc["n_donors"],
            "n_donors_dropped_for_unlabelled_cells": sc["n_donors_dropped_for_unlabelled_cells"],
            "roster_size": len(sc["order"]),
            "median_present_rows_per_donor": sc["median_present_rows"],
            "chance_rank1": sc["chance_rank1"],
            "target": summarise(sc, [m for m in TARGET if m in gi]),
            "negative": summarise(sc, [m for m in NEGATIVE if m in gi]),
            "controls": summarise(sc, [m for m in CONTROL_MARKERS if m in gi]),
        }
        # The label that carries the signature is the one leading on all three target markers, so it
        # is read off the agreement between them rather than picked per marker.
        winners = [blk["target"][m]["label"] for m in ("SST", "NPY", "NOS1") if m in blk["target"]]
        agree = len(set(winners)) == 1
        blk["signature_label"] = {
            "labels_per_target_marker": winners,
            "same_label_for_all_three": agree,
            "label": winners[0] if agree else None,
        }
        if agree:
            i = sc["order"].index(winners[0])
            blk["signature_label"]["negative_marker_shares"] = {
                m: float(sc["lead"][m][i] / max(int(sc["have"][i]), 1))
                for m in NEGATIVE if m in gi}
            blk["signature_label"]["donors_with_this_label"] = int(sc["have"][i])
            blk["signature_label"]["median_cells_per_donor"] = float(sc["median_counts"][i])
        payload["partitions"][name] = blk

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    hdr = (f"{'partition':32s} {'donors':>7s} {'roster':>7s} {'present':>8s} {'chance':>7s}  "
           f"{'SST label':28s} {'share':>7s} {'lift':>6s} {'cells':>7s}  all3")
    print(hdr)
    print("-" * len(hdr))
    for name, b in payload["partitions"].items():
        t = b["target"].get("SST", {})
        print(f"{name:32s} {b['n_donors']:>7d} {b['roster_size']:>7d} "
              f"{b['median_present_rows_per_donor']:>8.0f} {b['chance_rank1']:>7.3f}  "
              f"{str(t.get('label'))[:28]:28s} {t.get('share_of_its_donors_leading', 0):>7.1%} "
              f"{t.get('lift_over_chance', 0):>6.1f} "
              f"{t.get('median_cells_per_donor', 0):>7.0f}  "
              f"{b['signature_label']['same_label_for_all_three']}")
    print("\nCONTROLS, the label that leads on each undisputed marker")
    for name, b in payload["partitions"].items():
        cs = "  ".join(f"{m}->{b['controls'][m]['label'][:22]}({b['controls'][m]['share_of_its_donors_leading']:.0%})"
                       for m in b["controls"])
        print(f"  {name:32s} {cs}")
    print(f"\nwrote {OUT}")

    ctl = payload["partitions"]["deployed_abc_31"]["controls"]
    ok = ctl.get("PLP1", {}).get("label") == "Oligodendrocyte"
    if args.strict and not ok:
        print(f"STRICT: the deployed ABC tree put PLP1 on {ctl.get('PLP1', {}).get('label')!r}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
