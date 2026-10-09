"""HES4 partial association with cognition at given pathology in SEA-AD and PsychAD (item 4).

Pre-registration: outputs/canonical/review_cycle_20261009/hes4/PLAN.md (item 4 and its
amendment). Same estimand, score, helper check and bootstrap as
scripts/audit/review_cycle_hes4_rosmap_20261009.py (imported, not copied).

SEA-AD, regions DFC, MTG, MEC (SeaadCohort; pseudobulk mean(log1p(CP10k)) on the shared 4,785-gene
panel, nuclei mapped to the same 31 populations):
  (b) ROSMAP-matched: harmonized_composite given neuropath_gpath_mirror.
  (a) manuscript pair: harmonized_composite_copath given neuropath_gpath_mirror.
PsychAD DLPFC, 762 Mount Sinai donors of the current manuscript (repaired-gene pseudobulk):
  outcome -CDR given numeric Braak and CERAD (literal maps of psychad_repair_20261007_common).

Per population, donors with at least one nucleus and finite outcome/pathology; populations with
fewer than 30 such donors are reported with their n and no score.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/resdec_mhe/resilience_ops"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.audit.review_cycle_hes4_rosmap_20261009 import (  # noqa: E402
    GLIAL, NEURONAL, OUT_DIR, SEED, B, bootstrap, check_against_helper, scores, sha256,
)
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402
from src.data.cohorts.seaad import SeaadCohort  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

SEAAD_CFG = ROOT / "configs/cohorts/seaad.yaml"
REGIONS = ("DFC", "MTG", "MEC")
SEAAD_PB = ROOT / "outputs/replication/seaad/pseudobulk"  # configs/cohorts/seaad.yaml paths.pseudobulk_root
PSYCHAD_NPZ = ROOT / ".scratchpad/psychad_repair_20261007/run_source_verified/substrate/psychad_pseudobulk.npz"
MIN_N = 30
POPS = NEURONAL + GLIAL


def one(y, x, Z, present):
    keep = present & np.isfinite(y) & np.isfinite(x) & np.all(np.isfinite(Z), axis=1)
    n = int(keep.sum())
    if n < MIN_N:
        return {"score": None, "n": n, "boot95": None, "note": f"fewer than {MIN_N} donors with nuclei"}
    yy, xx, ZZ = y[keep], x[keep][:, None], Z[keep]
    full = float(scores(yy, xx, ZZ)[0])
    ref = check_against_helper(yy, xx[:, 0], ZZ[:, 0], ZZ[:, 1:] if ZZ.shape[1] > 1 else None, full)
    bs, rd = bootstrap(yy, xx, ZZ)
    b = bs[:, 0][np.isfinite(bs[:, 0])]
    return {"score": full, "n": n, "boot95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "boot_finite": int(len(b)), "helper_check": ref, "rank_deficient_resamples": rd}


def main():
    res = {"seaad": {}, "psychad": {}}
    g = None
    for region in REGIONS:
        c = SeaadCohort.from_config(SEAAD_CFG, region=region)
        pb, ids, cts, genes = c.pseudobulk()
        assert cts == CELL_TYPE_ORDER
        g = genes.index("HES4")
        counts = load_pseudobulk_matrix(SEAAD_PB / region, ids, field="cell_counts", log_every=0)
        path = c.pathology("neuropath_gpath_mirror").reindex(ids).to_numpy(float)[:, None]
        reg = {"n_pseudobulk_donors": len(ids)}
        for label, outcome in (("b_rosmap_matched__harmonized_composite", "harmonized_composite"),
                               ("a_manuscript_pair__harmonized_composite_copath", "harmonized_composite_copath")):
            y = c.outcome(outcome).reindex(ids).to_numpy(float)
            rows = {}
            for pop in POPS:
                j = CELL_TYPE_ORDER.index(pop)
                rows[pop] = one(y, pb[:, j, g].astype(float), path, counts[:, j] > 0)
                print(region, label[:1], pop, rows[pop]["n"], rows[pop]["score"] and round(rows[pop]["score"], 4),
                      rows[pop]["boot95"], flush=True)
            reg[label] = rows
        res["seaad"][region] = reg
    z = np.load(PSYCHAD_NPZ, allow_pickle=True)
    ids = [str(s) for s in z["subject_ids"]]
    assert [str(s) for s in z["cell_types"]] == CELL_TYPE_ORDER
    gn = [str(s) for s in z["gene_names"]]
    gp = gn.index("HES4")
    from psychad_repair_20261007_common import metadata, roster
    assert sorted(roster()) == sorted(ids), "PsychAD pseudobulk roster differs from the manuscript roster"
    meta = metadata(ids)
    y = meta["cdr_oriented"].to_numpy(float)
    Z = meta[["braak_n", "cerad_n"]].to_numpy(float)
    rows = {}
    for pop in POPS:
        j = CELL_TYPE_ORDER.index(pop)
        rows[pop] = one(y, z["pseudobulk"][:, j, gp].astype(float), Z, z["cell_counts"][:, j] > 0)
        print("PsychAD", pop, rows[pop]["n"], rows[pop]["score"] and round(rows[pop]["score"], 4), rows[pop]["boot95"], flush=True)
    res["psychad"] = {"outcome": "-CDR", "conditioning": ["braak_n", "cerad_n"], "n_roster": len(ids),
                      "rows": rows}
    res["provenance"] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)),
        "plan": "outputs/canonical/review_cycle_20261009/hes4/PLAN.md",
        "bootstrap": {"resamples": B, "seed": SEED, "interval": "percentile 2.5/97.5"},
        "inputs": {"seaad_config": str(SEAAD_CFG.relative_to(ROOT)), "psychad_pseudobulk": str(PSYCHAD_NPZ.relative_to(ROOT)),
                   "psychad_pseudobulk_sha256": sha256(PSYCHAD_NPZ)},
        "min_donors_with_nuclei": MIN_N,
    }
    (OUT_DIR / "hes4_external.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
