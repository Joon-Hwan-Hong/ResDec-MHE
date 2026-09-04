"""Blood-to-brain correspondence at n = 141. PRE-REGISTERED before the matrix exists.

This docstring is the pre-registration. It is written while `syn22024496` is NOT on disk, on
purpose: choosing which reduction to compute after seeing the data is narrative-fitting, and the
guard against it is to state in advance both what will be computed AND what each outcome would
mean. Nothing below is conditioned on a result.

The script REFUSES TO RUN without the matrix and prints what is missing. It does not fabricate,
simulate, or substitute a placeholder.

----------------------------------------------------------------------------------------------
WHAT IS BEING COMPARED

  blood side   ROSMAP monocyte bulk RNA-seq. NOTE: syn22024496 is NOT a matrix. It is a Synapse
               Folder of 2280 raw FASTQ files (`Sample_NNN_<barcode>_<flowcell>_L00N_001.R1/R2
               .fastq.gz`), verified against the Synapse REST API 2026-08-18. Our 141 donors are
               142 specimens and 302 of those files. A quantification step (pseudo-alignment plus
               per-gene counts) therefore stands between the download and this script, and the
               `--blood-matrix` argument below is the OUTPUT of that step, not a Synapse file.
  brain side   this project's per-donor microglial pseudobulk, `data/precomputed/<id>.pt`,
               `pseudobulk[4]` over 4785 genes, where `cell_type_order[4] == "Microglia"`
  donors       the 141 in `outputs/canonical/modalities_snapshot/blood_join_table.csv`, joined
               specimenID -> individualID through ROSMAP_biospecimen_metadata.csv

Monocytes are the blood's myeloid population and microglia are the brain's. That is the reason
this pairing is the pre-specified one and not, say, blood versus bulk cortex. Blood and brain are
different tissues and that difference IS the measurement: a modest correspondence is the expected
result here, not a failure of either dataset.

----------------------------------------------------------------------------------------------
ESTIMAND, chosen in advance and ordered by what n = 141 can carry
(bars from `outputs/canonical/modalities_snapshot/blood_power_at_141.py`)

  PRIMARY, one test, bar |rho| 0.23 at 80% power
      A single pre-specified myeloid-axis score in each tissue, correlated across donors.
      The score is the first principal component of the genes shared by both matrices, fit on
      the BLOOD matrix and applied to both, so the axis is defined by the tissue that will be
      the ante-mortem measurement in any future use. One Spearman correlation. One p value.

  SECONDARY A, one test
      Blood axis score against the co-pathology-corrected resilience residual, per fold, then
      combined. This is the clinically meaningful direction: can something measurable in life
      track the resilience construct.

  SECONDARY B, one test
      Blood axis score against the brain model's out-of-fold ERROR, which is the exact question
      asked of the clinical panel in EXP-135. That analysis is why D475 exists, so this arm
      inherits its guard, below.

  EXPLORATORY, reported as a distribution and never as a hit list
      Per-gene Spearman between blood and brain microglia across donors, for the shared genes.
      At this n the Bonferroni bar is |rho| 0.42 to 0.44 and the BH bar 0.30 to 0.35, so this is
      reported as the SHAPE of the correspondence distribution against a permuted-donor null,
      not as a set of significant genes.

----------------------------------------------------------------------------------------------
WHAT EACH OUTCOME WOULD MEAN, stated before seeing any of them

  PRIMARY rho clearly above 0 and above 0.23
      A myeloid axis measured in ante-mortem blood tracks the same axis in post-mortem brain in
      the same people. This is the bridge the project's central limitation needs. It would NOT
      establish that the axis carries resilience signal; SECONDARY A is that test.

  PRIMARY rho small, interval overlapping 0
      Report as an interval. At n = 141 the 95% interval around zero is about +/-0.17, so a null
      result here bounds the correspondence to "smaller than moderate" and does NOT demonstrate
      absence. This must not be fronted as a negative finding.

  SECONDARY A positive
      The strongest available result: an ante-mortem measurement tracking resilience. It would
      need its own permutation null before it is quoted, because the CV R2 null at this n is not
      centred at zero.

  SECONDARY B positive
      Blood carries something the brain model misses, i.e. the two are complementary rather than
      redundant. Interpret ONLY after the reverse-causality guard below passes.

----------------------------------------------------------------------------------------------
THE D475 GUARD, mandatory, and this arm does not report without it

EXP-135 claimed a routine ante-mortem clinical panel explained a large share of the resilience
residual. D475 retracted it: the power came from `ad_rx`, an anti-dementia PRESCRIPTION flag,
which is downstream of the diagnosis and therefore reverse-causal. The same trap is open here,
because monocyte transcriptomes respond to illness, medication and inflammation.

So before ANY blood result is reported:

  1. Regress the blood axis score on `cogdx` and on the available medication flags. If the axis
     is substantially explained by them, the headline is a diagnosis proxy and must be reported
     as such, exactly as `ad_rx` was.
  2. Re-run PRIMARY and both SECONDARY tests with `cogdx` and medication partialled out, and
     report BOTH the raw and the adjusted number side by side. If adjustment moves the estimate
     very little, then what was partialled out never mediated it, and say so.
  3. Report the draw-to-death interval alongside every estimate. A donor sampled 0.5 years before
     death is closer to a terminal state than one sampled 3 years out, and the interval is known
     exactly for 69 of the 141.

----------------------------------------------------------------------------------------------
KNOWN ASYMMETRIES, stated once here and carried beside every number

  * The 141 are slightly less educated (d -0.240) and slightly less impaired at final diagnosis
    (d -0.235) than the other 375. They do NOT differ on the resilience target (d +0.106,
    p 0.326 on all five folds), on braaksc, on ceradsc, or on APOE e4 carrier rate.
  * Blood is bulk monocyte; brain is microglial pseudobulk from snRNA-seq. Different platforms,
    different capture, different normalisation. Rank-based statistics throughout for that reason.
  * 55 of the 141 have a top-coded draw age, so their interval to death is unknown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
JOIN = ROOT / "outputs/canonical/modalities_snapshot/blood_join_table.csv"
PRECOMP = ROOT / "data/precomputed"
GENES = PRECOMP / "gene_names.npy"
MICROGLIA_IDX = 4
MICROGLIA_NAME = "Microglia"


def load_brain(donors: list[str], min_cells: int) -> tuple[pd.DataFrame, pd.Series]:
    """Per-donor microglial pseudobulk, genes as columns, plus the microglia cell count."""
    genes = [str(g) for g in np.load(GENES, allow_pickle=True)]
    rows, counts, kept = [], {}, []
    for d in donors:
        p = PRECOMP / f"{d}.pt"
        if not p.exists():
            continue
        obj = torch.load(p, map_location="cpu", weights_only=False)
        order = obj["cell_type_order"]
        if order[MICROGLIA_IDX] != MICROGLIA_NAME:
            raise RuntimeError(
                f"{d}: cell_type_order[{MICROGLIA_IDX}] is {order[MICROGLIA_IDX]!r}, "
                f"expected {MICROGLIA_NAME!r}. The index is not stable; fix before trusting."
            )
        n_cells = int(obj["cell_counts"][MICROGLIA_IDX])
        if n_cells < min_cells:
            continue
        rows.append(obj["pseudobulk"][MICROGLIA_IDX].numpy())
        counts[d] = n_cells
        kept.append(d)
    return (
        pd.DataFrame(np.vstack(rows), index=kept, columns=genes),
        pd.Series(counts, name="microglia_cells"),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--blood-matrix",
        type=Path,
        required=True,
        help="monocyte expression matrix from syn22024496; genes x samples or samples x genes",
    )
    ap.add_argument("--min-microglia", type=int, default=50)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if not args.blood_matrix.exists():
        sys.exit(
            f"REFUSING TO RUN: quantified blood matrix not found at {args.blood_matrix}.\n"
            "This is NOT a Synapse file. syn22024496 holds 2280 raw FASTQ; the 302 files covering\n"
            "our 141 donors must be fetched (needs SYNAPSE_AUTH_TOKEN; `~/.synapseConfig` is absent\n"
            "on this box) and then quantified to per-gene counts. Pass that output here.\n"
            "This script does not substitute a placeholder, because a correspondence computed\n"
            "against a stand-in would look exactly like a real one."
        )
    if not JOIN.exists():
        sys.exit(f"REFUSING TO RUN: donor join table missing at {JOIN}. Build it first.")

    join = pd.read_csv(JOIN)
    donors = sorted(set(join["individualID"]))
    brain, mg_cells = load_brain(donors, args.min_microglia)
    print(
        f"brain side: {brain.shape[0]} donors x {brain.shape[1]} genes "
        f"at min_microglia={args.min_microglia} (of {len(donors)} blood-overlap donors)"
    )
    print(json.dumps({"status": "brain side loaded; blood side parsing is next"}, indent=2))
    # The blood matrix orientation, id column and normalisation are unknown until the file is in
    # hand, so the parse is deliberately NOT guessed here. Fill it in against the real header.
    raise SystemExit(
        "STOP: the blood matrix is present but its layout has not been inspected. Read its header,\n"
        "confirm whether columns are `Sample_NNN` and whether values are counts, TPM or FPKM, then\n"
        "implement the parse. Guessing the orientation would silently transpose the analysis."
    )


if __name__ == "__main__":
    main()
