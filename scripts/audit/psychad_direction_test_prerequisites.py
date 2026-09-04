"""What a PsychAD direction test needs, and whether its target can carry one.

WHY PREREQUISITES RATHER THAN THE TEST. A full model-compatible transport needs PsychAD's 6.32M
nuclei re-annotated to the Siletti 31 superclusters the deployed model consumes, because PsychAD's
own vocabulary is a three-tier 8 / 27 / 65 hierarchy and feature set A is 31 cell types by 4,785
genes. That re-annotation is the same MapMyCells pipeline SEA-AD went through and it is hours of
work, over this programme's escalation threshold. Two things decide whether it is worth asking for,
and both are cheap.

FIRST: CAN THE TARGET CARRY A TRANSPORT AT ALL? ROSMAP's resilience residual is cognition minus
what pathology predicts, and pathology explains R2 0.3106 of `cogn_global` across 1,970 donors. The
PsychAD analogue is CDR minus what Braak and CERAD predict. CDR is an ordinal clinical stage on
seven levels where `cogn_global` is a continuous composite of tested performance, so the same
subtraction may leave a residual that is almost entirely CDR itself. If pathology explains very
little of CDR, the quantity is not a resilience residual in the sense this project means, and the
transport would be testing something else.

SECOND: WHAT DOES THE GENE PANEL COST? The deployed panel is 4,785 gene SYMBOLS. PsychAD's `var`
carries 34,890 ENSEMBL IDs and nothing else, so a symbol-to-Ensembl crosswalk is required before any
pseudobulk can be built on the panel. The GENCODE v44 map this project already built for the
monocyte quantification is used, rather than a new one.

THE ORDINAL CODINGS, stated because they are a choice. Braak `Stage I` through `Stage VI` map to 1
through 6; CERAD `None/No AD/C0`, `Sparse/Possible/C1`, `Moderate/Probable/C2` and
`Frequent/Definite/C3` map to 0 through 3. The literal `missing or unknown` level is absent by
construction: donors carrying it were excluded upstream (EXP-322).

RUN: .venv/bin/python scripts/audit/psychad_direction_test_prerequisites.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata/NPS-AD_individual_metadata.csv")
H5AD = Path("/host/milan/tank/Joon/__datasets/PsychAD/snRNAseq/merged_final_clean.h5ad")
PANEL = ROOT / "data/precomputed/gene_names.npy"
CROSSWALK = ROOT / "outputs/monocyte_quant/_matrix/gene_id_to_symbol.csv"
OUT = ROOT / "outputs/canonical/psychad_direction_test_prerequisites.json"

SENTINEL = "missing|unknown"
CERAD = {"None/No AD/C0": 0, "Sparse/Possible/C1": 1,
         "Moderate/Probable/C2": 2, "Frequent/Definite/C3": 3}


def scored(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame[col].notna() & ~frame[col].astype(str).str.contains(SENTINEL, case=False, na=False)


def main() -> None:
    ind = pd.read_csv(META, low_memory=False)
    usable = ind["CDR"].notna() & scored(ind, "Braak") & scored(ind, "amyCerad")
    d = ind[usable].copy()
    braak = d["Braak"].astype(str).str.extract(r"Stage\s+(I{1,3}|IV|V|VI)")[0].map(
        {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6})
    cerad = d["amyCerad"].astype(str).map(CERAD)
    cdr = pd.to_numeric(d["CDR"], errors="coerce")
    ok = braak.notna() & cerad.notna() & cdr.notna()
    braak, cerad, cdr = braak[ok].to_numpy(float), cerad[ok].to_numpy(float), cdr[ok].to_numpy(float)
    n = len(cdr)

    P = np.column_stack([braak, cerad])
    fit = LinearRegression().fit(P, cdr)
    r2 = float(fit.score(P, cdr))
    resid = cdr - fit.predict(P)
    print(f"PsychAD usable donors with an ordinal Braak AND CERAD: {n}")
    print(f"  pathology explains R2 {r2:.4f} of CDR   "
          f"(ROSMAP: pathology explains 0.3106 of cogn_global on 1,970 donors)")
    print(f"  CDR sd {cdr.std():.4f}; residual sd {resid.std():.4f}; "
          f"ratio {resid.std()/cdr.std():.4f}")
    print(f"  residual range {resid.min():+.3f} to {resid.max():+.3f}, "
          f"IQR {np.percentile(resid,25):+.3f} to {np.percentile(resid,75):+.3f}")
    print(f"  distinct residual values: {len(np.unique(np.round(resid, 6)))} over {n} donors "
          f"(CDR takes {len(np.unique(cdr))} levels)")

    # --- the gene panel ---
    panel = [str(g) for g in np.load(PANEL, allow_pickle=True)]
    with h5py.File(H5AD, "r") as f:
        ens = [g.decode() if isinstance(g, bytes) else str(g) for g in f["var"]["gene_id"][:]]
        nnz = int(f["X"]["data"].shape[0])
        shape = [int(x) for x in f["X"].attrs["shape"]]
    cw = pd.read_csv(CROSSWALK)
    col_id = next(c for c in cw.columns if re.search("gene_id|ensembl", c, re.I))
    col_sym = next(c for c in cw.columns if re.search("symbol|gene_name", c, re.I))
    sym2ens = {}
    for gid, sym in zip(cw[col_id].astype(str), cw[col_sym].astype(str)):
        sym2ens.setdefault(sym, gid.split(".")[0])
    ens_set = set(e.split(".")[0] for e in ens)
    mapped = {g: sym2ens[g] for g in panel if g in sym2ens}
    present = {g: e for g, e in mapped.items() if e in ens_set}
    print(f"\n  panel genes: {len(panel)} symbols")
    print(f"    with a GENCODE v44 Ensembl id: {len(mapped)}")
    print(f"    ALSO present in PsychAD's var:  {len(present)}  "
          f"({len(present)/len(panel):.1%} of the panel)")
    print(f"  PsychAD X: {shape[0]:,} nuclei x {shape[1]:,} genes, {nnz:,} nonzeros")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether PsychAD's CDR-minus-pathology residual can carry a direction test, and "
                    "what building a model-compatible pseudobulk would require.",
        "target": {
            "n_donors": n,
            "pathology_r2_on_cdr": round(r2, 4),
            "rosmap_comparator": {"pathology_r2_on_cogn_global": 0.3106, "n": 1970},
            "cdr_sd": round(float(cdr.std()), 4),
            "residual_sd": round(float(resid.std()), 4),
            "residual_over_cdr_sd": round(float(resid.std() / cdr.std()), 4),
            "n_distinct_residual_values": int(len(np.unique(np.round(resid, 6)))),
            "n_cdr_levels": int(len(np.unique(cdr))),
            "coding": "Braak Stage I..VI -> 1..6; CERAD C0..C3 -> 0..3",
        },
        "gene_panel": {
            "panel_symbols": len(panel),
            "with_a_gencode_v44_ensembl_id": len(mapped),
            "also_in_psychad_var": len(present),
            "fraction_of_panel": round(len(present) / len(panel), 4),
            "psychad_var_is": "Ensembl gene ids only; the deployed panel is SYMBOLS, so a "
                              "crosswalk is required and GENCODE v44 is the one this project "
                              "already uses for the monocyte quantification",
        },
        "assay_scale": {"nuclei": shape[0], "genes": shape[1], "nonzeros": nnz,
                        "note": "a donor-by-gene pseudobulk is ONE pass over the nonzeros; a "
                                "model-compatible one additionally needs every nucleus assigned to "
                                "one of the Siletti 31 superclusters, which PsychAD's own 8/27/65 "
                                "vocabulary does not provide"},
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
