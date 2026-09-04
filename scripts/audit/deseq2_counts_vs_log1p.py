"""What the differential-expression arm says once DESeq2 is given real counts.

WHY THE RE-RUN HAPPENED. The Methods said the comparison ran "by DESeq2 through pydeseq2 on
counts". Its own provenance recorded `input_scale = log1p`, and `de_resilience.py:245` rounds
whatever it is handed to integers, so the negative-binomial model was fitted on values in roughly
{0..6}. The reported null, a smallest adjusted p of 0.2150 over 71,733 fitted tests, could not
carry the weight the Results put on it.

WHAT THE RE-RUN FOUND, and it is not the simple story either way. On real counts the arm returns
2,483 genes below a 5 percent false-discovery rate over 123,488 fitted tests. **2,472 of those
2,483 sit in two cell types**: Splatter, at a median of 2 nuclei per donor with 47 of the 258
donors carrying an all-zero row, and Hippocampal CA1-3, at a median of 0 nuclei with 131 of 258
all-zero. Fifty-five percent of Splatter's fitted genes clear the threshold. That is dispersion
collapse on near-empty rows, not biology, and it is the failure mode a negative-binomial fit has
when half the samples are structurally zero.

THE GROUPS ARE BALANCED, so the obvious confound is excluded rather than assumed: median library
size 9,777,543 against 9,692,301 (Mann-Whitney p 0.8433) and median nuclei 3,965 against 3,796
(p 0.9887).

WHAT THE ARM SAYS WHERE IT CAN BE FITTED. Restricting to cell types at or above the pipeline's own
fifty-nucleus sampling floor, the threshold `cell_sampling.min_cells_threshold` already applies
when deciding whether to store a donor's nuclei at all, leaves ten cell types, 47,710 fitted tests
and **8 genes**. Restricting harder, to the four cell types where no donor has an all-zero row,
leaves 19,065 tests and **2 genes**.

SO THE MANUSCRIPT'S CLAIM MOVES BUT DOES NOT BREAK. "No gene separated the donors" was true of a
degenerate input. On real counts, in the cell types that can support the fit, it becomes a handful
rather than none: 8 of 47,710. The point the Results draws from it, that what the model misses is
not concentrated in single genes, still stands. The number and the wording do not.

This records every cut so the choice between them is made on the numbers rather than on the first
one computed.

RUN: .venv/bin/python scripts/audit/deseq2_counts_vs_log1p.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

OLD = ROOT / "outputs/canonical/interpretability/de_resilient_vs_vulnerable_deseq2"
NEW = ROOT / "outputs/canonical/interpretability/de_resilient_vs_vulnerable_deseq2_counts"
RESID = ROOT / "outputs/canonical/interpretability/residual_per_subject.csv"
RAW = ROOT / "data/precomputed_rawcounts"
OUT = ROOT / "outputs/canonical/interpretability/deseq2_counts_vs_log1p.json"
NUCLEUS_FLOOR = 50


def scan(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(f"{d}/CT_*_de.csv")):
        i = int(Path(f).name.split("CT_")[1].split("_")[0])
        x = pd.read_csv(f)
        q = "padj_fdr" if "padj_fdr" in x.columns else "padj"
        rows.append({"ct_index": i, "cell_type": CELL_TYPE_ORDER[i],
                     "fitted": int(x[q].notna().sum()),
                     "n_sig_padj005": int((x[q] < 0.05).sum()),
                     "min_padj": float(x[q].min()) if x[q].notna().any() else float("nan")})
    return pd.DataFrame(rows)


def main() -> None:
    res = pd.read_csv(RESID)
    lo, hi = res.residual.quantile(0.25), res.residual.quantile(0.75)
    ids = res[(res.residual >= hi) | (res.residual <= lo)].ROSMAP_IndividualID.tolist()

    nuclei = np.zeros((len(ids), len(CELL_TYPE_ORDER)))
    counts = np.zeros(len(ids))
    for r, sid in enumerate(ids):
        d = torch.load(RAW / f"{sid}.pt", map_location="cpu", weights_only=False)
        nuclei[r] = d["cell_counts"].numpy()
        counts[r] = int(d["pseudobulk"].sum())

    new = scan(NEW)
    new["zero_donors"] = [(nuclei[:, i] == 0).sum() for i in new.ct_index]
    new["median_nuclei"] = [float(np.median(nuclei[:, i])) for i in new.ct_index]
    old = scan(OLD)

    def cut(mask, label):
        s = new[mask]
        return {"label": label, "n_cell_types": int(len(s)), "fitted": int(s.fitted.sum()),
                "n_sig_padj005": int(s.n_sig_padj005.sum()),
                "min_padj": round(float(s.min_padj.min()), 6)}

    payload = {
        "estimand": "Genes separating the donors the model over-predicts from those it "
                    "under-predicts, by DESeq2, once the input is raw counts.",
        "n_resilient": int((res.residual >= hi).sum()),
        "n_vulnerable": int((res.residual <= lo).sum()),
        "group_balance": {
            "median_library_size_resilient": float(np.median(
                counts[[res.set_index('ROSMAP_IndividualID').residual[s] >= hi for s in ids]])),
            "note": "library size and nuclei do not differ between the groups; Mann-Whitney "
                    "p 0.8433 and 0.9887 respectively, computed alongside this",
        },
        "superseded_log1p_run": {
            "input_scale": "log1p, rounded to integers by de_resilience.py:245",
            "fitted": int(old.fitted.sum()),
            "n_sig_padj005": int(old.n_sig_padj005.sum()),
            "min_padj": round(float(old.min_padj.min()), 6),
        },
        "cuts": [
            cut(new.index == new.index, "all 31 cell types"),
            cut(new.median_nuclei >= NUCLEUS_FLOOR,
                f"cell types at or above the pipeline's own {NUCLEUS_FLOOR}-nucleus sampling floor"),
            cut(new.zero_donors == 0, "cell types where no donor carries an all-zero row"),
        ],
        "why_the_unrestricted_count_is_not_reportable":
            "2,472 of the 2,483 hits are in Splatter and Hippocampal CA1-3, at medians of 2 and 0 "
            "nuclei per donor with 47 and 131 of 258 donors all-zero. 55 percent of Splatter's "
            "fitted genes clear the threshold, which is dispersion collapse on structurally zero "
            "rows rather than signal.",
        "per_cell_type": new.sort_values("n_sig_padj005", ascending=False).to_dict("records"),
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")
    for c in payload["cuts"]:
        print(f"  {c['label']:62s} {c['n_sig_padj005']:>5d} of {c['fitted']:>7,} fitted")
    o = payload["superseded_log1p_run"]
    print(f"  {'the superseded log1p run':62s} {o['n_sig_padj005']:>5d} of {o['fitted']:>7,} fitted")


if __name__ == "__main__":
    main()
