"""The headline serum figure came from a run its own producer says not to reuse.

WHAT I FOUND, and it was found by trying to relocate the producers rather than by reading the
manuscript. `.scratchpad/modalities/metabolon_final.py` opens with a banner added on 2026-08-19:

    SUPERSEDED -- DO NOT REUSE.
    This script carries the IMPUTATION LEAK: prep()/build() computed each feature's half-minimum
    from whatever matrix it was handed, so held-out NaNs were imputed with HELD-OUT minima.
    Its outputs are superseded by the leakage-free runs:
      metabolon_final.py -> serum_heldout_corrected.py (canonical held-out figures)

`metabolon_final.json` is where `number_sources.json` pointed r 0.3878, the figure the Abstract,
the Results, the Discussion and Figure 6B all carry.

THE OTHER THREE ARMS ALREADY USE THE CORRECTED RUN. In the one Results sentence that lists all
four, the lipidome's 0.2393, the oxylipins' 0.1916 and the plasma proteome's 0.1242 are each the
`|corrected` value from the leakage-free pipeline. Only the serum metabolome was the superseded
one, so the sentence mixed one leaky figure with three clean ones.

THE CORRECTED FIGURE IS 0.3897, on the same 1,565 features, the same 253 training and 194 held-out
donors. The leak moved the estimate by 0.0019 and changed no claim, which is why the correction was
accepted and the number was never re-quoted.

THE METHODS ALREADY DESCRIBES THE CORRECTED PIPELINE, not the leaky one: "Both that constant and
the feature mask were estimated on training donors alone and applied unchanged to the held-out
donors, so no held-out reading informs its own preprocessing." That is `serum_heldout_corrected.py`
verbatim in substance. So the manuscript described one procedure and reported another's number.

THIS IS NOT A DIRECTIONAL CHANGE. The claim is that serum reaches cognitive resilience, and it does,
at 0.3897 instead of 0.3878. What changes is which run the number comes from.

FOUR PLACES IN PROSE AND ONE PLATE ANCHOR. `fig6.py:25` anchors panel B on 0.3878, so the plate is
re-rendered and re-embedded after the ledger moves.

RUN: .venv/bin/python scripts/audit/apply_serum_corrected_arm.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"
FIG6 = ROOT / "scripts/manuscript/figures/fig6.py"

CORRECTED = "outputs/canonical/modalities_snapshot/serum_heldout_corrected.json"

EDITS = [
    ("Alzheimer's disease pathology is common in the ageing brain",
     "that assay predicts cognitive resilience at r 0.3878.",
     "that assay predicts cognitive resilience at r 0.3897."),
    # That opener appears in the Results and the Discussion both.
    ("The monocyte transcriptome, the only ante-mortem measure of the same kind",
     "the serum metabolome at r 0.3878, the lipidome at 0.2393",
     "the serum metabolome at r 0.3897, the lipidome at 0.2393"),
    ("Figure 6 | From post-mortem tissue",
     "so serum read 0.3662 there against 0.3878 in B.",
     "so serum read 0.3662 there against 0.3897 in B."),
    ("Cognition is predictable from post-mortem expression",
     "the serum metabolome predicting it at r 0.3878 across the 253 donors",
     "the serum metabolome predicting it at r 0.3897 across the 253 donors"),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    got = json.loads((ROOT / CORRECTED).read_text())["metabolon|corrected"]
    if abs(got["r"] - 0.3897) > 5e-5:
        raise RuntimeError(f"the corrected arm holds {got['r']}, not 0.3897")
    print(f"  corrected arm verified: r {got['r']}, {got['n_feat']} features, "
          f"{got['n_train']} train and {got['n_heldout']} held out")

    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS, FIG6)}
    src = json.loads(SOURCES.read_text())
    if "0.3897" in src:
        raise RuntimeError("0.3897 is already declared; the ledger is value-keyed")
    src["0.3897"] = {
        "artifact": CORRECTED,
        "key": ["metabolon|corrected", "r"],
        "note": "serum metabolome against the resilience residual, the leakage-free run",
    }
    src.pop("0.3878", None)
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    fig = FIG6.read_text()
    o = '("serum metabolome", S.anchor("0.3878"), "serum_metabolome", "model", None),'
    n = '("serum metabolome", S.anchor("0.3897"), "serum_metabolome", "model", None),'
    if o not in fig:
        raise RuntimeError("fig6.py does not anchor panel B on 0.3878 as expected")
    FIG6.write_text(fig.replace(o, n).replace(
        "set, so serum reads 0.3662 here against 0.3878 in A.",
        "set, so serum reads 0.3662 here against 0.3897 in A."))

    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:58]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger, references.ris and fig6.py restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits); now re-render and re-embed fig 6")


if __name__ == "__main__":
    main()
