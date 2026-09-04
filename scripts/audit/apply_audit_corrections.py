"""Thirteen corrections from a four-way audit, each verified against the artifact before writing.

The gates check that every number reproduces, that the style rules hold, and that every citation
resolves. None of them can check that a sentence describes the analysis that produced the number,
and that is what every correction below is.

THE FOUR THAT WOULD HAVE COST A REVIEWER'S CONFIDENCE.

1. THE METHODS DESCRIBED THE TWO HEADLINE FIGURES AS DIFFERING ONLY BY STOPPING RULE, AND SAID
   THEIR DIFFERENCE IS THE SELECTION PREMIUM. `derived_numbers.json` says 0.4550 is one seed's
   five-fold mean and 0.4266 is two seeds' pooled out-of-fold, so they differ in aggregation too;
   and 0.4550 minus 0.4266 is 0.0284 against the premium's 0.0461, which is measured on the
   matched pair 0.4676 and 0.4215. A reader who subtracted the two printed figures got a number
   the Results then spends on twenty-two baseline margins.

2. THE RESTRICTED-REMOVAL ANALYSIS WAS DESCRIBED AS CARRIERS IN THREE PLACES AND IS NOT.
   `loco_donor_restricted_occlusion.json` has `strata_sizes.dlpfc_only = 405` and
   `n_donors_occluded_and_scored = 405`. The carriers are 327 of those 405, a number the Results
   itself prints one paragraph earlier. The Results was right and the Methods and the caption
   were not.

3. THE VGF COMPARISON RAN AGAINST AN ORDERING THE PAPER NEVER REPORTS. Spearman 0.0471, p 0.8626
   and "fourteenth of those sixteen" all come from a single-seed ordering over 31 cell types.
   Supplementary Table 2 and every other removal claim use the five-seed mean over the 16 present,
   where the same figures are 0.2941, 0.2688 and sixth. The verdict holds under both, and
   `vgf_against_removal_five_seed.json` records both so the substitution stays visible.

4. THE METHODS NAMED TWO ENVIRONMENT FILES THAT DO NOT EXIST. There is no pyproject.toml and no
   uv.lock; the repository pins with requirements.lock.txt, which is what Supplementary Table 6
   already reports as "absent" on its own face.

THE ROSTER LEVELS ARE SPELLED OUT rather than corrected in digits. The builder gives 95, 34 and 67
against the prose's 96, 35 and 68, but the ledger is value-keyed and 67 already means the CGE
consensus-gene count while 15 already means a rank. Words carry a roster size without claiming a
measurement, and the paragraph already spells out counts elsewhere.

RUN: .venv/bin/python scripts/audit/apply_audit_corrections.py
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

NEW_SOURCES = {
    "0.2941": {
        "artifact": "outputs/canonical/cogn_residual/vgf_against_removal_five_seed.json",
        "key": ["deployed_five_seed_mean", "spearman"],
        "note": "VGF's per-cell-type signal against the five-seed removal ordering, 16 present",
    },
    "0.2688": {
        "artifact": "outputs/canonical/cogn_residual/vgf_against_removal_five_seed.json",
        "key": ["deployed_five_seed_mean", "p"],
        "note": "two-sided p of that Spearman",
    },
    "589": {
        "artifact": "outputs/canonical/modalities_snapshot/prognostic_one_outcome.json",
        "key": ["plasma_proteome", "n"],
        "note": "donors in the plasma arm of the residual-against-decline series, its own donor set",
    },
}

EDITS = [
    # ---- Abstract: an absence asserted where the Results reports a failure to clear -------------
    ("Alzheimer's disease pathology is common in the ageing brain",
     "seven cell types modify the slope and all seven are neuronal, where none of the five "
     "glial types does",
     "seven cell types cleared it and all seven are neuronal, where none of the five glial "
     "types did"),

    # ---- Results: 71 of the 516 contribute no prefrontal-component nucleus ----------------------
    ("summarised each donor as pseudobulk",
     "We profiled single nuclei from the prefrontal cortex of 516 ROSMAP donors",
     "We profiled single nuclei from the brains of 516 ROSMAP donors, prefrontal cortex being "
     "the only region sampled in 450 of them"),

    # ---- Results: VGF against the ordering the paper reports, not a single seed -----------------
    ("It had been named the top causal regulator",
     "correlating with the removal ordering at Spearman 0.0471 across the sixteen cell types "
     "present in the median donor, at p 0.8626. The CGE interneuron population sits fourteenth "
     "of those sixteen on removal",
     "correlating with the removal ordering at Spearman 0.2941 across the sixteen cell types "
     "present in the median donor, at p 0.2688. The CGE interneuron population sits sixth of "
     "those sixteen on removal"),

    # ---- Discussion: "that follow" names work that is not in the paper --------------------------
    ("What this study adds is a pair of estimates",
     "The tests that follow are a rebuild",
     "The tests this leaves open are a rebuild"),

    # ---- Methods: name the tier, because the shipped table reports a different one --------------
    ("Purity below is measured in SEA-AD",
     "the multiregion component agreeing with its own annotation for 18.2 percent",
     "the multiregion component agreeing with its own subclass annotation for 18.2 percent"),

    # ---- Methods: three roster sizes were each one too many -------------------------------------
    ("Rebuilding on either cohort's own vocabulary costs no data",
     "ROSMAP's own state annotation at 96 levels, the SEA-AD subclass recode at 15, and the "
     "multiregion resource's subclass and subtype tiers at 35 and 68",
     "ROSMAP's own state annotation at ninety-five levels, the SEA-AD subclass recode at "
     "fifteen, and the multiregion resource's subclass and subtype tiers at thirty-four and "
     "sixty-seven"),

    # ---- Methods: what actually separates the two headline figures ------------------------------
    ("Two accuracy figures are reported",
     "Two accuracy figures are reported and they differ only in how the training epoch was "
     "chosen.",
     "Two accuracy figures are reported and they differ in how the training epoch was chosen "
     "and in how the folds are aggregated."),
    ("Two accuracy figures are reported",
     "Both are reported and labelled wherever they appear, and the difference between them is "
     "the selection premium.",
     "Both are reported and labelled wherever they appear. The ceiling is one seed's five-fold "
     "mean and the deployable figure pools both seeds' out-of-fold predictions, so subtracting "
     "one from the other does not give the selection premium. That premium is measured on a "
     "matched aggregation, the mean over seeds of each seed's five-fold mean, which reaches "
     "0.4676 under the first rule against 0.4215 under the second."),

    # ---- Methods: a fourth regression is reported in the Results --------------------------------
    ("Three regressions were run",
     "Three regressions were run and are reported apart",
     "Four regressions were run and are reported apart"),
    ("regressions were run and are reported apart",
     "and a high value means the profiles are dominated by handling whether or not the target is.",
     "and a high value means the profiles are dominated by handling whether or not the target "
     "is. The fourth repeats that third fit with age, sex and education in place of the nuisance "
     "block, so the two can be read against each other."),

    # ---- Methods: the restricted variant is a component, not a carrier set ----------------------
    ("Removal is applied to every donor at once and the head attends across donors",
     "A restricted variant therefore removes the cell type only from donors carrying at least "
     "one nucleus of it and scores only those donors.",
     "A restricted variant therefore removes the cell type only from the 405 donors contributing "
     "prefrontal cortex alone and scores only those donors."),
    ("Four further checks address the sparse population's pseudobulk row",
     "Whether its cost is carried by the donors who have the cells was tested by restricting "
     "both the removal and the scoring to those donors.",
     "Whether its cost is carried by one component's own donors was tested by restricting both "
     "the removal and the scoring to the 405 contributing prefrontal cortex alone. Whether an "
     "empty row is a labelling artefact rather than tissue was tested by joining the deployed "
     "labels to ROSMAP's own annotation by nucleus barcode, in the donors whose component "
     "retains that annotation, and asking where those donors' native core cells were assigned."),

    # ---- Methods: the two named environment files do not exist ----------------------------------
    ("Analyses ran under Python 3.12.10",
     "in a virtual environment pinned with uv",
     "in a virtual environment built with uv"),
    ("Analyses ran under Python 3.12.10",
     "The environment files that pin every one of these and their dependencies, pyproject.toml "
     "and uv.lock, are in the same repository",
     "The lock file that pins every one of these and their dependencies, "
     "requirements.lock.txt, is in the same repository"),

    # ---- Captions ------------------------------------------------------------------------------
    ("Figure 3 | Single cell-type removal",
     "D) Removal restricted to the donors carrying the cell type, against removal across every "
     "donor.",
     "D) Removal restricted to the donors contributing prefrontal cortex alone, against removal "
     "across every donor."),
    ("Figure 6 | From post-mortem tissue to the living donor",
     "Each panel is the donors carrying its own assay, from 141 to 253.",
     "Each panel is the donors carrying its own assay, from 141 to 253, except G, whose arms are "
     "fitted on their own donor sets and reach 589 in the plasma proteome."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}

    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared; the ledger is value-keyed")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:66]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits)")


if __name__ == "__main__":
    main()
