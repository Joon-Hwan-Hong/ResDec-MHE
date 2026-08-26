# Producers of registered experiments, elevated out of `.scratchpad/`

**These scripts produced results that are cited in the record, and none of them was under version
control.** `.scratchpad/` is gitignored, so the code behind registered experiments could not be
recovered from git at all. That is a stronger problem than the artifacts being fragile, and it is why
these were copied here on 2026-08-25 (EXP-291).

**What is here.** Of 320 `.py` files under `.scratchpad/`, **89 are cited by filename** in
`docs/MASTER-INFO.md`, `docs/results/` or the decision log. Ten were dropped as byte-identical
duplicates of tracked scripts or as `ruff_head`/`lintbase` working copies, which are lint baselines
rather than producers. Two more were dropped because a tracked namesake supersedes them: the scratchpad
copies of `serum_predicts_brain_proteins.py` and `metabolon_pathways_v2.py` use a relative
`Path(".scratchpad/...")` where the tracked versions use `ROOT / ".scratchpad/..."`, so the tracked ones
are the later fix. **77 remain, and they exist nowhere else.**

**These are COPIES and the originals are untouched.** Nothing was moved, so no path reference and no
in-flight job breaks. The originals under `.scratchpad/` are still what ran.

**They are preserved AS THEY RAN, not cleaned up.** Several write their outputs to
`.scratchpad/modalities/`, which is the separate problem recorded in EXP-282 and still an open operator
decision; those outputs are preserved at `outputs/canonical/modalities_snapshot/`. Editing these copies
to write elsewhere would make them no longer the code that produced the registered numbers, which is
the one property that makes keeping them worthwhile.

**Manifest**: `MANIFEST.json` lists each script with the documents that cite it.
