"""Six Methods sentences that describe something other than what the code does.

Each was confirmed by reading the code or the run's own provenance, not from a summary.

1. THE RESIDUAL TARGET IS REFITTED INSIDE EVERY FOLD, AND THE METHODS SAID IT IS NOT.
   `compute_residual_target.py` loops `for fold in range(len(folds))` and refits on that fold's
   training donors; the cache holds `residual_target_fold0.npz` through `fold4` with five distinct
   coefficient vectors (beta_gpath -0.6733, -0.7485, -0.6894, -0.7053, -0.7531). The code is
   STRICTER than the sentence: the manuscript was giving away a leakage guard it actually has.

2. 0.3581 BELONGS TO A FIT THAT DID NOT SHIP. It comes from one in-sample fit on all 516, which is
   consistent with the claim above and not with the cache. The five deployed folds remove 0.3503 to
   0.3531, mean 0.3518, now recorded in `residual_target_variance_removed.json`. It appeared three
   times, in the Results, the Discussion and the Methods.

3. GRADIENT CLIPPING WAS NEVER APPLIED. `scripts/resdec_mhe/training/train.py`, the deployed entry
   point, contains no `gradient_clip` at all; the sibling `scripts/training/train.py:265` does,
   which is why the config key exists. The ledger certified the claim green because it sources from
   `configs/default.yaml`, a file the deployed trainer never reads. The clause is removed rather
   than corrected, since there is nothing to correct it to.

4. THE PARAMETER COUNT DOUBLE-COUNTS AN ALIASED MODULE. `_make_npt_tabm` returns `npt, tabm` where
   `tabm = TabMWrapper(submodule=npt, ...)`, so `stage_1_npt` and `stage_1_tabm.submodule` are the
   same object and the state dict lists it twice. Measured on the deployed checkpoint: the
   state-dict sum is 2,658,965, the fifteen aliased keys account for 33,496, and distinct storage
   is 2,625,469.

5. ATTRIBUTION IS OF THE RESIDUAL, NOT THE COMPOSITE. The wrapper returns `head_out["prediction"]`,
   which `resdec_mhe_head.py:202-205` documents as "the residual sum of present stages ... trained
   against y - yhat_tabpfn". The TabPFN base is outside the attributed function by construction, so
   every gene list is an attribution of the neural correction.

6. THE 4,000 VARIABLE GENES WERE NOT SELECTED PER POPULATION. `run_full_pipeline.sh:124-125` passes
   `--hvg-flavor seurat_v3 --hvg-subsample 1000000`, and the stage-1 log records "HVG selection
   (seurat_v3) on 1,000,000-cell subsample: 4,000 genes". That path takes a uniform random
   subsample with no cell-type blocking. The sentence's stated rationale, that a gene variable only
   in a rare population still enters, is the exact property the deployed method lacks, and
   "dispersion" is the statistic of a different flavour.

NOT FIXED HERE AND ESCALATED INSTEAD: the Methods says DESeq2 ran "on counts", and
`de_resilient_vs_vulnerable_deseq2/provenance.json` records `input_scale = log1p` while
`de_resilience.py:245` rounds that to integers. Choosing between re-running, withdrawing the arm
and disclosing the input is not mine to make, and a re-run is 276 minutes by that file's own record.

RUN: .venv/bin/python scripts/audit/apply_methods_vs_code.py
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
VAR = "outputs/canonical/cogn_residual/residual_target_variance_removed.json"

NEW_SOURCES = {
    "0.3503": {"artifact": VAR, "key": ["min"],
               "note": "least variance any deployed fold's resilience target removes"},
    "0.3531": {"artifact": VAR, "key": ["max"],
               "note": "most variance any deployed fold's resilience target removes"},
    "2625469": {"artifact": "docs/manuscript/derived_numbers.json",
                "key": ["configuration", "distinct_trainable_parameters", "value"],
                "note": "encoder parameters counted once, with the aliased NPT stage not "
                        "double-counted"},
}

EDITS = [
    # 1 and 2, the Methods definition
    # The pseudobulk definition and the residual definition are different paragraphs.
    ("so the target is never refitted inside a fold",
     "with the coefficient vector fitted on all 516 donors at once, so the target is never "
     "refitted inside a fold. Fitting removed 0.3581 of the variance in the composite,",
     "with the coefficient vector refitted inside each fold on that fold's training donors alone, "
     "so no held-out donor informs its own target. Fitting removed between 0.3503 and 0.3531 of "
     "the variance in the composite across the five folds,"),

    # 2, the Results
    ("The remaining analyses target cognitive resilience",
     "That construction removes 0.3581 of the variance in cognition",
     "That construction removes between 0.3503 and 0.3531 of the variance in cognition across the "
     "five folds"),

    # 2, the Discussion
    ("Five constraints bound what these estimates license",
     "Building the resilience target removed 0.3581 of the variance in cognition (Supplementary "
     "Table 7)",
     "Building the resilience target removed between 0.3503 and 0.3531 of the variance in "
     "cognition"),

    # 3, the clipping claim
    ("Training minimised mean squared error against the residual target",
     "gradient norms are clipped at 1.0, dropout is 0.1",
     "dropout is 0.1"),

    # 4, the parameter count
    ("Training minimised mean squared error against the residual target",
     "The encoder carries 2,658,965 parameters",
     "The encoder carries 2,625,469 parameters"),

    # 5, what attribution attributes
    ("Attribution used integrated gradients",
     "over the composite prediction, computed per donor and per fold",
     "over the residual the encoder predicts, with the tabular base outside the attributed "
     "function by construction, computed per donor and per fold"),

    # 6, how the panel was selected
    ("The two components were concatenated into one expression object",
     "The 4,000 most variable were then selected inside each annotated population, by the "
     "dispersion of within-population expression against a fitted mean-variance trend, so a gene "
     "variable only in a rare population still enters.",
     "The 4,000 most variable were then selected across a one-million-nucleus subsample of the "
     "merged object, ranked by normalised variance against a fitted mean-variance trend, without "
     "blocking on cell type."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}

    # The distinct count has no artifact yet; derived_numbers is where configuration facts live.
    dn = ROOT / "docs/manuscript/derived_numbers.json"
    was[dn] = dn.read_bytes()
    d = json.loads(dn.read_text())
    d.setdefault("configuration", {})["distinct_trainable_parameters"] = {
        "value": 2625469,
        "how": "state_dict entries of outputs/canonical/p5_canonical_seed42/fold0 best checkpoint, "
               "counted once per distinct storage",
        "note": "the plain state_dict sum is 2658965; stage_1_tabm.submodule aliases stage_1_npt, "
                "so fifteen keys worth 33496 parameters are listed twice",
    }
    dn.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")

    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared; the ledger is value-keyed")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        v = subprocess.run([sys.executable, str(ROOT / "scripts/audit/verify_provenance_index.py")],
                           capture_output=True, text=True, cwd=ROOT)
        if v.returncode != 0:
            raise RuntimeError(f"provenance verification failed:\n{v.stdout[-1200:]}")
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout[-1500:]}")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {old[:62]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger, derived numbers and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits)")


if __name__ == "__main__":
    main()
