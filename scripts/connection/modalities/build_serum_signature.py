"""Build the per-fold serum signature the auxiliary blood head is supervised on.

WHAT THE SIGNATURE IS AND WHY IT IS NOT THE RAW PANEL. 1,565 metabolites against 253 donors is wider
than the encoder's whole donor representation, so supervising on the raw panel would make the
auxiliary task dominate. The signature is the first k principal components of the QC'd serum matrix,
which keeps the panel's dominant structure at a width the head can carry.

THE FIT IS PER FOLD AND TRAINING-ONLY, and that is not a formality. The principal components are a
function of the donors they are fitted on. Fitting them once over everybody would let the
representation the encoder is trained toward carry information about the fold's held-out donors, and
the transport experiment this exists to score would then be measuring a leak.

PREPROCESSING IS THE DEPLOYED SERUM PIPELINE, reused rather than retyped: below-detection values to
half the training minimum, log, training-only quality control on detection rate and variance. That
is the pipeline behind the published r 0.3897, so the head is supervised on the same object the blood
arm predicts from.

DONORS WITHOUT SERUM GET A MASK, NOT A FILLED ROW. 253 of the 516 carry a metabolome. Their signature
is written as zeros with `has_serum = False`, and the loss selects on that mask rather than weighting
by it, so a donor without a draw contributes exactly zero gradient. `src/training/blood_auxiliary.py`
carries that property and `tests/unit/training/test_blood_auxiliary.py` asserts it.

RUN: .venv/bin/python -u scripts/connection/modalities/build_serum_signature.py --k 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import load  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

SPLITS = ROOT / "outputs/splits.json"
OUT = ROOT / "outputs/canonical/serum_signature_per_fold.npz"
REPORT = ROOT / "outputs/canonical/serum_signature_per_fold.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8, help="signature width, the number of components")
    args = ap.parse_args()

    frame, feat, dolog = load("metabolon")
    have = set(frame.index.astype(str))
    splits = load_splits(str(SPLITS))
    donors = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    print(f"model cohort: {len(donors)} donors, {len(have & set(donors))} with a serum metabolome")

    n_folds = len(splits["folds"])
    sig = np.zeros((n_folds, len(donors), args.k), dtype=np.float32)
    has = np.zeros((n_folds, len(donors)), dtype=bool)
    pos = {d: i for i, d in enumerate(donors)}
    report = {
        "what": "per-fold serum signature for the auxiliary blood head",
        "k": args.k,
        "why_per_fold": "the components are a function of the donors they are fitted on, so fitting "
                        "once over everybody would leak the held-out fold into the representation "
                        "the encoder is trained toward",
        "preprocessing": "the deployed serum pipeline, imported not retyped: half-min below "
                         "detection from training donors, log, training-only QC",
        "missing_donors": "written as zeros with has_serum False; the loss SELECTS on the mask "
                          "rather than weighting by it, so they contribute exactly zero gradient",
        "folds": [],
    }

    for f, fold in enumerate(splits["folds"]):
        tr = [d for d in fold["train"] if d in have]
        te = [d for d in fold["val"] if d in have]
        if len(tr) <= args.k:
            raise RuntimeError(f"fold {f} has {len(tr)} training donors with serum against k="
                               f"{args.k}; a signature wider than the donors fitting it is not "
                               f"estimable.")
        Ltr, Lte, _mask = prepared(frame, feat, dolog, tr, te)
        mu, sd = Ltr.mean(0), Ltr.std(0)
        sd = np.where(sd == 0, 1.0, sd)
        pca = PCA(n_components=args.k, random_state=0).fit((Ltr - mu) / sd)
        for ids, block in ((tr, Ltr), (te, Lte)):
            z = pca.transform((block - mu) / sd)
            for d, row in zip(ids, z):
                sig[f, pos[d]] = row
                has[f, pos[d]] = True
        # One scale for the head to learn against, taken from the TRAINING projection only. The
        # constants are gathered by donor id, not by position: `sig[f][has[f]]` returns rows in
        # donor-id order, which has nothing to do with the split, so slicing its first `len(tr)`
        # rows mixes the two sides. It did, and 40 of fold 0's 52 held-out donors were inside the
        # mean and standard deviation the whole fold was then divided by.
        tr_rows = np.array([pos[d] for d in tr])
        c_mu = sig[f, tr_rows].mean(0)
        c_sd = np.where(sig[f, tr_rows].std(0) == 0, 1.0, sig[f, tr_rows].std(0))
        sig[f][has[f]] = (sig[f][has[f]] - c_mu) / c_sd
        row = {"fold": f, "n_train_with_serum": len(tr), "n_val_with_serum": len(te),
               "variance_explained": [round(float(v), 4) for v in pca.explained_variance_ratio_],
               "cumulative": round(float(pca.explained_variance_ratio_.sum()), 4)}
        report["folds"].append(row)
        print(f"  fold {f}: {len(tr)} train / {len(te)} val with serum, "
              f"{row['cumulative']:.1%} of the panel's variance in {args.k} components")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, signature=sig, has_serum=has,
             subject_ids=np.array(donors, dtype=object), k=args.k)
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}  {sig.shape}")
    print(f"[WROTE] {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
