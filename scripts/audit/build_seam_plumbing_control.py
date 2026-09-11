"""A block that carries the target by construction, to ask whether this seam can pass ANYTHING.

WHY THIS EXISTS AND WHAT IT IS NOT. Six ante-mortem seams have returned bounded nulls, and EXP-408
added a post-mortem panel measured to add to the model, which behaved the same way at two of them.
Every one of those readings assumes the seam COULD have converted a signal into accuracy. A reviewer
is entitled to answer that this architecture cannot use a side block at all, which would make six
nulls a statement about the model rather than about any measurement.

THIS IS A PLUMBING CHECK AND NEVER A RESULT ABOUT BLOOD. The block is the donor's own target, which
the model is not supposed to see, written into the first component slot of the rung-1 layout. If
accuracy rises, the seam can carry information to the prediction and every bounded null at it is
about what was offered. If accuracy does not rise, the seam is inert and six nulls mean far less
than they appear to.

WHAT IS HELD FIXED. The donor set, the missingness bits, the platform layout, the block width and
every training setting. Only the numbers in the component slots change, so the contrast against the
real arm is the content of the block.

RUN: .venv/bin/python scripts/audit/build_seam_plumbing_control.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SRC = ROOT / "outputs/canonical/antemortem_stacked_key_per_fold.npz"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/seam_plumbing_control_per_fold.npz"


def main() -> None:
    z = np.load(SRC, allow_pickle=True)
    sig = np.asarray(z["signature"]).copy()
    ids = [str(s) for s in np.asarray(z["subject_ids"])]
    n_folds = sig.shape[0]
    slices = np.asarray(z["component_slices"])

    filled = 0
    for f in range(n_folds):
        t = np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)
        tmap = {str(s): float(v) for s, v in zip(t["subject_ids"], np.asarray(t["target"], float))}
        col = np.array([tmap.get(s, np.nan) for s in ids], float)
        good = np.isfinite(col)
        # standardise so the block enters on the scale the real components use
        col = (col - np.nanmean(col[good])) / np.nanstd(col[good])
        for p, (lo, hi) in enumerate(slices):
            block = sig[f, :, lo:hi]
            block[:] = np.nan
            block[good, 0] = col[good]
            sig[f, :, lo:hi] = block
        filled += int(good.sum())
    print(f"wrote the fold's own target into every platform's component slot, "
          f"{filled / n_folds:.0f} donors per fold on average")

    payload = {k: np.asarray(z[k]) for k in z.files}
    payload["signature"] = sig.astype(np.float32)
    np.savez_compressed(OUT, **payload)
    print(f"[WROTE] {OUT}  signature {sig.shape}")
    print("This block is a PLUMBING CONTROL. It contains the outcome and must never be reported as "
          "an ante-mortem arm.")


if __name__ == "__main__":
    main()
