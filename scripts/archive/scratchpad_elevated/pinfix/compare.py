#!/usr/bin/env python
"""Compare one grid invocation's committed npz against its scratch re-run, exactly.

Pinning is a host allocation attribute, so a re-run with the pin_memory fix must agree
with the existing artifact bit for bit. Reports array_equal plus max|diff| per array.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path("/host/milan/tank/Joon/proj_ml_snrna")


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return "shape mismatch"
    if not np.issubdtype(a.dtype, np.number):
        return "n/a (non-numeric)"
    return f"{np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))):.6e}"


def main(argv: list[str]) -> int:
    old_dir, new_dir = Path(argv[1]), Path(argv[2])
    old = np.load(old_dir / "composite_attributions.npz", allow_pickle=True)
    new = np.load(new_dir / "composite_attributions.npz", allow_pickle=True)
    print(f"OLD {old_dir}")
    print(f"NEW {new_dir}")
    print(f"keys old={sorted(old.files)} new={sorted(new.files)}")
    ok = sorted(old.files) == sorted(new.files)
    for key in sorted(old.files):
        a, b = old[key], new[key]
        equal = bool(np.array_equal(a, b))
        ok &= equal
        print(
            f"  {key:24s} shape_old={a.shape} shape_new={b.shape} dtype={a.dtype} "
            f"array_equal={equal} max_abs_diff={_max_abs_diff(a, b)}"
        )
    print("VERDICT:", "EXACTLY EQUAL" if ok else "DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
