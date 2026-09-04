"""Measure dead space and ink coverage on each rendered plate.

WHY MEASURE. A plate looks fine at thumbnail size and wastes an inch of white in the middle at
full size. The largest all-white band is the number that catches it, and the ink bounding box
catches a plate that is simply bigger than its content.

RUN: .venv/bin/python scripts/manuscript/figures/audit_plates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/canonical/manuscript_figures"
DPI = 600


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Longest run of True, returned as (length, start index)."""
    best = cur = start = best_start = 0
    for i, v in enumerate(mask):
        if v:
            cur = cur + 1 if cur else 1
            if cur == 1:
                start = i
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def audit(path: Path) -> dict:
    a = np.asarray(Image.open(path).convert("L"))
    ink = a < 248
    rows, cols = ink.any(axis=1), ink.any(axis=0)
    r = np.where(rows)[0]
    c = np.where(cols)[0]
    band_h, band_h_at = longest_run(~rows[r.min():r.max() + 1])
    band_w, band_w_at = longest_run(~cols[c.min():c.max() + 1])
    return {
        "plate_in": (a.shape[1] / DPI, a.shape[0] / DPI),
        "margin_in": (c.min() / DPI, (a.shape[1] - 1 - c.max()) / DPI,
                      r.min() / DPI, (a.shape[0] - 1 - r.max()) / DPI),
        "coverage": float(ink.mean()),
        "widest_empty_band_in": (band_w / DPI, band_h / DPI),
        "band_at_in": ((c.min() + band_w_at) / DPI, (r.min() + band_h_at) / DPI),
    }


def main() -> None:
    print(f"{'figure':<10} {'plate w x h':>14} {'margins l/r/t/b':>26} {'ink':>7} "
          f"{'widest empty band w x h':>26}")
    worst = []
    for n in range(1, 7):
        p = OUT / f"figure{n}.png"
        if not p.exists():
            print(f"figure{n}: not rendered")
            continue
        d = audit(p)
        m = d["margin_in"]
        b = d["widest_empty_band_in"]
        print(f"figure{n:<4}{'':<4}{d['plate_in'][0]:6.2f} x{d['plate_in'][1]:6.2f}  "
              f"{m[0]:5.2f} {m[1]:5.2f} {m[2]:5.2f} {m[3]:5.2f}      "
              f"{d['coverage']*100:5.2f}%   {b[0]:5.2f} x{b[1]:5.2f} "
              f"at ({d['band_at_in'][0]:.2f}, {d['band_at_in'][1]:.2f})")
        if max(b) > 0.55 or max(m) > 0.30:
            worst.append((n, d))
    if worst:
        print("\nplates with a band over 0.55 in or a margin over 0.30 in:")
        for n, d in worst:
            print(f"  figure{n}: band {d['widest_empty_band_in'][0]:.2f} x "
                  f"{d['widest_empty_band_in'][1]:.2f} in, margins {d['margin_in']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
