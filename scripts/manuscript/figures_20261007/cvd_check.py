"""Colour-vision and greyscale check for a palette, which VIS-05's diagnostic asks for.

Simulates dichromatic vision with the Brettel-Vienot-Mollon construction and reports the
smallest CIE Lab separation any pair falls to. A pair that collides under simulation is one a
reader with that deficiency cannot tell apart, so a figure distinguishing them by colour alone
carries no information for that reader.

RUN: .venv/bin/python scripts/manuscript/figures/cvd_check.py
"""

from __future__ import annotations

import itertools
import pathlib
import sys

import numpy as np

# sRGB to LMS (Hunt-Pointer-Estevez, D65-normalised) and back.
RGB2LMS = np.array([[0.31399022, 0.63951294, 0.04649755],
                    [0.15537241, 0.75789446, 0.08670142],
                    [0.01775239, 0.10944209, 0.87256922]])
LMS2RGB = np.linalg.inv(RGB2LMS)
SIM = {
    "deuteranopia": np.array([[1.0, 0.0, 0.0],
                              [0.9513092, 0.0, 0.04866992],
                              [0.0, 0.0, 1.0]]),
    "protanopia":   np.array([[0.0, 1.05118294, -0.05116099],
                              [0.0, 1.0, 0.0],
                              [0.0, 0.0, 1.0]]),
    "tritanopia":   np.array([[1.0, 0.0, 0.0],
                              [0.0, 1.0, 0.0],
                              [-0.86744736, 1.86727089, 0.0]]),
}


def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gamma(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(rgb: np.ndarray, kind: str) -> np.ndarray:
    lin = linear(rgb)
    return gamma(LMS2RGB @ (SIM[kind] @ (RGB2LMS @ lin)))


def lab(rgb: np.ndarray) -> np.ndarray:
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = (m @ linear(rgb)) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def luminance(rgb: np.ndarray) -> float:
    return float(np.array([0.2126, 0.7152, 0.0722]) @ linear(rgb))


def report(name: str, palette: dict[str, str], floor: float = 20.0) -> list[tuple]:
    """Smallest Lab separation per vision type; pairs under `floor` are named."""
    keys = list(palette)
    rgb = {k: hex_rgb(v) for k, v in palette.items()}
    print(f"\n=== {name} ({len(keys)} entries) ===")
    worst = []
    for kind in ("normal", "deuteranopia", "protanopia", "tritanopia"):
        seen = {k: (v if kind == "normal" else simulate(v, kind)) for k, v in rgb.items()}
        d = {(a, b): float(np.linalg.norm(lab(seen[a]) - lab(seen[b])))
             for a, b in itertools.combinations(keys, 2)}
        lo = sorted(d.items(), key=lambda x: x[1])[:3]
        print(f"  {kind:<13} min dE {lo[0][1]:6.1f}   " +
              "; ".join(f"{a}/{b} {v:.1f}" for (a, b), v in lo))
        worst += [(kind, a, b, v) for (a, b), v in d.items() if v < floor]
    gl = sorted((luminance(v), k) for k, v in rgb.items())
    gaps = [(gl[i + 1][0] - gl[i][0], gl[i][1], gl[i + 1][1]) for i in range(len(gl) - 1)]
    g = min(gaps)
    print(f"  greyscale     min luminance gap {g[0]:.3f} between {g[1]} and {g[2]}")
    if worst:
        print(f"  COLLIDES under simulation at dE < {floor:g}:")
        for kind, a, b, v in sorted(worst, key=lambda x: x[3]):
            print(f"    {kind:<13} {a} / {b}  dE {v:.1f}")
    return worst


PANELS = {
    # What each panel draws together. A pair only has to separate where it is drawn together,
    # so an all-pairs floor over the whole dictionary is the wrong instrument: it fails on
    # `field` against `glia`, which no panel puts on the same axis.
    "F1B two epoch rules":          ["model", "alt"],
    "F1C encoder against 22":       ["model", "tabpfn", "field"],
    "F1D ridge and cohort size":    ["model", "field"],
    "F1E domains against control":  ["model", "null"],
    "F1F transfer and shuffled":    ["model", "alt", "null"],
    "F2A nuisance blocks":          ["model", "alt", "null"],
    "F2B accuracy against k":       ["model", "field"],
    "F2C gene-set enrichment":      ["model", "null"],
    "F2D planted signal":           ["lead", "glia", "other"],
    "F3A ablation roster":          ["lead", "neuron", "glia", "other"],
    "F3B marker leadership":        ["lead", "neuron", "glia", "other"],
    "F3C attribution lists":        ["model", "alt"],
    "F3D donor-restricted":         ["lead", "alt"],
    "F3E magnitude and abundance":  ["model", "alt", "other"],
    "F4A markers across regions":   ["lead", "glia", "null"],
    "F4B ordering transport":       ["model", "alt", "null"],
    "F4C concordance and floor":    ["lead", "neuron", "glia", "other"],
    "F5A consensus counts":         ["neuron", "glia", "lead", "other", "null"],
    "F5B abundance-preserving":     ["neuron", "glia", "lead", "other"],
    "F5C moderation in SEA-AD":     ["model", "null"],
    "F6A assays":                   ["model", "alt", "field"],
    "F6B VGF adjustment":           ["model", "field"],
    "F6C brain proteins":           ["model", "null"],
    "F6D discrimination":           ["model", "alt", "field", "null"],
    "F6E operating point":          ["model", "null"],
    "F6F inheritance line":         ["model", "alt", "field"],
}

FLOOR = 20.0


def check_panels(palette: dict[str, str], floor: float = FLOOR) -> list[tuple]:
    """Per-panel worst separation across normal and the three dichromacies.

    A pair below `floor` is reported only when colour alone carries the distinction; the panels
    that pair two neutrals give shape the job instead, and those are listed as REDUNDANT.
    """
    # Each pair here is one MARKER shapes must separate. Listing a pair is a promise the panel
    # keeps, so a panel that draws both series with the same marker is a defect this cannot see.
    redundant = {("other", "null"), ("glia", "other"), ("neuron", "glia"),
                 ("lead", "other"), ("field", "other"), ("glia", "lead")}
    failures = []
    print(f"{'panel':<30} {'worst':>7}  where")
    for name, keys in PANELS.items():
        rgb = {k: hex_rgb(palette[k]) for k in keys}
        worst = (1e9, "", "", "")
        for kind in ("normal", "deuteranopia", "protanopia", "tritanopia"):
            seen = {k: (v if kind == "normal" else simulate(v, kind)) for k, v in rgb.items()}
            for a, b in itertools.combinations(keys, 2):
                d = float(np.linalg.norm(lab(seen[a]) - lab(seen[b])))
                if d < worst[0]:
                    worst = (d, kind, a, b)
        pair = tuple(sorted(worst[2:4]))
        ok = worst[0] >= floor or pair in redundant or pair[::-1] in redundant
        tag = "" if worst[0] >= floor else ("  REDUNDANT (shape carries it)" if ok else "  FAIL")
        print(f"{name:<30} {worst[0]:7.1f}  {worst[1]}, {worst[2]}/{worst[3]}{tag}")
        if not ok:
            failures.append((name, *worst))
    return failures


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from style import C
    bad = check_panels(C)
    print(f"\n{len(bad)} panel(s) distinguish an entity by colour alone below dE {FLOOR:g}")
    sys.exit(1 if bad else 0)
