"""Do the two candidate reductions measure the SAME thing, or opposite things?

EXP-125 reports both candidates correlating POSITIVELY with SEA-AD abundance (Gini +0.32
to +0.42, median/max +0.21 to +0.35) where the deployed sum is negative. But Gini and
median/max are INVERSE readouts of the same shape: Gini rises as a block's |delta| becomes
CONCENTRATED in few genes, while median/max rises as it becomes SPREAD (median approaching
max means the genes are alike). Two inverse statistics both tracking abundance in the same
direction is structurally odd, and EXP-125 presents them as a menu of two options ranked by
0.3748 against 0.2819. If they are anti-correlated, that ranking is comparing two different
questions; if they are strongly positively correlated, one of the two names is misleading
about what it measures.

Neither the model nor SEA-AD enters here. This reads the same ROSMAP array EXP-125 read and
correlates the three per-cell-type score vectors against EACH OTHER.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
CF = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals"

# ROSMAP anchor, unchanged: the two files live in DIFFERENT directories there, which is why
# they are named separately rather than derived from one root.
_ROSMAP_PERT = CF / "rosmap_topk/counterfactual_perturbations_fold0.npz"
_ROSMAP_DEPLOYED = CF / "rosmap/counterfactuals_fold0.json"


def _artifacts(argv: list[str]) -> tuple[pathlib.Path, pathlib.Path, str]:
    """(delta sidecar, summary json, label) for one run directory, or the ROSMAP anchor.

    Passing a sweep region directory points BOTH files at it, because a sweep run writes the
    sidecar and the summary side by side. With no argument the ROSMAP anchor is read exactly
    as before, so the numbers this script has already reported stay reproducible.
    """
    if len(argv) > 1:
        d = pathlib.Path(argv[1])
        return (d / "counterfactual_perturbations_fold0.npz",
                d / "counterfactuals_fold0.json",
                d.name)
    return _ROSMAP_PERT, _ROSMAP_DEPLOYED, "rosmap (anchor)"


N_CT, N_GENES = 31, 4785


def _reductions(delta: np.ndarray) -> dict[str, np.ndarray]:
    """Verbatim from scripts/resdec_mhe/whole_model/pretest_seaad_cf_concentration.py.

    Copied rather than imported so this diagnostic cannot silently drift if that producer
    changes, and so the numbers it prints are attributable to the definitions printed here.
    """
    d = np.abs(delta.reshape(delta.shape[0], N_CT, N_GENES))

    def gini(block: np.ndarray) -> np.ndarray:
        s = np.sort(block, axis=-1)
        n = s.shape[-1]
        idx = np.arange(1, n + 1)
        tot = s.sum(axis=-1)
        g = (2.0 * (s * idx).sum(axis=-1)) / (n * np.clip(tot, 1e-30, None)) - (n + 1) / n
        return g.mean(axis=0)

    return {
        "deployed SUM|d|": d.sum(axis=-1).mean(axis=0),
        "GINI within block": gini(d),
        "MEDIAN / MAX": (
            np.median(d, axis=-1) / np.clip(d.max(axis=-1), 1e-30, None)
        ).mean(axis=0),
    }


def main() -> None:
    pert, deployed, label = _artifacts(sys.argv)
    with np.load(pert, allow_pickle=True) as z:
        key = "delta" if "delta" in z.files else z.files[0]
        delta = np.asarray(z[key], dtype=np.float64)
    cts = json.loads(deployed.read_text())["cell_types"]

    reds = _reductions(delta)
    names = list(reds)
    print(f"  ARTIFACT {label}")
    print(f"  pre-reduction array {delta.shape}, {len(cts)} cell types "
          f"(n = 31 SCORES per reduction, one per cell type)\n")

    print("  pairwise Spearman between the three per-cell-type score vectors, n=31:")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rho = spearmanr(reds[a], reds[b]).statistic
            print(f"    {a:<20} vs {b:<20} rho = {rho:+.4f}")

    print("\n  the extremes each reduction names, since a rho does not say WHICH:")
    for name in names:
        v = reds[name]
        order = np.argsort(-v)
        top = ", ".join(f"{cts[j]} ({v[j]:.4g})" for j in order[:3])
        bot = ", ".join(f"{cts[j]} ({v[j]:.4g})" for j in order[-3:])
        print(f"    {name:<20} highest: {top}")
        print(f"    {'':<20} lowest : {bot}")

    # Where the moderation substrate lands. The paper's substrate headline names five cell
    # types (MASTER-INFO headline, EXP-067); the counterfactual arm is only worth running if
    # its reduction can say something about them, so their RANK of 31 under each candidate is
    # the number the design question actually turns on.
    substrate = [
        "Deep-layer intratelencephalic",
        "MGE interneuron",
        "Deep-layer corticothalamic and 6b",
        "Upper-layer intratelencephalic",
        "CGE interneuron",
    ]
    missing = [c for c in substrate if c not in cts]
    if missing:
        raise SystemExit(f"substrate names absent from the artifact roster: {missing}")
    print(f"\n  rank of 31 (1 = highest score) for the five moderation-substrate cell types:")
    print(f"    {'cell type':<36}" + "".join(f"{n:>20}" for n in names))
    for c in substrate:
        row = f"    {c:<36}"
        for name in names:
            v = reds[name]
            order = list(np.argsort(-v))
            row += f"{order.index(cts.index(c)) + 1:>20}"
        print(row)

    # A within-cohort sanity anchor for the sign reading: build a block whose |delta| is
    # deliberately concentrated and one deliberately flat, and confirm each statistic moves
    # the way its name claims. Without this the sign discussion is an argument about
    # definitions rather than a measurement.
    conc = np.zeros((1, 1, N_GENES))
    conc[0, 0, 0] = 1.0
    flat = np.ones((1, 1, N_GENES))
    for label, block in (("concentrated (one gene)", conc), ("flat (all equal)", flat)):
        s = np.sort(block, axis=-1)
        n = s.shape[-1]
        idx = np.arange(1, n + 1)
        g = (2.0 * (s * idx).sum(axis=-1)) / (n * np.clip(s.sum(axis=-1), 1e-30, None)) - (n + 1) / n
        mm = np.median(block, axis=-1) / np.clip(block.max(axis=-1), 1e-30, None)
        print(f"\n  ANCHOR {label:<24} gini = {float(g[0, 0]):+.4f}   median/max = {float(mm[0, 0]):.4f}")


if __name__ == "__main__":
    main()
