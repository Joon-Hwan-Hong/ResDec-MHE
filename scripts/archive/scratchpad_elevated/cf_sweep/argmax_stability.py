"""Is the deployed MED/MAX ARGMAX an estimable quantity, or is 7-of-10 reading noise?

THE GAP THIS CLOSES. `score_floor.py` reports "argmax reproduced 7 of 10". That is a COUNT
of a discrete event, and it inherits whatever stability the argmax itself has. If the top
cell type leads the second by less than the per-subject noise, then the DEPLOYED argmax is
not estimable, "the floor reproduced it" is a coin flip, and the 7-of-10 against gene_axis's
2-of-10 could be noise on both sides.

This is EXP-124's instrument applied one level up. There, the consensus LEADER turned out not
to be estimable (P(any tie at the top) 0.5579, P(strict lead) 0.3611), and only the top-3 SET
was reportable. The same question has to be asked here before the floor verdict means anything.

TWO READOUTS, both on the DEPLOYED arm:
  gap/SE   the rank1-minus-rank2 difference in units of the pooled standard error of that
           difference. Below about 2 the ordering at the top is not resolved at this n.
  P(top)   subject bootstrap: resample the 20 subjects with replacement, recompute the
           per-CT means, and record how often the observed winner stays on top. This is the
           quantity "the argmax is MGE" actually claims.

n = 20 SUBJECTS per region, and they are the 10 most-resilient and 10 most-vulnerable, not 20
random donors, so the bootstrap resamples an EXTREME-GROUPS design and its spread is if
anything optimistic about a random-donor cohort.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DEST = ROOT / "outputs/replication/seaad/whole_model/counterfactuals"
REGIONS = ["DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]
N_BOOT = 10000


def _per_subject_medmax(delta: np.ndarray, n_ct: int) -> np.ndarray:
    """[n_subj, n_ct] MED/MAX, kept PRE-subject-average so the noise is measurable."""
    d = np.abs(delta.reshape(delta.shape[0], n_ct, -1))
    return np.median(d, axis=-1) / np.clip(d.max(axis=-1), 1e-30, None)


def main() -> None:
    # TARGET MODE IS A PARAMETER, hardcoded to "relative" until 2026-08-10. See the long note
    # in score_floor.py: pointed at a completed absolute-mode arm, the hardcoded form does not
    # error, it silently re-measures the relative arm and prints numbers that look like a fresh
    # result. Default unchanged so every recorded number reproduces; only the tag is built from
    # the parameter.
    #
    # Usage: argmax_stability.py [--mode relative|absolute]
    argv = sys.argv[1:]
    mode = "relative"
    if argv and argv[0] == "--mode":
        if len(argv) < 2:
            sys.exit("--mode needs a value: relative or absolute")
        mode = argv[1]
    if mode not in ("relative", "absolute"):
        sys.exit(f"unknown --mode {mode!r}: expected 'relative' or 'absolute'")
    print("Is the deployed MED/MAX argmax estimable? n=20 subjects per region")
    print(f"TARGET MODE: {mode}   (every number below is true of THIS mode only)\n")
    print(f"{'region':<8}{'winner':<34}{'gap/SE':>8}{'P(top)':>9}{'runner-up':<34}")
    gaps, ptops = [], []
    for region in REGIONS:
        d = DEST / f"{region}_{mode}"
        with np.load(d / "counterfactual_perturbations_fold0.npz", allow_pickle=True) as z:
            delta = np.asarray(z["delta"], dtype=np.float64)
        cts = json.loads((d / "counterfactuals_fold0.json").read_text())["cell_types"]

        per_subj = _per_subject_medmax(delta, len(cts))
        n = per_subj.shape[0]
        mean_ct = per_subj.mean(axis=0)
        order = np.argsort(-mean_ct)
        i1, i2 = int(order[0]), int(order[1])

        # Paired SE of the rank1-minus-rank2 difference: the two scores share subjects, so
        # the per-subject DIFFERENCE is the right replicate. Treating them as independent
        # would inflate the SE and understate the separation.
        diff = per_subj[:, i1] - per_subj[:, i2]
        se = diff.std(ddof=1) / np.sqrt(n)
        gap_se = float(diff.mean() / se) if se > 0 else float("inf")

        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        boot_means = per_subj[idx].mean(axis=1)          # [N_BOOT, n_ct]
        p_top = float((boot_means.argmax(axis=1) == i1).mean())

        gaps.append(gap_se)
        ptops.append(p_top)
        print(f"{region:<8}{cts[i1]:<34}{gap_se:>8.2f}{p_top:>9.3f}{cts[i2]:<34}")

    print(f"\ngap/SE   median {np.median(gaps):.2f}  min {min(gaps):.2f}  max {max(gaps):.2f}")
    print(f"P(top)   median {np.median(ptops):.3f}  min {min(ptops):.3f}  max {max(ptops):.3f}")
    print(f"\nregions where the winner holds the top in <80% of resamples: "
          f"{sum(1 for p in ptops if p < 0.80)} of {len(ptops)}")
    print("A winner that is not itself estimable makes 'the floor reproduced it' a statement")
    print("about a coin flip, and the reproduction COUNT inherits that instability.")


if __name__ == "__main__":
    main()
