"""#413: would a CONCENTRATION reduction's SEA-AD headline also be predetermined by abundance?

`probe_scale_free.py` found that two shape statistics (Gini of |delta| within a block,
and median/max) roughly halve the abundance confound IN ROSMAP, at the cost of flipping
the sign, which makes them a different estimand rather than a cleaned version of the same
one. #413's exit condition then asks for a scientific argument about whether
concentration-of-displacement is a question worth asking, and only AFTER that argument
does it order the SEA-AD pre-test.

That ordering is backwards and this script inverts it. EXP-103 parked the whole sweep by
showing the DEPLOYED reduction's SEA-AD headline was predetermined by abundance
(rho -0.8194) BEFORE spending 90 GPU-hours. The same one-command test applies to the
candidate reductions, and it can settle the design question without anyone arguing it: if
concentration is ALSO predetermined out-of-cohort, there is nothing to argue about.

The test is EXP-103's shape exactly: score the ROSMAP counterfactual array under each
reduction, then correlate that per-cell-type vector against each SEA-AD region's own
per-cell-type abundance. It is a transportability pre-test, not a within-cohort one, and
it costs no GPU.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[3]
CF = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals"
PERT = CF / "rosmap_topk/counterfactual_perturbations_fold0.npz"
DEPLOYED = CF / "rosmap/counterfactuals_fold0.json"
PROFILE = (
    ROOT
    / "outputs/canonical/interpretability/whole_model/data_profile_transport"
    / "data_profile_transport.json"
)

N_CT, N_GENES = 31, 4785


def _reductions(delta: np.ndarray) -> dict[str, np.ndarray]:
    """Per-cell-type scores under each candidate reduction.

    ``delta`` is ``[n_subj, 148335]`` over the feature-set-"A" C-order flatten, so it
    reshapes to ``[n_subj, 31, 4785]`` and every reduction runs within a cell-type block.
    """
    d = np.abs(delta.reshape(delta.shape[0], N_CT, N_GENES))

    def gini(block: np.ndarray) -> np.ndarray:
        # Within-block Gini of |delta|, averaged over subjects. Sorting is per block.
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
    with np.load(PERT, allow_pickle=True) as z:
        key = "delta" if "delta" in z.files else z.files[0]
        delta = np.asarray(z[key], dtype=np.float64)
    cts = json.loads(DEPLOYED.read_text())["cell_types"]
    prof = json.loads(PROFILE.read_text())["results"]["cell_abundance"]
    regions = json.loads(PROFILE.read_text())["regions"]

    reds = _reductions(delta)
    print(f"  pre-reduction array {delta.shape}, {len(cts)} cell types, "
          f"{len(regions)} SEA-AD regions\n")

    header = f"{'reduction':<22}" + "".join(f"{r:>7}" for r in regions) + f"{'mean|rho|':>11}"
    print(header)
    verdict: dict[str, float] = {}
    for name, vec in reds.items():
        rhos = []
        for r in regions:
            ab = np.array([prof["region_profiles"][r][c] for c in cts], dtype=float)
            rhos.append(spearmanr(vec, ab).statistic)
        verdict[name] = float(np.mean(np.abs(rhos)))
        print(f"{name:<22}" + "".join(f"{x:>7.2f}" for x in rhos)
              + f"{verdict[name]:>11.4f}")

    print("\n  READ: EXP-103 parked the sweep at mean|rho| = 0.8194 for the deployed")
    print("  reduction. A candidate is only worth a design argument if its SEA-AD")
    print("  headline is NOT predetermined the same way.")
    out = ROOT / "outputs/canonical/interpretability/whole_model/cf_concentration_pretest/pretest_seaad_concentration.json"
    out.write_text(json.dumps(verdict, indent=2))
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
