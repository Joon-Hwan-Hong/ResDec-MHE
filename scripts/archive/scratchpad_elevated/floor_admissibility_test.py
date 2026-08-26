"""Is `marginal_matched`'s occlusion floor INFLATED by off-manifold model behaviour?

#422 asks which structural floor is admissible for a ZEROING perturbation. The two
disagree maximally: base Deep-layer corticothalamic and 6b has `input_driven` +0.4586
(rank 1 of 31) under `gene_axis` and -0.1136 (rank 31 of 31) under `marginal_matched`,
and under `marginal_matched` that cell type's FLOOR (0.8592) exceeds its OBSERVED value
(0.7457).

THE ARGUMENT UNDER TEST, and it must not be settled by which answer it gives.
`gene_axis` permutes within a row, preserving its value multiset, so the shuffled input
stays on the non-negative log1p manifold the encoder was trained on. `marginal_matched`
redraws Gaussian at matched moments and LEAVES that manifold. EXP-086 measured what the
model does off-manifold: its input gradients concentrate on coordinates that are
structurally zero, i.e. its behaviour there is unconstrained by training. An occlusion
score computed on unconstrained-behaviour inputs can be arbitrarily large, which would
INFLATE the floor rather than measure a null.

THE PREDICTION THAT FOLLOWS, which is what makes this a test rather than a preference:
if the inflation comes from going off-manifold, it should scale with HOW FAR the redraw
goes off-manifold. A Gaussian at matched moments produces negative values in proportion
to sd/mean, so cell types with a high coefficient of variation should be inflated most.

PRE-REGISTERED, before looking:
  * If corr(inflation, negative-mass proxy) is strongly POSITIVE, the mechanism is
    confirmed and `gene_axis` is the admissible floor on principle.
  * If it is absent or negative, the argument is WRONG and `marginal_matched` cannot be
    dismissed this way, whatever that does to our headline.

The `gene_axis` floor is measured as a control on the same axis: it stays on-manifold, so
its inflation should NOT show the same dependence.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SF = ROOT / "outputs/canonical/interpretability/whole_model/structural_floor/structural_floor.json"
PRECOMP = ROOT / "data/precomputed"
N_DONORS = 120


def per_ct_moments(n_ct: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell-type mean and sd over genes, averaged across donors."""
    mean_acc = np.zeros(n_ct)
    sd_acc = np.zeros(n_ct)
    used = 0
    for path in sorted(PRECOMP.glob("*.pt"))[:N_DONORS]:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        pb = obj["pseudobulk"] if isinstance(obj, dict) else obj
        pb = np.asarray(pb, dtype=np.float64).reshape(n_ct, -1)
        mean_acc += pb.mean(axis=1)
        sd_acc += pb.std(axis=1)
        used += 1
    return mean_acc / used, sd_acc / used


def main() -> int:
    d = json.loads(SF.read_text())
    cts = d["cell_types"]
    n_ct = len(cts)
    obs = np.array(d["observed"]["per_ct_importance"]["base"], dtype=float)
    mean, sd = per_ct_moments(n_ct)

    # A Gaussian N(mu, sd) puts mass below zero in proportion to how large sd is
    # relative to mu. The coefficient of variation is the natural proxy, and the exact
    # normal tail Phi(-mu/sd) is the quantity itself.
    from scipy.stats import norm
    cv = np.where(mean > 0, sd / np.maximum(mean, 1e-12), np.nan)
    neg_mass = norm.cdf(-mean / np.maximum(sd, 1e-12))

    print(f"n_cell_types={n_ct}  donors for moments={N_DONORS}")
    print(f"negative-mass proxy: min {np.nanmin(neg_mass):.4f} "
          f"median {np.nanmedian(neg_mass):.4f} max {np.nanmax(neg_mass):.4f}")
    print()

    for kind in ("marginal_matched", "gene_axis"):
        floor = np.array(
            d["structural_floor"][kind]["per_ct_importance"]["base"], dtype=float
        )
        inflation = floor - obs
        print(f"=== {kind}: inflation = floor - observed (base target) ===")
        print(f"    inflation: median {np.median(inflation):+.4f}  "
              f"n_positive {int((inflation > 0).sum())}/{n_ct}")
        for label, cov in (("negative-mass Phi(-mu/sd)", neg_mass),
                           ("coefficient of variation", cv),
                           ("mean expression", mean)):
            ok = np.isfinite(cov) & np.isfinite(inflation)
            rho, p = spearmanr(inflation[ok], cov[ok])
            print(f"    vs {label:<26} rho {rho:+.4f}  p {p:.3g}  n {int(ok.sum())}")
        print()

    # The decisive cell type, reported alongside so the numbers are not abstract.
    k = cts.index("Deep-layer corticothalamic and 6b")
    print("Deep-layer corticothalamic and 6b:")
    print(f"    observed {obs[k]:.4f}")
    for kind in ("gene_axis", "marginal_matched"):
        f = d["structural_floor"][kind]["per_ct_importance"]["base"][k]
        print(f"    {kind:<18} floor {f:.4f}  inflation {f - obs[k]:+.4f}")
    print(f"    mean {mean[k]:.4f}  sd {sd[k]:.4f}  cv {cv[k]:.3f}  "
          f"neg_mass {neg_mass[k]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
