"""The MEASURED coupling between attribution magnitude and expression, for any attribution run.

WHY THIS EXISTS SEPARATELY FROM THE BOUND. `baseline_decoupling_bound.py` bounds the achievable
decoupling from the INPUT term alone, with no model and no gradients. That is cheap and it correctly
predicted that a donor-mean baseline would not clear the gate. **But a bound is an argument, and the
goal's success criterion is a measurement on the FULL attribution.** This computes that number from a
completed attribution run, so the zero-baseline and donor-mean arms can be compared like for like.

THE STATISTIC IS THE ONE ALREADY ON RECORD: Spearman(mean |attribution|, mean expression) over the
non-degenerate gene x cell-type pairs, which is +0.9410 / +0.9242 / +0.9576 for the three deployed
zero-baseline arms. The pre-declared gate (D629) is |rho| < 0.40, with 0.40 to 0.70 partial and above
0.70 a failure.

BOTH ARMS ARE READ THE SAME WAY, from `composite_attributions.npz`, and the pairs are restricted
identically, so the only thing that differs between the two numbers is the baseline.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch, glob
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
GATE = 0.40


def mean_expression() -> np.ndarray:
    xs = [torch.load(f, map_location="cpu", weights_only=False)["pseudobulk"].numpy()
          for f in sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))]
    return np.stack(xs).mean(0).ravel()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="directory holding composite_attributions.npz")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    f = Path(a.run_dir) / "composite_attributions.npz"
    if not f.exists():
        raise SystemExit(f"no composite_attributions.npz under {a.run_dir}")
    z = np.load(f, allow_pickle=True)
    attr = np.asarray(z["attributions"], dtype=np.float64)     # [subjects, n_ct, n_genes]
    print(f"{a.label or a.run_dir}: attributions {attr.shape}", flush=True)
    mabs = np.abs(attr).mean(0).ravel()
    me = mean_expression()
    if mabs.size != me.size:
        raise SystemExit(f"shape mismatch: attributions give {mabs.size} pairs, expression {me.size}")
    keep = me > 0
    r = stats.spearmanr(mabs[keep], me[keep])
    band = ("CLEARS" if abs(r.statistic) < GATE
            else "PARTIAL" if abs(r.statistic) < 0.70 else "FAILS")
    print(f"  pairs scored: {int(keep.sum())} of {me.size}")
    print(f"  Spearman(mean |attribution|, mean expression) = {r.statistic:+.4f}  p {r.pvalue:.3g}")
    print(f"  pre-declared gate |rho| < {GATE}  ->  {band}")
    out = Path(a.run_dir) / "attribution_coupling_measured.json"
    out.write_text(json.dumps({"run_dir": str(a.run_dir), "label": a.label,
                               "n_pairs": int(keep.sum()), "spearman": float(r.statistic),
                               "p": float(r.pvalue), "gate": GATE, "band": band,
                               "reference_zero_baseline": [0.9410, 0.9242, 0.9576]}, indent=2))
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
