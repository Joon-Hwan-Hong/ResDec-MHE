"""Can a donor-mean baseline decouple attribution magnitude from abundance? Answered with NO GPU.

WHY THIS RUNS BEFORE THE EXPENSIVE FIX. Priority 1 of the current goal replaces Integrated Gradients'
zero baseline with the donor-mean pseudobulk, then re-runs the whole gradient trio to see whether
Spearman(mean |attribution|, mean expression) falls below the pre-declared gate of |rho| 0.40 from its
current +0.94. That re-run costs GPU hours. **Most of the answer is available from the pseudobulk alone.**

THE ARGUMENT. Integrated Gradients attributes `(x - baseline) * integral(gradient)`. The magnitude is a
product of an INPUT term and a GRADIENT term, and only the input term is affected by the baseline:

    zero baseline        input term = |x - 0|      = x            identically mean expression
    donor-mean baseline  input term = |x - xbar|   = a deviation  a mean absolute deviation

So the input term's own rank correlation with mean expression is **1.0 by construction** under the
current baseline. That is the mechanism behind the observed +0.9410 / +0.9242 / +0.9576, with the
gradient term accounting for the small shortfall from 1.0.

Under the donor-mean baseline the input term becomes the mean absolute deviation across donors. This
script measures its rank correlation with mean expression **over the same non-degenerate pairs**, with
no model and no gradients.

HOW TO READ THE ANSWER, and its one honest limit. This is a bound on the INPUT term, not a prediction of
the final number. The gradient term can push the full attribution's coupling LOWER than this, because
gradients carry no abundance preference of their own. It cannot push it much higher, since the product's
rank order is dominated by whichever factor varies over more orders of magnitude, and expression spans
several. So:

    input-term rho well BELOW the 0.40 gate   the fix is very likely to clear it; run it
    input-term rho between 0.40 and 0.70      plausible but not assured; run it and check
    input-term rho ABOVE 0.70                 the donor-mean baseline alone is NOT the remedy, and a
                                              GPU re-run would be spent confirming a failure

That last branch is the point of running this first.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT = ROOT / "outputs/canonical/interpretability/baseline_decoupling_bound.json"
GATE = 0.40          # pre-declared in D629


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))
    print(f"donors on disk: {len(files)}", flush=True)
    if not files:
        raise SystemExit("no precomputed tensors found")

    rows = []
    for i, f in enumerate(files):
        d = torch.load(f, map_location="cpu", weights_only=False)
        rows.append(d["pseudobulk"].numpy())
        if (i + 1) % 100 == 0:
            print(f"  loaded {i+1}/{len(files)}", flush=True)
    X = np.stack(rows)
    print(f"stacked: {X.shape}, {X.nbytes/1e6:.0f} MB", flush=True)

    mean_expr = X.mean(0)                       # xbar, per gene x cell-type pair
    zero_term = mean_expr                       # |x - 0| averaged over donors IS mean expression
    dmean_term = np.abs(X - mean_expr[None]).mean(0)

    nz = mean_expr.ravel() > 0
    a = mean_expr.ravel()[nz]
    r_zero = float(stats.spearmanr(zero_term.ravel()[nz], a).statistic)
    r_dmean = float(stats.spearmanr(dmean_term.ravel()[nz], a).statistic)

    print(f"\nnon-degenerate pairs (mean expression > 0): {int(nz.sum())} of {mean_expr.size}")
    print("\nINPUT-TERM coupling to mean expression:")
    print(f"  zero baseline        |x - 0|     Spearman {r_zero:+.4f}   (1.0 by construction)")
    print(f"  donor-mean baseline  |x - xbar|  Spearman {r_dmean:+.4f}")

    if r_dmean < GATE:
        verdict = ("CLEARS: the input term alone is already below the pre-declared gate, so the "
                   "donor-mean baseline is very likely to work. Run the GPU fix.")
    elif r_dmean < 0.70:
        verdict = ("PLAUSIBLE: the input term sits between the gate and 0.70. The gradient term may "
                   "carry it under. Run the GPU fix and check.")
    else:
        verdict = ("INSUFFICIENT: the input term alone exceeds 0.70, so a donor-mean baseline does NOT "
                   "break the coupling and a GPU re-run would confirm a failure. A different remedy is "
                   "needed (normalise attribution by input magnitude, or use a method that does not "
                   "multiply by the input).")
    print(f"\n  pre-declared gate |rho| < {GATE} on the FULL attribution")
    print(f"  VERDICT: {verdict}")
    print("\n  BOUND: this is the INPUT term only. The gradient term can lower the full attribution's")
    print("  coupling below this value; it is not expected to raise it materially, because rank order")
    print("  in the product is dominated by the factor spanning more orders of magnitude.")

    # WHICH REMEDY COULD WORK? The donor-mean baseline only shifts the input term; it does not rescale
    # it, and for sparse non-negative count-like data the mean absolute deviation is itself almost
    # perfectly rank-correlated with the mean (the mean-variance relationship). So candidates that
    # RESCALE are swept here on the same pairs. This measures the input term only, exactly as above,
    # and is offered to inform a decision, NOT to substitute a method.
    eps = 1e-8
    sd = X.std(0)
    cands = {
        "|x - xbar| (donor-mean baseline, as specified)": dmean_term,
        "|x - xbar| / (xbar + eps)  relative deviation": np.abs(X - mean_expr[None]).mean(0) / (mean_expr + eps),
        "|x - xbar| / (sd + eps)    z-scored deviation": np.abs(X - mean_expr[None]).mean(0) / (sd + eps),
        "|log1p(x) - log1p(xbar)|   log-space deviation": np.abs(np.log1p(X) - np.log1p(mean_expr)[None]).mean(0),
    }
    # NOTE ON A ROW THAT WAS REMOVED. An earlier version listed "|attr| / x, normalise by input" with a
    # placeholder of ones, which printed a coupling of exactly 0.0 and the label CLEARS. That was NOT a
    # measurement: dividing the FULL attribution by the input cannot be evaluated from the input term
    # alone, because what remains is the gradient, which this script never computes. Reporting it as a
    # cleared candidate would have been an artifact of the placeholder. It is dropped rather than
    # relabelled so it cannot be misread from the artifact later.

    # THE SWEET SPOT, since the two ends of the sweep BRACKET the gate: no normalisation leaves the
    # coupling at +0.95 and full division by the mean OVERCORRECTS to -0.76, meaning rare genes would
    # then dominate the ranking. So the exponent is swept to find where the coupling actually crosses.
    # This maps the landscape for the operator's method decision; it does not choose a method.
    print(f"\n{'|x - xbar| / (xbar + eps)^alpha':<40}{'Spearman vs mean expression':>30}")
    alpha_sweep = {}
    dev = np.abs(X - mean_expr[None]).mean(0)
    for alpha in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        v = (dev / np.power(mean_expr + eps, alpha)).ravel()[nz]
        r = float(stats.spearmanr(v, a).statistic)
        alpha_sweep[f"alpha={alpha:.2f}"] = r
        flag = "CLEARS" if abs(r) < GATE else ("partial" if abs(r) < 0.70 else "insufficient")
        print(f"  alpha = {alpha:<32.2f}{r:>+20.4f}   {flag}")
    print(f"\n{'candidate input term':<48}{'Spearman vs mean expression':>30}")
    sweep = {}
    for name, v in cands.items():
        vv = v.ravel()[nz]
        if np.allclose(vv, vv[0]):
            r = 0.0
            note = " (constant by construction)"
        else:
            r = float(stats.spearmanr(vv, a).statistic)
            note = ""
        sweep[name] = r
        flag = "CLEARS" if abs(r) < GATE else ("partial" if abs(r) < 0.70 else "insufficient")
        print(f"{name:<48}{r:>+20.4f}   {flag}{note}")
    print(f"\n  gate is |rho| < {GATE}. Anything at 'insufficient' cannot be rescued by the gradient term.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_donors": len(files), "n_pairs": int(nz.sum()), "n_pairs_total": int(mean_expr.size),
        "spearman_zero_baseline_input_term": r_zero,
        "spearman_donor_mean_baseline_input_term": r_dmean,
        "pre_declared_gate": GATE, "verdict": verdict, "remedy_sweep": sweep,
        "alpha_sweep": alpha_sweep,
        "bound": ("Input term only. IG magnitude is |x - baseline| times the integrated gradient; only "
                  "the first factor depends on the baseline. The gradient term can lower the full "
                  "coupling below this figure but is not expected to raise it materially."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
